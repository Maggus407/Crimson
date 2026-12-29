use super::placement::{price, staging};
use super::*;
use crate::budget::Snapshot;
use rayon::prelude::*;
use std::sync::mpsc::sync_channel;

pub(super) fn spawn(
    p: Plan,
    w: std::sync::Arc<model::Weights>,
    index: usize,
    part: Partition,
    clock: Instant,
) -> Check<Rank> {
    let (tx, cmd) = sync_channel(1);
    let (result, rx) = sync_channel(1);
    let join = std::thread::Builder::new()
        .name(format!("crimson-{index}"))
        .spawn(move || {
            if let Err(e) = serve(&p, &w, index, part, clock, cmd, &result) {
                let _ = result.send(Err(e));
            }
        })
        .map_err(|e| e.to_string())?;
    Ok(Rank {
        tx: Some(tx),
        rx: Some(rx),
        join: Some(join),
    })
}
fn serve(
    p: &Plan,
    w: &model::Weights,
    index: usize,
    part: Partition,
    clock: Instant,
    cmd: Receiver<Command>,
    out: &SyncSender<Check<Reply>>,
) -> Check<()> {
    let reply = |v| out.send(Ok(v)).map_err(|_| "cancelled".to_owned());
    let gpu = Gpu::open_uuid(p.devices[index]).map_err(|e| e.to_string())?;
    if !gpu.name.contains("RADV") {
        return Err("requires AMD RADV".into());
    }

    let snapshot = || Snapshot::read(&gpu, p.caps.get(index).copied());
    let s = snapshot()?;
    let primary = p.handoff && index == 0;
    let span = part.prefill;
    let resident = part.resident;
    let staging = staging(p.devices.len());
    let admit = price(p, w, index, span.clone(), &gpu.name, &s)?;
    admit.check(&s)?;
    eprintln!(
        "rank={index} device={} layers={span:?} snapshot={s:?} heap_need={:?} ram={} staging={staging}",
        gpu.name, admit.need, admit.system
    );
    reply(Reply::Price(
        admit
            .system
            .checked_sub(admit.cost.ple)
            .ok_or("invalid PLE charge")?,
        admit.cost.ple,
        s.ram,
    ))?;
    if !matches!(cmd.recv(), Ok(Command::Load)) {
        return Err("load not admitted".into());
    }
    let (dw, r) = admit
        .recheck(&snapshot()?)?
        .upload(&gpu, &w.model)
        .map_err(|e| e.to_string())?;
    eprintln!("rank={index} weights={r:?}");
    let dw = Pending::new(dw, |x| x.free(&gpu));
    let dec = Decoder::with_layers(
        &gpu,
        &dw,
        p.ctx,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        true,
        p.ctx,
        false,
        1,
        resident,
        None,
    )
    .map_err(|e| e.to_string())?;
    let mut dec = Pending::new(dec, Decoder::destroy);
    // Create the full decode command first. Prefill is recorded per chunk.
    if primary {
        dec.stage = Stage::new(&gpu, span.clone()).map_err(|e| e.to_string())?;
    }
    let mut local = false;
    let mut next_source = 1;
    dec.prefill_alloc().map_err(|e| e.to_string())?;
    reply(Reply::Ready)?;
    let mut epoch = 0;
    let mut next = 0;
    let mut ple_rows = vec![0.0; 2048 * pf_max() as usize];
    let mut saved = None;
    // Release every local parked buffer even on a failed or disconnected peer.
    let run = (|| -> Check<()> {
        while let Ok(c) = cmd.recv() {
            let mut job = match c {
                Command::Reset(n) if n > epoch => {
                    dec.reset().map_err(|e| e.to_string())?;
                    if primary {
                        dec.stage.as_mut().unwrap().active = true;
                    }
                    local = false;
                    next_source = 1;
                    epoch = n;
                    next = 0;
                    reply(Reply::Ready)?;
                    continue;
                }
                Command::Park(g, n) if epoch == g && n == next && n > 0 && saved.is_none() => {
                    dec.checkpoint(n, None).map_err(|e| e.to_string())?;
                    saved = Some((n, dec.park(n).map_err(|e| e.to_string())?));
                    reply(Reply::Ready)?;
                    continue;
                }
                Command::Resume(g, n)
                    if g > epoch && saved.as_ref().is_some_and(|(len, _)| *len == n) =>
                {
                    let (_, parked) = saved.take().unwrap();
                    dec.unpark(parked)
                        .and_then(|_| dec.restore(n))
                        .map_err(|e| e.to_string())?;
                    epoch = g;
                    next = n;
                    reply(Reply::Ready)?;
                    continue;
                }
                Command::Export(g, n)
                    if p.handoff && index > 0 && g == epoch && n == next && !local =>
                {
                    let mut data = Vec::new();
                    handoff::transfer(&dec, span.clone(), n, true, &mut data)?;
                    local = true;
                    reply(Reply::State(g, n, data))?;
                    continue;
                }
                Command::Import(g, n, source, mut data)
                    if primary && g == epoch && n == next && !local =>
                {
                    if n == 0 {
                        if source != 0 || !data.is_empty() {
                            return Err("invalid local bypass".into());
                        }
                        local = true;
                    } else {
                        if source != next_source || source >= p.devices.len() {
                            return Err("out of order state".into());
                        }
                        let start = p.cuts[source - 1];
                        let end = p.cuts.get(source).copied().unwrap_or(N_LAYER);
                        handoff::transfer(&dec, start..end, n, false, &mut data)?;
                        next_source += 1;
                        local = next_source == p.devices.len();
                    }
                    dec.stage.as_mut().unwrap().active = !local;
                    reply(Reply::Ready)?;
                    continue;
                }
                Command::Run(pkt) if !local || primary => pkt,
                _ => return Err("invalid transition".into()),
            };
            let Key {
                epoch: g,
                pos,
                n,
                decode,
            } = job.key;
            let size = n as usize * ROW_BYTES;
            if g != epoch
                || epoch == 0
                || pos != next
                || n == 0
                || n > pf_max()
                || n as usize != job.ids.len()
                || decode && n != 1
                || pos
                    .checked_add(if decode { 1 } else { n.next_multiple_of(64) })
                    .is_none_or(|x| x > p.ctx)
                || (index > 0 && job.data.len() != size)
                || (index == 0 && !job.data.is_empty())
            {
                return Err("stale or invalid packet".into());
            }
            let now = || clock.elapsed().as_nanos() as u64;
            let begin = now();
            if index > 0 {
                if p.delay_ms != 0 {
                    std::thread::sleep(Duration::from_millis(p.delay_ms));
                }
                dec.stage
                    .as_mut()
                    .unwrap()
                    .exchange(&mut job.data, Direction::Receive);
            }
            let ple = &mut ple_rows[..2048 * n as usize];
            if index == 0 {
                ple.par_chunks_mut(2048).enumerate().for_each(|(i, row)| {
                    let prev = match i {
                        0 => job.prev,
                        1 => [Some(job.ids[0]), job.prev[0]],
                        _ => [Some(job.ids[i - 1]), Some(job.ids[i - 2])],
                    };
                    row.copy_from_slice(&model::ple::embedding(
                        w,
                        &model::ple::rows(&w.cfg, job.ids[i], prev),
                    ));
                });
            }
            let submit = now();
            let last = span.end == N_LAYER || local;
            let token = if !decode {
                dec.prefill(&job.ids, pos, ple, false)
                    .map_err(|e| e.to_string())?;
                None
            } else if last {
                Some(
                    dec.step(
                        job.ids[0],
                        pos,
                        ple,
                        job.sampler.as_deref().ok_or("missing sampler")?,
                    )
                    .map_err(|e| e.to_string())?
                    .0
                    .token,
                )
            } else {
                dec.step_quiet(job.ids[0], pos, ple)
                    .map_err(|e| e.to_string())?;
                None
            };
            let fence = now();
            if !last {
                job.data.resize(size, 0);
                dec.stage
                    .as_mut()
                    .unwrap()
                    .exchange(&mut job.data, Direction::Send);
            }
            let end = now();
            let hash = if p.audit && last {
                let v = if decode {
                    dec.logits()
                } else {
                    dec.prefill_residual(n - 1)
                }
                .map_err(|e| e.to_string())?;
                if !v.iter().all(|x| x.is_finite()) {
                    return Err("non-finite audit output".into());
                }
                Some(v.iter().fold(0xcbf29ce484222325u64, |h, x| {
                    (h ^ u64::from(x.to_bits())).wrapping_mul(1099511628211)
                }))
            } else {
                None
            };
            let trace = Trace {
                epoch,
                rank: index,
                pos,
                n,
                decode,
                begin,
                submit,
                fence,
                end,
                hash,
                bytes: job.data.len(),
            };
            next += n;
            reply(Reply::Complete(job, trace, token))?;
        }
        Ok(())
    })();
    if let Some((_, parked)) = saved {
        dec.unpark_drop(parked);
    }
    run
}
