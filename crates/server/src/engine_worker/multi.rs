//! Opt-in layer split. Keep the existing HTTP parser, sink, queue and lifecycle.
use super::{Command, Failure, GenStats, Options, Unload, run_loop};
use crate::worker::{Job, PromptProgress};
use engine::decode::multi::{Plan, Session};
use engine::sample::{Mt19937, SampleParams};
use serde_json::{Value, json};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc::Receiver,
};
use std::time::Instant;

mod replicas;
pub(crate) struct Config {
    pub replicas: bool,
    pub plan: Plan,
    pub speeds: Option<Vec<u32>>,
    pub pipeline: bool,
}

impl Config {
    pub fn probe(&self, w: &Arc<model::Weights>) -> Result<(), String> {
        if self.replicas {
            Session::probe_copies(self.plan.clone(), w.clone())
        } else {
            Session::probe_with(self.plan.clone(), w.clone())
        }
    }
    pub fn describe(&self) -> Value {
        let mode = if self.replicas {
            "replica"
        } else if self.plan.handoff {
            "handoff"
        } else if self.pipeline {
            "pipeline"
        } else {
            "layer"
        };
        json!({"experimental":true,"mode":mode,
          "transport":(!self.replicas).then_some("host"),"cut":(self.plan.cuts.len()==1).then(||self.plan.cuts[0]),
          "cuts":self.plan.cuts,"device_speeds":self.speeds,
          "ranks":self.plan.devices.len(),"device_caps_bytes":self.plan.caps,
          "cache":"exact live prefix","concurrency":if self.replicas{self.plan.devices.len()}else{1}})
    }
}

pub(crate) fn run(
    rx: Receiver<Command>,
    w: Arc<model::Weights>,
    cfg: Config,
    eog: Vec<u32>,
    opt: Options,
    loaded: Arc<AtomicBool>,
    stopped: Arc<AtomicBool>,
) {
    run_loop(&rx, opt.preload, stopped, |next| {
        let _unload = Unload(&loaded);
        let t = Instant::now();
        let mut groups = if cfg.replicas {
            Session::open_copies(cfg.plan.clone(), w.clone()).map_err(Failure::Internal)?
        } else {
            vec![Session::open_with(cfg.plan.clone(), w.clone()).map_err(Failure::Internal)?]
        };
        let mut load = if next.is_some() {
            t.elapsed().as_secs_f64()
        } else {
            0.0
        };
        opt.chunk.store(engine::decode::pf_max(), Ordering::Release);
        opt.batch.store(engine::decode::pf_max(), Ordering::Release);
        loaded.store(true, Ordering::Release);
        eprintln!(
            "engine: loaded parallel model in {:.3} s",
            t.elapsed().as_secs_f64()
        );
        let context = Service {
            opt: &opt,
            cfg: &cfg,
            eog: &eog,
        };
        let result = if cfg.replicas {
            replicas::serve(&rx, next, groups, context, load)
        } else {
            let mut reuse = false;
            let group = &mut groups[0];
            loop {
                if next.is_none() {
                    *next = context.recv(&rx);
                }
                if matches!(next, None | Some(Command::Unload { .. })) {
                    break Ok(());
                }
                if let Err(f) = context.execute(group, next.take().unwrap(), &mut reuse, load) {
                    break Err(f);
                }
                load = 0.;
            }
        };
        loaded.store(false, Ordering::Release);
        opt.worker_epoch.fetch_add(1, Ordering::Release);
        result
    });
}

#[derive(Clone, Copy)]
struct Service<'a> {
    opt: &'a Options,
    cfg: &'a Config,
    eog: &'a [u32],
}
impl Service<'_> {
    fn recv(&self, rx: &Receiver<Command>) -> Option<Command> {
        match self.opt.idle {
            Some(d) => rx.recv_timeout(d).ok(),
            None => rx.recv().ok(),
        }
    }
    fn execute(
        &self,
        group: &mut Session,
        command: Command,
        reuse: &mut bool,
        load: f64,
    ) -> Result<(), Failure> {
        let mut job = match command {
            Command::Gen(job) => job,
            #[cfg(feature = "probe4")]
            Command::Probe4(p) => {
                p.finish(Err(Failure::Unavailable(
                    "probe4 cannot use the parallel worker".into(),
                )));
                return Ok(());
            }
            Command::Unload { .. } => unreachable!(),
        };
        let warm = *reuse
            && job.req.cache_prompt
            && !job.req.match_prefill
            && group.can_extend(&job.req.prompt);
        let mut stats = GenStats {
            load_s: load,
            queue_s: (job.queued.elapsed().as_secs_f64() - load).max(0.0),
            ..Default::default()
        };
        match generate(
            group, self.cfg, self.opt, self.eog, &mut job, warm, &mut stats,
        ) {
            Ok(completed) => {
                *reuse = completed && job.req.cache_prompt;
                job.sink.finish(Ok(stats));
            }
            Err(f) => {
                job.sink.finish(Err(f.clone()));
                *reuse = false;
                if matches!(f, Failure::Internal(_)) {
                    return Err(f);
                }
            }
        }
        Ok(())
    }
}

fn generate(
    group: &mut Session,
    cfg: &Config,
    opt: &Options,
    eog: &[u32],
    job: &mut Job,
    warm: bool,
    stats: &mut GenStats,
) -> Result<bool, Failure> {
    let req = &job.req;
    if req.checkpoint
        || req.scope.is_some()
        || !req.images.is_empty()
        || req.swarm.is_some()
        || req.swarm_pair.is_some()
    {
        return Err(Failure::Unavailable("unsupported parallel request".into()));
    }
    let seed = req.seed.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.subsec_nanos() ^ d.as_secs() as u32)
    });
    let mut rng = Mt19937::new(seed);
    let cancel = || job.cancel.load(Ordering::Acquire) || opt.shutdown.load(Ordering::Acquire);
    let p = req.sampling;
    let mut params = SampleParams {
        temp: p.temp,
        top_k: p.top_k,
        top_p: p.top_p,
        min_p: p.min_p,
        repeat: p.repeat,
        freq: p.freq,
        present: p.present,
        n_hist: p.last_n.min(engine::sample::MAX_HIST as u32),
        ..SampleParams::bench()
    };
    let mut track = req.think_budget.clone().map(crate::budget::Track::new);
    let mut ids = req.prompt.clone();
    let mut output = Vec::new();
    let start = Instant::now();
    stats.cache_n = if warm { group.committed() } else { 0 };
    stats.prefix_n = stats.cache_n;
    stats.prompt_n = ids.len() - stats.cache_n;
    stats.session.resume = if warm { "live" } else { "reset" };
    let mut first = true;
    let mut reusable = true;
    let mut trace = [0u64; 6];
    let mut fences = vec![
        0u64;
        if cfg.replicas {
            1
        } else {
            cfg.plan.devices.len()
        }
    ];
    while output.len() < req.max_tokens {
        if cancel() {
            return Ok(false);
        }
        let before = Instant::now();
        params.rnd = rng.uniform();
        let continuation = warm || !first;
        let id = match group.sample(&ids, continuation, cfg.pipeline, params, cancel) {
            Ok(id) => id,
            Err(e) if e == "cancelled" => return Ok(false),
            Err(e) => return Err(Failure::Internal(e)),
        };
        let elapsed = start.elapsed();
        trace[4] += group.transferred().0 as u64;
        trace[5] += group.transferred().1.as_nanos() as u64;
        for t in group.trace().iter().filter(|x| x.decode) {
            fences[t.rank] += t.fence - t.submit;
            // Keep the original two-rank log format for replay.
            if t.rank < 2 {
                trace[t.rank] = fences[t.rank];
            }
            trace[2] += t.end - t.fence;
            trace[3] += t.submit - t.begin;
        }
        if first {
            first = false;
            stats.first_s = elapsed.as_secs_f64();
            stats.prompt_s = group
                .trace()
                .first()
                .zip(
                    group
                        .trace()
                        .iter()
                        .filter(|x| !x.decode)
                        .map(|t| t.end)
                        .max(),
                )
                .map_or(0., |(t, end)| (end - t.begin) as f64 / 1e9);
            job.sink.prompt_progress(PromptProgress {
                total: ids.len(),
                cache: stats.cache_n,
                processed: ids.len(),
                elapsed,
            });
        } else {
            stats.round_ms.push(before.elapsed().as_secs_f32() * 1000.);
        }
        let (keep, spent) = track.as_mut().map_or((1, false), |b| b.step(&[id]));
        if keep > 0 {
            ids.push(id);
            output.push(id);
            stats.eog = eog.contains(&id);
            if !job.sink.tokens(&[id]) || stats.eog {
                break;
            }
        }
        if spent {
            let forced = &req.think_budget.as_ref().unwrap().forced;
            if output.len() + forced.len() >= req.max_tokens {
                reusable = false;
                break;
            }
            ids.extend_from_slice(forced);
            output.extend_from_slice(forced);
            if !job.sink.tokens(forced) {
                break;
            }
            track = None;
        }
    }
    stats.total_s = start.elapsed().as_secs_f64();
    stats.predicted_s = (stats.total_s - stats.first_s).max(0.);
    stats.predicted_n = output.len();
    // Replicas finish independently. Append one complete diagnostic record at a time.
    static LOG: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = opt.round_log.as_ref().map(|_| LOG.lock().unwrap());
    if let Some(path) = &opt.token_log {
        crate::rounds::write_tokens(path, req.prompt.len(), seed, &output, None);
    }
    if let Some(path) = &opt.round_log
        && let Some(mut log) = crate::rounds::open(path)
    {
        use std::io::Write;
        let _ = writeln!(
            log,
            "{}",
            json!({"parallel":true,"prompt_n":req.prompt.len(),"predicted_n":output.len(),"seed":seed,"decode_ns":(fences.len()<=2).then_some(trace),
              "rank_decode_ns":fences,"after_fence_ns":trace[2],"before_submit_ns":trace[3],
              "state_bytes":trace[4],"state_ns":trace[5],"round_ms":stats.round_ms})
        );
    }
    Ok(reusable && !cancel())
}
