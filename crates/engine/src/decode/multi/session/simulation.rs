//! Numeric CPU adapter driven by the production packet coordinator. A missing
//! layer, stale recurrent state or reordered activation changes the output.
use super::*;
use std::cell::Cell;
use std::sync::mpsc::sync_channel;

const MODEL: crate::parallel::Layout<'static> = crate::parallel::Layout {
    layers: 40,
    vocabulary: 65521,
    first_cut: 2,
    planes: &[4],
    alignment: 4,
    can_migrate: true,
};

fn apply(mut x: u32, layers: Range<usize>, state: &mut [u32]) -> u32 {
    for l in layers {
        let v = &mut state[l];
        x = (x * 17 + *v + l as u32 * 7) % MODEL.vocabulary;
        *v = (*v * 3 + x) % MODEL.vocabulary;
    }
    x
}

fn reference(ids: &[u32]) -> u32 {
    let mut state = [0; 40];
    ids.iter().fold(0, |_, &x| apply(x, 0..40, &mut state))
}
fn encode(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn unpack(v: &[u8]) -> Vec<u32> {
    v.chunks_exact(4)
        .map(|a| u32::from_le_bytes(a.try_into().unwrap()))
        .collect()
}

fn rank(i: usize, plan: Schedule, fail: Option<usize>) -> Rank {
    let (tx, cmd) = sync_channel(1);
    let (result, rx) = sync_channel(1);
    let join = std::thread::spawn(move || {
        let mut state = [0; 40];
        let mut saved = None;
        let mut epoch = 0;
        let mut at = 0;
        let mut next = 1;
        let mut local = false;
        let span = plan.ranks[i].prefill.clone();
        let count = plan.ranks.len();
        while let Ok(c) = cmd.recv() {
            let reply = match c {
                Command::Load => unreachable!(),
                Command::Reset(g) => {
                    assert!(g > epoch);
                    epoch = g;
                    at = 0;
                    local = false;
                    state.fill(0);
                    next = 1;
                    Reply::Ready
                }
                Command::Export(g, n) => {
                    assert!(i > 0 && plan.migrate && !local);
                    assert_eq!((g, n), (epoch, at));
                    Reply::State(g, n, encode(&state[span.clone()]))
                }
                Command::Import(g, n, source, data) => {
                    assert!(i == 0 && !local && plan.migrate);
                    assert_eq!((g, n), (epoch, at));
                    if source == 0 {
                        assert_eq!(n, 0);
                        local = true;
                    } else {
                        assert_eq!(source, next);
                        state[plan.ranks[source].prefill.clone()].copy_from_slice(&unpack(&data));
                        next += 1;
                        local = next == count;
                    }
                    Reply::Ready
                }
                Command::Park(g, n) => {
                    assert_eq!((g, n), (epoch, at));
                    saved = Some((state, at));
                    Reply::Ready
                }
                Command::Resume(g, n) => {
                    assert!(g > epoch);
                    epoch = g;
                    (state, at) = saved.take().unwrap();
                    assert_eq!(at, n);
                    Reply::Ready
                }
                Command::Run(mut pkt) => {
                    let k = pkt.key;
                    assert_eq!((k.epoch, k.pos), (epoch, at));
                    assert_eq!(k.decode, pkt.sampler.is_some());
                    if fail == Some(i) && at > 0 {
                        break;
                    }
                    let mut rows = if i == 0 {
                        assert!(pkt.data.is_empty());
                        pkt.ids.clone()
                    } else {
                        unpack(&pkt.data)
                    };
                    assert_eq!(rows.len(), k.n as usize);
                    let layers = if local { 0..40 } else { span.clone() };
                    for x in &mut rows {
                        *x = apply(*x, layers.clone(), &mut state);
                    }
                    at += k.n;
                    if !local && count > 1 {
                        pkt.data = encode(&rows);
                    }
                    let trace = Trace {
                        epoch,
                        rank: i,
                        pos: k.pos,
                        n: k.n,
                        decode: k.decode,
                        begin: 0,
                        submit: 0,
                        fence: 0,
                        end: 0,
                        bytes: pkt.data.len(),
                        hash: None,
                    };
                    let token = (k.decode && (i + 1 == count || local)).then_some(rows[0]);
                    Reply::Complete(pkt, trace, token)
                }
            };
            if result.send(Ok(reply)).is_err() {
                break;
            }
        }
    });
    Rank {
        tx: Some(tx),
        rx: Some(rx),
        join: Some(join),
    }
}

fn group(count: usize, migrate: bool, fail: Option<usize>) -> Session {
    let cuts = MODEL.balance(&vec![1; count], |_, _| true).unwrap();
    let schedule = MODEL.compile(&cuts, 8, migrate).unwrap();
    Session {
        ranks: (0..count)
            .map(|i| rank(i, schedule.clone(), fail))
            .collect(),
        ctx: 4096,
        epoch: 0,
        prefix: vec![],
        saved: None,
        poisoned: false,
        trace: vec![],
        pool: vec![vec![]; count],
        schedule,
        local: false,
        moved: Default::default(),
    }
}

#[test]
fn actual_coordinator_matches_unsplit_recurrent_decoder() {
    for count in [1, 2, 3, 4, 7, 8, 16, 39] {
        for migrate in [false, true] {
            if count == 1 && migrate {
                continue;
            }
            let mut s = group(count, migrate, None);
            for pipeline in [false, true] {
                for len in [1, 9, 10, 17, 8 * count + 5] {
                    let mut ids: Vec<u32> = (0..len as u32).map(|i| i * 19 + 5).collect();
                    for step in 0..3 {
                        let y = s.advance(&ids, step != 0, pipeline, || false).unwrap();
                        assert_eq!(y, reference(&ids), "n={count} migrate={migrate} len={len}");
                        assert_eq!(s.committed(), ids.len());
                        assert_eq!(s.pool.len(), count);
                        let expected = if migrate && step == 0 && len > 9 {
                            4 * (40 - s.schedule.ranks[0].prefill.end)
                        } else {
                            0
                        };
                        assert_eq!(s.transferred().0, expected);
                        assert_eq!(
                            s.trace().iter().filter(|t| t.decode).count(),
                            if migrate { 1 } else { count }
                        );
                        ids.push(y);
                        if step == 1 {
                            ids.extend([2; 13]);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn drain_partial_prefill_handoff_and_decode() {
    for migrate in [true, false] {
        let mut s = group(7, migrate, None);
        for stop in 0..64 {
            let seen = Cell::new(0);
            let result = s.advance(&[5; 58], false, true, || {
                let i = seen.get();
                seen.set(i + 1);
                i == stop
            });
            assert_eq!(result, Err("cancelled".into()));
            assert_eq!(s.pool.len(), 7);
            assert!(!s.poisoned);
            assert_eq!(s.committed(), 0);
            assert_eq!(
                s.advance(&[3; 17], false, true, || false),
                Ok(reference(&[3; 17]))
            );
        }
    }
}

#[test]
fn middle_stage_failure_poison_and_park_restore() {
    let mut s = group(7, false, Some(3));
    assert!(s.advance(&[4; 129], false, true, || false).is_err());
    assert!(s.poisoned);
    assert!(!s.can_extend(&[4; 130]));
    let mut s = group(7, false, None);
    s.advance(&[3; 57], false, true, || false).unwrap();
    s.park().unwrap();
    s.advance(&[8; 30], false, true, || false).unwrap();
    s.resume().unwrap();
    assert_eq!(
        s.advance(&[3; 64], true, true, || false),
        Ok(reference(&[3; 64]))
    );
}
