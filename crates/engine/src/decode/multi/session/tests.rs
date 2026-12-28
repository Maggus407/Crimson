//! Exercise the real session coordinator with no Vulkan loader or checkpoint.
use super::*;
use std::cell::Cell;
use std::sync::mpsc::sync_channel;
use std::thread;

#[derive(Clone, Copy, PartialEq)]
enum Fault {
    None,
    Stale,
    Disconnect,
    Restore,
    StaleState,
    WrongLength,
}

fn mock(rank: usize, fault: Fault) -> Rank {
    let (tx, cmd) = sync_channel(1);
    let (result, rx) = sync_channel(1);
    let join = thread::spawn(move || {
        let mut epoch = 0;
        let mut pos = 0;
        let mut parked = None;
        let mut local = false;
        while let Ok(c) = cmd.recv() {
            let response = match c {
                Command::Load => unreachable!(),
                Command::Export(g, n) => {
                    assert_eq!((rank, g, n, local), (1, epoch, pos, false));
                    local = true;
                    Reply::State(
                        g - u64::from(fault == Fault::StaleState),
                        n + u32::from(fault == Fault::WrongLength),
                        n.to_le_bytes().to_vec(),
                    )
                }
                Command::Import(g, n, source, data) => {
                    assert_eq!((rank, g, n, local), (0, epoch, pos, false));
                    assert_eq!(source, usize::from(n != 0));
                    if n == 0 {
                        assert!(data.is_empty());
                    } else {
                        assert_eq!(data, n.to_le_bytes());
                    }
                    local = true;
                    Reply::Ready
                }
                Command::Reset(g) => {
                    assert!(g > epoch);
                    epoch = g;
                    pos = 0;
                    local = false;
                    Reply::Ready
                }
                Command::Park(g, n) => {
                    assert_eq!((g, n), (epoch, pos));
                    parked = Some(pos);
                    Reply::Ready
                }
                Command::Resume(g, n) => {
                    if fault == Fault::Restore {
                        break;
                    }
                    assert!(g > epoch);
                    epoch = g;
                    pos = parked.take().unwrap();
                    assert_eq!(n, pos);
                    Reply::Ready
                }
                Command::Run(mut pkt) => {
                    let key = pkt.key;
                    assert_eq!((key.epoch, key.pos), (epoch, pos));
                    if fault == Fault::Disconnect {
                        break;
                    }
                    if fault == Fault::Stale {
                        pkt.key.epoch -= 1;
                    }
                    if local {
                        assert_eq!(rank, 0);
                        assert!(pkt.data.is_empty());
                    } else if rank == 0 {
                        pkt.data.clear();
                        pkt.data
                            .extend(pkt.ids.iter().flat_map(|x| x.to_le_bytes()));
                    } else {
                        thread::sleep(Duration::from_millis(1));
                        assert_eq!(
                            pkt.data,
                            pkt.ids
                                .iter()
                                .flat_map(|x| x.to_le_bytes())
                                .collect::<Vec<_>>()
                        );
                    }
                    pos += key.n;
                    let trace = Trace {
                        epoch,
                        rank,
                        pos: key.pos,
                        n: key.n,
                        decode: key.decode,
                        begin: 0,
                        submit: 0,
                        fence: 0,
                        end: 0,
                        bytes: pkt.data.len(),
                        hash: None,
                    };
                    Reply::Complete(
                        pkt,
                        trace,
                        ((rank == 1 || local) && key.decode).then_some(42),
                    )
                }
            };
            if result.send(Ok(response)).is_err() {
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
fn session(fault: Fault) -> Session {
    Session {
        ranks: vec![mock(0, Fault::None), mock(1, fault)],
        ctx: 65536,
        epoch: 0,
        prefix: vec![],
        saved: None,
        poisoned: false,
        trace: vec![],
        local: false,
        schedule: crate::parallel::Layout {
            layers: 7,
            first_cut: 1,
            planes: &[4],
            alignment: 64,
            vocabulary: 100000,
            can_migrate: false,
        }
        .compile(&[3], pf_max() as usize, false)
        .unwrap(),
        moved: Default::default(),
        pool: vec![vec![], vec![]],
    }
}

#[test]
fn slow_reader_wrap_and_restore() {
    let mut s = session(Fault::None);
    let mut ids: Vec<u32> = (0..8 * pf_max() + 3).collect();
    for mode in [false, true] {
        assert_eq!(s.advance(&ids, false, mode, || false), Ok(42));
        assert_eq!(s.pool.len(), 2);
        s.park().unwrap();
        assert_eq!(s.committed(), 0);
        assert!(s.park().is_err());
        assert_eq!(s.advance(&[5], false, mode, || false), Ok(42));
        s.resume().unwrap();
        assert!(s.resume().is_err());
        assert_eq!(s.committed(), ids.len());
        ids.push(42);
        assert_eq!(s.advance(&ids, true, mode, || false), Ok(42));
    }
}

#[test]
fn cancel_during_every_phase_drains_both() {
    let ids = vec![7; 3 * pf_max() as usize + 2];
    let mut s = session(Fault::None);
    for after in 0..=10 {
        let counter = Cell::new(0);
        let got = s.advance(&ids, false, true, || {
            let n = counter.get();
            counter.set(n + 1);
            n == after
        });
        assert_eq!(got, Err("cancelled".into()));
        assert_eq!((s.committed(), s.pool.len()), (0, 2));
        assert!(s.advance(&[4], true, true, || false).is_err());
        assert_eq!(s.advance(&[1], false, true, || false), Ok(42));
    }
}

#[test]
fn partial_or_stale_completion_poison_group() {
    for fault in [Fault::Stale, Fault::Disconnect, Fault::Restore] {
        let mut s = session(fault);
        let got = s.advance(&[1, 2], false, true, || false);
        if fault == Fault::Restore {
            got.unwrap();
            s.park().unwrap();
            assert!(s.resume().is_err());
        } else {
            assert!(got.is_err());
        }
        assert!(s.poisoned);
        assert!(s.advance(&[7], false, true, || false).is_err());
    }
}

#[test]
fn rejected_inputs_do_not_mutate_prefix() {
    let mut s = session(Fault::None);
    s.ctx = 64;
    assert_eq!(s.advance(&[7], false, true, || false), Ok(42));
    for ids in [
        vec![],
        vec![7],
        vec![7, N_VOCAB],
        vec![8, 9],
        vec![7; 65],
        vec![7; 64],
    ] {
        assert!(s.advance(&ids, true, true, || false).is_err());
        assert!(!s.poisoned);
        assert_eq!(s.committed(), 1);
    }
    assert_eq!(s.advance(&[7, 42], true, true, || false), Ok(42));
}

fn migrating(fault: Fault) -> Session {
    let mut group = session(fault);
    group.schedule = crate::parallel::Layout {
        layers: 9,
        first_cut: 1,
        planes: &[4],
        alignment: 8,
        vocabulary: 64,
        can_migrate: true,
    }
    .compile(&[5], 16, true)
    .unwrap();
    group
}

#[test]
fn handoff_drains_before_decode_and_keeps_warm_work_local() {
    let mut group = migrating(Fault::None);
    for n in [
        1, 2, 15, 16, 17, 18, 31, 32, 33, 34, 63, 64, 65, 127, 128, 129, 2047, 2048, 2049,
    ] {
        let mut ids = vec![7; n];
        assert_eq!(group.advance(&ids, false, true, || false), Ok(42));
        assert_eq!(group.committed(), n);
        assert!(group.local);
        assert!(group.park().is_err());
        assert_eq!(group.transferred().0, if n > 17 { 4 } else { 0 });
        assert!(group.trace().iter().all(|t| !t.decode || t.rank == 0));
        assert_eq!(
            group
                .trace()
                .iter()
                .filter(|t| t.rank == 1)
                .map(|t| t.n as usize)
                .sum::<usize>(),
            if n > 17 { n - 1 } else { 0 }
        );
        ids.extend([42; 42]);
        assert!(group.can_extend(&ids));
        assert_eq!(group.advance(&ids, true, true, || false), Ok(42));
        assert_eq!(group.transferred().0, 0);
        assert!(group.trace().iter().all(|t| t.rank == 0));
        assert_eq!(group.pool.len(), 2);
    }
    assert!(group.advance(&[64], false, true, || false).is_err());
}

#[test]
fn handoff_rejects_stale_or_truncated_state_and_drains_on_cancel() {
    for fault in [Fault::StaleState, Fault::WrongLength] {
        let mut group = migrating(fault);
        assert_eq!(
            group.advance(&[2; 18], false, true, || false),
            Err("stale handoff".into())
        );
        assert!(group.poisoned);
        assert!(!group.can_extend(&[2; 19]));
    }
    let mut group = migrating(Fault::None);
    // Two prefill packets with two cancellation checks each, then one
    // before export, one after import, and one after decode.
    for after in 0..7 {
        let count = Cell::new(0);
        assert_eq!(
            group.advance(&[2; 18], false, true, || {
                let i = count.get();
                count.set(i + 1);
                i == after
            }),
            Err("cancelled".into())
        );
        assert_eq!((group.committed(), group.pool.len()), (0, 2));
        assert_eq!(group.advance(&[2; 18], false, true, || false), Ok(42));
    }
}

#[test]
fn shared_weights_once_and_private_storage_per_rank() {
    let mut ram = Ram::default();
    for _ in 0..7 {
        ram.include(5, 100, 135).unwrap();
    }
    assert!(ram.include(1, 100, 200).is_err());
    let mut ram = Ram::default();
    ram.include(5, 100, 200).unwrap();
    assert!(ram.include(5, 100, 109).is_err());
    assert!(Ram::default().include(u64::MAX, 1, u64::MAX).is_err());
}
