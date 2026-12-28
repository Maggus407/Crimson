//! Experimental text-only Qwen layer split. The public API never exposes
//! a partial Decoder, a Vulkan handle or an address across ranks.
use super::*;
use crate::pending::Pending;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, SyncSender};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
mod handoff;
pub mod link;
mod placement;
mod session;
mod worker;
pub use placement::Estimate;
pub use session::{Session, Trace};
type Check<T> = std::result::Result<T, String>;

mod qwen;
use crate::parallel::{Partition, Schedule};
pub use qwen::ROW_BYTES;
use qwen::WIDTHS;
const WAIT: Duration = Duration::from_secs(180);
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Direction {
    Receive,
    Send,
}

pub(super) struct Stage {
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) active: bool,
    pub(super) host: Buffer,
}

impl Stage {
    pub(super) fn new(gpu: &Gpu, layers: Range<usize>) -> Result<Option<Self>> {
        if layers == (0..N_LAYER) {
            return Ok(None);
        }
        let host = gpu.buffer(Heap::Host, u64::from(pf_max()) * ROW_BYTES as u64)?;
        Ok(Some(Self {
            start: layers.start,
            end: layers.end,
            active: true,
            host,
        }))
    }

    pub(super) fn record(
        &self,
        r: &mut Recorder<'_>,
        buf: &Buffer,
        addr: [u64; 3],
        nr: u32,
        n: u32,
        direction: Direction,
    ) {
        let mut offset = 0;
        r.barrier();
        for (ptr, width) in addr.into_iter().zip(WIDTHS) {
            let base = ptr - buf.addr;
            let len = u64::from(nr) * width;
            if direction == Direction::Send {
                r.copy(buf, base, &self.host, offset, len);
            } else {
                r.copy(&self.host, offset, buf, base, len);
                if n > nr {
                    r.fill(buf, base + len, u64::from(n - nr) * width, 0);
                }
            }
            offset += len;
        }
        r.barrier();
    }

    fn exchange(&mut self, data: &mut [u8], direction: Direction) {
        // SAFETY: Heap::Host requires HOST_COHERENT. Each worker exclusively
        // owns this mapping. Prior submissions completed their host barrier
        // and fence before the worker touches it. Upload precedes submission.
        let mapped = &mut unsafe { self.host.bytes_mut() }[..data.len()];
        let (src, dst) = if direction == Direction::Send {
            (mapped, data)
        } else {
            (data, mapped)
        };
        parallel_copy(dst, src);
    }
}
fn parallel_copy(dst: &mut [u8], src: &[u8]) {
    assert_eq!(dst.len(), src.len());
    if src.len() < 1 << 20 {
        dst.copy_from_slice(src);
    } else {
        use rayon::prelude::*;
        dst.par_chunks_mut(1 << 20)
            .zip(src.par_chunks(1 << 20))
            .for_each(|(to, from)| to.copy_from_slice(from));
    }
}

#[derive(Clone, Debug)]
pub struct Plan {
    pub model: PathBuf,
    pub devices: Vec<[u8; 16]>,
    /// Exclusive ends of all stages except the last, in device order.
    pub cuts: Vec<usize>,
    pub ctx: u32,
    /// Optional per-rank limits in bytes. Empty means the physical budgets.
    pub caps: Vec<u64>,
    /// Audit-only injected delay immediately before the receiver reads.
    pub delay_ms: u64,
    pub audit: bool,
    /// Full weights on the first rank. Only prefill uses the second.
    pub handoff: bool,
}

impl Plan {
    pub fn validate(&self) -> Check<()> {
        self.check().map(drop)
    }
    pub fn validate_replicas(&self) -> Check<()> {
        self.common()?;
        if self.devices.len() < 2 || self.handoff || !self.cuts.is_empty() {
            return Err("replicas need distinct devices without cuts or migration".into());
        }
        Ok(())
    }
    fn common(&self) -> Check<()> {
        if (!self.caps.is_empty() && self.caps.len() != self.devices.len())
            || self.caps.contains(&0)
        {
            return Err("supply one positive cap per rank".into());
        }
        if self.delay_ms > 2000 || self.delay_ms != 0 && !self.audit {
            return Err("delay requires audit and at most 2000 ms".into());
        }
        if self.handoff && (self.devices.len() < 2 || self.ctx > 131072) {
            return Err("handoff requires multiple devices and at most 131072 context".into());
        }
        if self.devices.contains(&[0; 16]) {
            return Err("zero UUID".into());
        }
        if !(4096..=131072).contains(&self.ctx) && self.ctx != 262144
            || !self.ctx.is_multiple_of(1024)
        {
            return Err("only untiered Q8 contexts 4096..131072 aligned to 1024, or 262144".into());
        }
        if pf_batch() != pf_max()
            || prefill_format() != PrefillFormat::F16
            || [
                "PF_LAYERS",
                "PF_EXACT",
                "PF_RF",
                "PF_SINGLE",
                "PF_KV_SWEEP",
                "KV_HOT",
            ]
            .iter()
            .any(|k| std::env::var_os(k).is_some())
        {
            return Err("requires plain F16 prefill, no expert batch or debug overrides".into());
        }
        let mut ids = std::collections::HashSet::new();
        if self.devices.is_empty() || self.devices.iter().any(|id| !ids.insert(*id)) {
            return Err("expected unique device UUIDs".into());
        }
        Ok(())
    }
    fn check(&self) -> Check<Schedule> {
        self.common()?;
        if self.devices.len() != self.cuts.len() + 1 {
            return Err("supply one fewer layer cut than devices".into());
        }
        qwen::LAYOUT.compile(&self.cuts, pf_max() as usize, self.handoff)
    }
    pub fn balanced_cuts(speeds: &[u32]) -> Check<Vec<usize>> {
        qwen::LAYOUT.balance(speeds, |_, _| true)
    }
    pub fn fit(&mut self, w: &model::Weights, speeds: &[u32]) -> Check<()> {
        self.check()?;
        qwen::validate(w)?;
        if speeds.len() != self.devices.len() {
            return Err("one speed per device required".into());
        }
        self.cuts = placement::fit(self, w, speeds)?;
        self.validate()
    }
}

struct Rank {
    tx: Option<SyncSender<Command>>,
    rx: Option<Receiver<Check<Reply>>>,
    join: Option<JoinHandle<()>>,
}
impl Rank {
    fn send(&self, c: Command) -> Check<()> {
        self.tx
            .as_ref()
            .unwrap()
            .try_send(c)
            .map_err(|_| "worker unavailable or busy".to_string())
    }
    fn recv(&self) -> Check<Reply> {
        self.rx
            .as_ref()
            .unwrap()
            .recv_timeout(WAIT)
            .map_err(|e| format!("worker: {e}"))?
    }
}
impl Drop for Rank {
    fn drop(&mut self) {
        self.tx.take();
        self.rx.take();
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Key {
    epoch: u64,
    pos: u32,
    n: u32,
    decode: bool,
}
struct Packet {
    key: Key,
    ids: Vec<u32>,
    prev: [Option<u32>; 2],
    data: Vec<u8>,
    sampler: Option<Box<SampleParams>>,
}
enum Command {
    Load,
    Reset(u64),
    Park(u64, u32),
    Resume(u64, u32),
    Export(u64, u32),
    Import(u64, u32, usize, Vec<u8>),
    Run(Packet),
}
enum Reply {
    Price(u64, u64, u64),
    Ready,
    State(u64, u32, Vec<u8>),
    Complete(Packet, Trace, Option<u32>),
}

#[test]
fn qwen_cuts() {
    assert!(qwen::LAYOUT.compile(&[1], 1024, false).is_err());
    for k in qwen::LAYOUT.first_cut..N_LAYER {
        let plan = qwen::LAYOUT.compile(&[k], 1024, true).unwrap();
        assert_eq!(plan.packet_bytes(1), Some(40976));
        assert_eq!(plan.ranks[1].prefill, k..N_LAYER);
    }
}
