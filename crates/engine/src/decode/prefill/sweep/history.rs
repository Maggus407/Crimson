//! Map the two Q8 planes into their shared history and append regions.
use super::*;

#[cfg(feature = "kv-overlap")]
args!(HistoryArgs {
    src_k: u64,
    dst_k: u64,
    src_v: u64,
    dst_v: u64,
    items: u32,
    pad: u32,
});

impl Decoder<'_> {
    /// Only a whole, active batch can schedule a history load ahead of
    /// its attention layer. The byte count describes K and V together.
    #[cfg(feature = "kv-overlap")]
    pub(in crate::decode::prefill) fn history_bytes(&self, start: u32, nr: u32) -> Option<u64> {
        let w = self.sweep.as_ref()?.active?;
        if w.start != start || w.end != start.checked_add(nr)? {
            return None;
        }
        let cells = start.checked_sub(w.pin)?;
        Some(u64::from(cells) * 2 * CELL)
    }

    /// Both planes of the unpinned history are contiguous. Append and
    /// prefix updates still use the range walker below on queue zero.
    #[cfg(feature = "kv-overlap")]
    pub(in crate::decode::prefill) fn record_history(
        &self,
        r: &mut Recorder,
        kernel: &Kernel,
        ia: usize,
        pos: u32,
    ) -> u64 {
        let pool = self.sweep.as_ref().expect("active sweep");
        let w = pool.active.expect("active window");
        assert!(pos == w.start && w.pin < pos && ia < LAYERS as usize);
        let host = &self.hosts[ia];
        let off = u64::from(w.physical(w.pin, ia as u32)) * CELL;
        let len = u64::from(pos - w.pin) * CELL;
        assert!(off + len <= pool.live_plane() && len.is_multiple_of(16));
        let plane = |i: u64| {
            let from = (i * u64::from(self.ctx) + u64::from(w.pin)) * CELL;
            let to = i * pool.live_plane() + off;
            host.check("history source", from, len);
            pool.buf.check("history target", to, len);
            let (src, dst) = (host.addr + from, pool.buf.addr + to);
            assert_eq!((src | dst) & 15, 0);
            (src, dst)
        };
        let (src_k, dst_k) = plane(0);
        let (src_v, dst_v) = plane(1);
        // Keep the shader's last increment and tail indices in u32.
        let items = u32::try_from(len / 16).unwrap();
        assert!(items <= u32::MAX - 2048);
        let args = HistoryArgs {
            src_k,
            dst_k,
            src_v,
            dst_v,
            items,
            pad: 0,
        };
        r.barrier();
        r.dispatch(kernel, [2, 2, 1], &args);
        r.barrier();
        2 * len
    }

    /// A barrier precedes reuse of the shared suffix. Copy each plane in
    /// one range except when fresh writes cross interleaved prefix pages.
    pub(in crate::decode::prefill) fn sweep_copy(
        &self,
        r: &mut Recorder,
        ia: usize,
        pos: u32,
        load: bool,
    ) -> u64 {
        let Some(pool) = &self.sweep else { return 0 };
        let Some(w) = pool.active else { return 0 };
        let (mut at, end) = if load && pos == w.start {
            (w.pin, w.start)
        } else if !load && pos == w.end {
            (w.start, w.end)
        } else {
            return 0;
        };
        if at >= end {
            return 0;
        }
        #[cfg(feature = "kv-replay")]
        if !load && ia == 0 {
            cancel_marker("record_mirror", w);
        }
        r.phase(if load { "history_h2d" } else { "append_d2h" });
        let (mut copied, mut regions) = (0, 0);
        r.barrier();
        while at < end {
            let next = if at < w.pin {
                end.min((at / PAGE + 1) * PAGE)
            } else {
                end
            };
            let off = u64::from(w.physical(at, ia as u32)) * CELL;
            let bytes = u64::from(next - at) * CELL;
            assert!(off + bytes <= pool.live_plane());
            for plane in 0..2 {
                let src = (plane * u64::from(self.ctx) + u64::from(at)) * CELL;
                let dst = plane * pool.live_plane() + off;
                let host = &self.hosts[ia];
                copied += if load {
                    r.copy_bytes(host, src, &pool.buf, dst, bytes)
                } else {
                    r.copy_bytes(&pool.buf, dst, host, src, bytes)
                };
                regions += 1;
            }
            at = next;
        }
        r.barrier();
        if self.kv_trace() {
            let kind = if load { "history_h2d" } else { "append_d2h" };
            eprintln!("kv_region {} {ia} {kind} {copied} {regions}", w.start);
        }
        copied
    }

    /// Account only copies whose dependent attention has already fenced.
    #[cfg(feature = "kv-overlap")]
    pub(in crate::decode::prefill) fn joined_history(&self, copied: u64) {
        let pool = self.sweep.as_ref().expect("active sweep");
        let (layers, bytes) = pool.joined.get();
        pool.joined.set((layers + 1, bytes + copied));
    }
}

#[cfg(feature = "kv-overlap")]
impl Pool {
    pub(super) fn finish_history(&self) {
        let (layers, bytes) = self.joined.take();
        if layers != 0 {
            eprintln!("engine: XTX joined history layers={layers} h2d_bytes={bytes}");
        }
    }
}
