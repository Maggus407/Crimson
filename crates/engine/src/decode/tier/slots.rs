use super::*;

impl<'g> Decoder<'g> {
    /// Blocks promoted into the slot cache over the decoder's life, (trunk caches, MTP cache) (TODO
    /// DC2): one small submission that reads every cache's counter. Zeros without slots.
    pub fn slot_promotions(&self) -> Result<[u64; 2]> {
        let h = self.slot_hand_sums(None)?;
        Ok([0, 1].map(|g| self.trace.promoted[g] + h[g]))
    }

    /// The `hand` counters of the slot blocks (slots given out since the last clear), summed per group.
    pub(super) fn slot_hand_sums(&self, mut timing: Option<&mut SlotTiming>) -> Result<[u64; 2]> {
        let n = self.slotbufs.len();
        if n == 0 {
            return Ok([0, 0]);
        }
        let start = timing.as_ref().map(|_| std::time::Instant::now());
        if let Some(buffer) = &self.slot_readback {
            // Keep the live sweep and host budget checks even on reuse.
            #[cfg(feature = "kv-sweep")]
            self.gpu.sweep_budget(0, false)?;
            self.gpu.check_budget(Heap::Host, 4 * n as u64, 0)?;
            if let (Some(timing), Some(start)) = (timing, start) {
                timing.budget_ns = start.elapsed().as_nanos();
            }
            return self.read_slot_hands(&mut buffer.borrow_mut());
        }
        let mut st = self.gpu.buffer(Heap::Host, 4 * n as u64)?;
        if let (Some(timing), Some(start)) = (timing.as_mut(), start) {
            timing.allocate_ns = start.elapsed().as_nanos();
        }
        let result = self.read_slot_hands(&mut st);
        let start = timing.as_ref().map(|_| std::time::Instant::now());
        self.gpu.free(st);
        if let (Some(timing), Some(start)) = (timing, start) {
            timing.free_ns = start.elapsed().as_nanos();
        }
        result
    }

    fn read_slot_hands(&self, st: &mut Buffer) -> Result<[u64; 2]> {
        let n = self.slotbufs.len();
        assert_eq!(st.size, 4 * n as u64);
        self.gpu.once(|r| {
            for (i, b) in self.slotbufs.iter().enumerate() {
                r.copy(b, 0, st, 4 * i as u64, 4);
            }
        })?;
        // SAFETY: once waited for every word to be written to this mapped buffer.
        let mut words = unsafe { st.bytes_mut() }
            .chunks_exact(4)
            .map(|w| u64::from(u32::from_le_bytes(w.try_into().unwrap())));
        let mtp = words.next_back().unwrap();
        Ok([words.sum(), mtp])
    }
}
