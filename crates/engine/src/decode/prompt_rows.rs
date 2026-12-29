//! Only the two host allocations already priced by prefill_gather_bytes.
//! No token, position, address into a model or live vector may outlast
//! the request. A cancelled job may drop either allocation on its own.
use super::*;

pub(super) struct Storage {
    limit: usize,
    idle: [Vec<f32>; 2],
    uses: u64,
    parallel: bool,
}

impl Storage {
    pub(super) fn new(
        gpu: &Gpu,
        q8: bool,
        timed: bool,
        vision: bool,
        seqs: usize,
    ) -> Option<Box<Self>> {
        let parallel = match std::env::var("CRIMSON_PLE_POOL").as_deref() {
            Ok("1") => false,
            Ok("rayon") => true,
            _ => return None,
        };
        if !cfg!(feature = "kv-overlap")
            || !q8
            || timed
            || vision
            || seqs != 1
            || pf_batch() != 8192
            || !Decoder::xtx_prefill_for(&gpu.name, pf_max(), pf_batch())
        {
            return None;
        }
        let limit = model::ple::WIDTH * pf_batch() as usize;
        assert_eq!(
            Decoder::prefill_gather_bytes(pf_batch(), 1),
            2 * limit as u64 * 4
        );
        Some(Box::new(Self {
            limit,
            idle: Default::default(),
            uses: 0,
            parallel,
        }))
    }

    fn take(&mut self, slot: usize) -> Vec<f32> {
        let v = std::mem::take(&mut self.idle[slot]);
        self.uses += u64::from(v.capacity() != 0);
        v
    }

    fn keep(&mut self, mut rows: [Vec<f32>; 2]) {
        for v in &mut rows {
            if v.capacity() > self.limit {
                *v = Vec::new();
            } else {
                // A short tail may have truncated a longer live vector.
                v.resize(v.capacity(), 0.0);
                v.fill(0.0);
                v.clear();
            }
        }
        if rows[1].capacity() == 0 && self.idle[1].capacity() != 0 {
            rows[1] = std::mem::take(&mut self.idle[1]);
        }
        rows.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
        self.idle = rows;
    }
}

impl Drop for Storage {
    fn drop(&mut self) {
        let bytes = self.idle.iter().map(|x| x.capacity() * 4).sum::<usize>();
        eprintln!(
            "engine: PLE host reuses={} retained={} rayon={}",
            self.uses, bytes, self.parallel
        );
    }
}

impl Decoder<'_> {
    pub(crate) fn prompt_storage(&mut self, slot: usize) -> Vec<f32> {
        self.prompt_rows
            .as_mut()
            .map_or_else(Vec::new, |p| p.take(slot))
    }

    pub(crate) fn return_prompt_storage(&mut self, rows: [Vec<f32>; 2]) {
        if let Some(storage) = &mut self.prompt_rows {
            storage.keep(rows);
        }
    }

    pub(crate) fn pooled_rows(&self) -> bool {
        self.prompt_rows.is_some()
    }

    pub(crate) fn pooled_gather_thread(&self) -> bool {
        self.prompt_rows.as_ref().is_some_and(|p| p.parallel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_empty_exclusive_allocations_in_budget() {
        let mut p = Storage {
            limit: 32,
            idle: Default::default(),
            uses: 0,
            parallel: false,
        };
        assert_eq!(p.take(0).capacity(), 0);
        p.keep([vec![7.; 15], vec![8.; 32]]);
        let held = p.take(0);
        assert!(held.is_empty());
        assert_eq!(held.capacity(), 32);
        assert_eq!(p.take(0).capacity(), 0);
        assert_eq!(p.take(1).capacity(), 15);
        assert_eq!(p.uses, 2);
        p.keep([held, vec![2.; 33]]);
        assert_eq!(p.take(1).capacity(), 0);
        assert_eq!(p.take(0).capacity(), 32);
    }
}
