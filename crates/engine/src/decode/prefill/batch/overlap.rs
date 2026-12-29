//! Overlap a cold K/V history copy with the three preceding GDN layers.
//! The ring alias is used by only one attention layer at a time. Its
//! append reaches the host mirror before the next iteration starts.
use super::*;

const GROUP: usize = 4;
const ATTENTION: usize = GROUP - 1;

impl<'g> Decoder<'g> {
    pub(super) fn overlap_bytes(&self, pf: &Prefill, pos: u32, nr: u32) -> Option<u64> {
        if !self.gpu.has_copy_queue()
            || self.timed
            || self.span
            || trace::on()
            || pf.xtx.is_none()
            || pf.pair.as_ref()?.local.is_none()
            || self.layers.len() != N_LAYER
            || !self.layers.iter().enumerate().all(|(i, layer)| {
                matches!(&layer.mixer, Mixer::Attn(..)) == (i % GROUP == ATTENTION)
            })
        {
            return None;
        }
        pf.batch.as_ref()?.history.as_ref()?;
        // Avoid more submissions than the original path for a short history.
        self.history_bytes(pos, nr).filter(|&n| n >= 8 << 20)
    }

    pub(super) fn run_overlapped(
        &self,
        pf: &mut Prefill,
        base: &Addrs,
        parts: &[Part],
        pos: u32,
        mtp: bool,
        bytes: u64,
    ) -> Result<()> {
        const { assert!(N_LAYER == 40) }
        let gpu = self.gpu;
        for ia in 0..N_LAYER / GROUP {
            let from = ia * GROUP;
            let attn = from + ATTENTION;
            // GDN, expert and embedding work use their own state, model
            // weights and the batch scratch. The second queue touches only
            // this layer's host mirror and the sweep pool's shared suffix.
            let mut independent = self.begin_prefill(commands::Part::Independent)?;
            independent.barrier();
            self.record_batch(&mut independent, pf, base, parts, pos, mtp, from..attn);
            let independent = independent.finish()?;
            let mut history = self.begin_prefill(commands::Part::History)?;
            let kernel = pf.batch.as_ref().unwrap().history.as_ref().unwrap();
            let copied = self.record_history(&mut history, kernel, ia, pos);
            if copied != bytes {
                return Err(gpu::Error::Missing("invalid KV history copy length".into()));
            }
            let history = history.finish()?;
            let mut tail = self.begin_prefill(commands::Part::Attention)?;
            tail.barrier();
            self.record_layers(
                &mut tail,
                pf,
                base,
                parts,
                pos,
                mtp,
                attn..attn + 1,
                Some(attn),
            );
            tail.barrier_host();
            let tail = tail.finish()?;
            gpu.run_copy_join(&independent, &history, &tail)?;
            self.retire_prefill(commands::Part::Independent, independent);
            self.retire_prefill(commands::Part::History, history);
            self.retire_prefill(commands::Part::Attention, tail);
            self.joined_history(copied);
        }
        static REPORTED: std::sync::Once = std::sync::Once::new();
        REPORTED.call_once(|| {
            eprintln!("engine: XTX four-workgroup KV history shader");
            eprintln!(
                "engine: XTX concurrent KV history start={pos} layers=10 bytes={}",
                bytes * 10
            );
        });
        Ok(())
    }
}
