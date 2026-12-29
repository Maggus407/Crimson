//! Close the active sequence and account for partially consumed prompts.
use super::*;

// Limit the unused capacity carried into the session to 16 KiB,
// even if an unexpectedly long generation grew the vector.
const EXTRA: usize = 4096;

pub(super) fn extra(len: usize, limit: usize) -> usize {
    limit.min(EXTRA).min(len)
}

pub(super) fn sequence(prompt: &[u32], limit: usize, enabled: bool) -> Vec<u32> {
    let space = if enabled {
        extra(prompt.len(), limit)
    } else {
        0
    };
    suffix::with_room(prompt, space)
}

fn completed(seq: &mut Vec<u32>, enabled: bool) -> Vec<u32> {
    if enabled && seq.capacity() - seq.len() <= EXTRA {
        static ACTIVE: std::sync::Once = std::sync::Once::new();
        ACTIVE.call_once(|| eprintln!("engine: moved completed session sequence"));
        std::mem::take(seq)
    } else {
        seq.clone()
    }
}

impl Gen<'_> {
    /// Books the sequence into the session (the decoder must be on this generation's sequence) and
    /// gives the result.
    pub fn finish(mut self, sess: &mut Session) -> Generated {
        if self.phase == Phase::Rounds {
            // stopped from outside between two rounds
            self.cancelled = true;
            self.rounds_done();
        }
        // Preserve the plain answer before transferring ownership. Session
        // markers belong only to the stored sequence. Gen::book still
        // takes a copy while both live users can change their vectors.
        let tokens = self.seq.get(self.np..).unwrap_or(&[]).to_vec();
        if !self.cut && self.phase == Phase::Done {
            sess.fed = self.pos0;
            sess.seq = completed(&mut self.seq, self.move_sequence);
            self.plan.mark(&mut sess.seq);
            sess.spec = self.spec;
            sess.np = self.np;
            if !self.defer_end {
                sess.pin(self.np - 1);
            }
            if !self.cancelled {
                sess.complete_lease(&mut self.st);
            }
            let index = std::mem::take(&mut self.index);
            sess.keep_index(self.cfg.suffix.map(|_| index));
        }
        // The last prompt token is decoded in the first generation round.
        // On a disconnect, only count prompt work actually submitted.
        if tokens.is_empty() {
            self.st.prompt_unread = self.np - self.pos;
        }
        Generated {
            tokens,
            eog: self.eog,
            stats: self.st,
            drafts: self.drafts_log,
            first_logits: self.first_logits,
            cancelled: self.cancelled,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn move_preserves_full_and_partial_answers_without_reallocation() {
        for n in [2, 170, 65536, 1_000_000] {
            let prompt = vec![37; n];
            for answer in [0, 1, n.min(512)] {
                let mut seq = sequence(&prompt, 512, true);
                let storage = seq.as_ptr();
                seq.extend(std::iter::repeat_n(71, answer));
                let out = seq[n..].to_vec();
                let mut session = completed(&mut seq, true);
                assert!(seq.is_empty());
                assert_eq!(storage, session.as_ptr());
                assert_eq!(session[..n], prompt);
                assert_eq!(&session[n..], &out);
                session[0] = 33;
                assert_eq!(out, vec![71; answer]);
                assert_eq!(prompt[0], 37);
            }
        }
    }

    #[test]
    fn disabled_or_excess_capacity_keeps_copy_semantics() {
        for enabled in [false, true] {
            let mut seq = sequence(&[22; 16], usize::MAX, enabled);
            if enabled {
                seq.reserve(EXTRA + 1);
            }
            let copy = completed(&mut seq, enabled);
            assert_ne!(seq.as_ptr(), copy.as_ptr());
            assert_eq!(seq, copy);
            assert_eq!(copy.capacity(), copy.len());
        }
    }
}
