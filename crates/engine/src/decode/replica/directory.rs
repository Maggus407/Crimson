//! Validate the host layout and record the fenced replica transfer.
use super::*;

pub(super) struct Stable<'g> {
    pub(super) restore: Commands<'g>,
    pub(super) local: bool,
    pub(super) changes: u64,
}

impl Drop for Stable<'_> {
    fn drop(&mut self) {
        eprintln!(
            "engine: fixed expert directory switches={} local={}",
            self.changes, self.local
        );
    }
}

fn offset(at: Option<u64>, size: u64) -> Result<u64> {
    let dir = at.unwrap_or(PAYLOAD);
    if dir < PAYLOAD
        || !dir.is_multiple_of(256)
        || dir
            .checked_add(DIRECTORY_BYTES)
            .is_none_or(|end| end > size)
    {
        return Err(invalid());
    }
    Ok(dir)
}

impl<'g> Decoder<'g> {
    pub(super) fn configure_table(
        &mut self,
        weights: &'g DeviceWeights,
        masks: &[[u64; 4]],
        mode: Option<&str>,
    ) -> Result<()> {
        let pf = self.pf.as_ref().ok_or_else(invalid)?;
        let tail = pf.expert_directory();
        let dir = offset(tail, pf.buf.size)?;
        let mut supplement = tail::Tail::open(self, masks, mode, tail.is_some())?;
        let mut host = Vec::new();
        let mut offset = 0u64;
        let mut directory = Vec::new();
        let mut tables = Vec::new();
        let mut copies = Vec::new();
        let mut sources = Vec::new();
        let mut selected = 0;
        for (i, (l, mask)) in self.layers.iter().zip(masks).enumerate() {
            let w = l.moe;
            if !w.gu_host || !w.down_host {
                return Err(invalid());
            }
            let chosen: [bool; EXPERTS] =
                std::array::from_fn(|id| mask[id / 64] & (1u64 << (id % 64)) != 0);
            selected += chosen.iter().filter(|v| **v).count();
            for (name, mat, ty, size) in [
                ("gate", w.gate, GgmlType::IQ4_XS, 136u64 << 20),
                ("up", w.up, GgmlType::IQ4_XS, 136u64 << 20),
                ("down", w.down, GgmlType::Q4_K, 144u64 << 20),
            ] {
                let t = weights
                    .get(&format!("blk.{i}.ffn_{name}_exps.weight"))
                    .ok_or_else(invalid)?;
                let arena = weights.arenas.get(t.arena).ok_or_else(invalid)?;
                let stride = size / EXPERTS as u64;
                if t.heap != Heap::Host
                    || t.ty != ty
                    || mat.ty != ty
                    || t.bytes != size
                    || mat.stride != stride
                    || t.addr != mat.addr
                    || arena.buffer.addr.checked_add(t.offset) != Some(t.addr)
                    || !t.offset.is_multiple_of(4)
                    || t.addr.checked_add(size).is_none()
                    || t.offset
                        .checked_add(size)
                        .is_none_or(|end| end > arena.buffer.size)
                {
                    return Err(invalid());
                }
                if matches!(mode, Some("move128" | "move64" | "return128")) {
                    sources.push((&arena.buffer, t.offset));
                }
                tables.push((
                    mat.addr,
                    pf.buf.addr + dir + tables.len() as u64 * ROW_BYTES,
                ));
                for (id, &local) in chosen.iter().enumerate() {
                    let source = id as u64 * stride;
                    if tail.is_some() {
                        host.extend_from_slice(&(mat.addr + source).to_ne_bytes());
                    }
                    let address = if local {
                        let at = offset;
                        offset += stride;
                        copies.push((t.arena, t.offset + source, &pf.buf, at, stride));
                        pf.buf.addr + at
                    } else if let Some(ext) = supplement.as_mut()
                        && ext.selected(i, id)
                    {
                        let (buf, at) = ext.part(stride)?;
                        copies.push((t.arena, t.offset + source, buf, at, stride));
                        buf.addr + at
                    } else {
                        mat.addr + source
                    };
                    directory.extend_from_slice(&address.to_ne_bytes());
                }
            }
        }
        if let Some(ext) = &supplement {
            ext.check()?
        }
        if selected != SLOTS || offset != PAYLOAD || directory.len() > 65536 {
            return Err(invalid());
        }
        // Reserve empty recordings at setup, before the first long prefill.
        // Neither command embeds an address or needs a queue submission.
        let (move_empty, direct_empty) = if matches!(mode, Some("move128" | "move64")) {
            let start = Instant::now();
            let pair = (
                Some(self.gpu.record(false)?.finish()?),
                Some(self.gpu.record(false)?.finish()?),
            );
            eprintln!(
                "engine: {} prepared buffers=2 setup_us={}",
                mode.unwrap(),
                start.elapsed().as_micros()
            );
            pair
        } else {
            (None, None)
        };
        let moves = if matches!(mode, Some("move128" | "move64" | "return128")) {
            Some(Box::new(relocate::Relocate::new(
                masks,
                sources,
                pf.buf.addr,
                &directory,
                dir,
                move_empty,
                supplement
                    .as_ref()
                    .map(|s| tail::Pinned(s.extra))
                    .unwrap_or_default(),
            )?))
        } else {
            None
        };
        let mut rec = self.gpu.record(false)?;
        rec.barrier();
        for (arena, source, target, dest, len) in copies {
            rec.copy(&weights.arenas[arena].buffer, source, target, dest, len);
        }
        rec.update_words(&pf.buf, dir, &directory);
        rec.barrier();

        // The extra 64 KiB have a separate lifetime from the payload.
        // Before making the indirect kernels visible, fill every entry
        // with its validated original address and fence the write.
        let stable = if tail.is_some() {
            if host.len() != directory.len() {
                return Err(invalid());
            }
            let mut r = self.gpu.record(false)?;
            r.barrier();
            r.update_words(&pf.buf, dir, &host);
            r.barrier();
            let restore = r.finish()?;
            self.gpu.run(&restore)?;
            Some(Stable {
                restore,
                local: false,
                changes: 0,
            })
        } else {
            None
        };
        self.replica = Some(Box::new(Replica {
            stable,
            pool: recycle::Pool::enabled(),
            copy: rec.finish()?,
            tables,
            previous: None,
            last_ns: 0,
            moves,
            direct_empty,
            return_probe: mode == Some("return128"),
            short: mode == Some("move64"),
            shadow_host: matches!(mode, Some("shadow128" | "move128" | "move64" | "return128"))
                .then_some(masks.len()),
            shadow: None,
        }));
        if tail.is_some() {
            self.swap_tables();
            // The one-time change to indirect readers must invalidate
            // recordings made before configuration. Restore on failure.
            if let Err(e) = self.rerecord_every() {
                self.swap_tables();
                self.replica = None;
                if matches!(e, gpu::Error::DeviceLost(_)) {
                    return Err(e);
                }
                self.rerecord_every().map_err(|why| match why {
                    gpu::Error::Missing(s) => gpu::Error::Shader(s),
                    other => other,
                })?;
                return Err(e);
            }
            eprintln!(
                "engine: fixed expert directory offset={dir} bytes={} host_layers={}",
                host.len(),
                masks.len()
            );
        }
        eprintln!("engine: {selected} routed experts can reuse prefill scratch during decode");
        Ok(())
    }
}

impl Decoder<'_> {
    pub(in crate::decode) fn fixed_directory(&self) -> bool {
        self.replica.as_ref().is_some_and(|r| r.stable.is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn directory_is_disjoint_and_fully_priced() {
        assert_eq!(offset(None, REQUIRED).unwrap(), PAYLOAD);
        let at = REQUIRED + 256;
        assert_eq!(offset(Some(at), at + DIRECTORY_BYTES).unwrap(), at);
        for bad in [
            None,
            Some(at),
            Some(PAYLOAD),
            Some(PAYLOAD - 256),
            Some(1),
            Some(u64::MAX),
        ] {
            assert!(offset(bad, REQUIRED - 1).is_err());
        }
        assert!(offset(Some(at), at + DIRECTORY_BYTES - 1).is_err());
        assert!(offset(Some(at + 1), u64::MAX).is_err());
        assert!(offset(Some(u64::MAX - 255), u64::MAX).is_err());
        assert!(offset(Some(PAYLOAD - 256), u64::MAX).is_err());
        const { assert!(9 * 3 * ROW_BYTES <= DIRECTORY_BYTES) }
    }
}
