//! Opt-in solo verification. Keep every four-column shader within its
//! existing bounds, including the 32-slot expert ballot and KV promotion.
//! One command buffer runs a layer across all tiles, then the full head.
//! Only the accepted prefix is replayed into the live recurrent state.
use super::*;
mod layout;
mod record;
use layout::*;

pub const MAX_VERIFY_COLS: usize = 12;

/// Requested (device, BAR) bytes above the normal four-column decoder.
pub fn wide_verify_bytes() -> (u64, u64) {
    (Layout::new(0).1, BAR)
}

/// A tiled window and MTP catch-up advance the attention cutoff inside
/// one submission. A restored ring must mirror through the last tile while
/// retaining the first tile's ring prefix. Prefill has a single cutoff.
pub(super) fn mirror_cutoff(pos: u32, n: u32, hot: u32, first: u32, grain: u32) -> u32 {
    let last = if n <= (MAX_VERIFY_COLS + MAX_DRAFT) as u32 {
        (pos + n.saturating_sub(1) + crate::attn::HOT_AHEAD).saturating_sub(hot)
    } else {
        first
    };
    last.next_multiple_of(grain).min(pos)
}

fn supported(seats: usize, q8: bool, name: &str) -> bool {
    matches!(seats, 1 | 2)
        && q8
        && name
            .split(" (")
            .next()
            .unwrap_or("")
            .ends_with("RX 7900 XTX")
}

fn solo_text(pair: bool, image: bool, delta: u32) -> bool {
    !pair && !image && delta == 0
}

fn discard<T>(windows: &mut [Option<T>], commits: &mut [Option<T>]) {
    for entry in windows.iter_mut().chain(commits) {
        *entry = None;
    }
}

pub(super) fn trace_verify(kind: &str, seat: usize, cols: usize) {
    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *TRACE.get_or_init(|| std::env::var("CRIMSON_TRACE_VERIFY").as_deref() == Ok("1")) {
        eprintln!("verify kind={kind} seat={seat} cols={cols}");
    }
}

pub(super) struct Wide<'g> {
    pub buf: Buffer,
    pub step: Buffer,
    layout: Layout,
    pub windows: [Option<Commands<'g>>; MAX_VERIFY_COLS - MAX_COLS],
    commits: [Option<Commands<'g>>; TILES - 1],
}

impl Wide<'_> {
    pub(super) fn invalidate(&mut self) {
        discard(&mut self.windows, &mut self.commits);
    }

    pub(super) fn destroy(mut self, g: &Gpu) {
        self.invalidate();
        g.free(self.step);
        g.free(self.buf);
    }
}

impl<'g> Decoder<'g> {
    /// Maximum width available to this solo generation. Paired, quiet,
    /// diagnostic and plain-mixer windows retain their original contract.
    pub fn verify_cols(&self) -> usize {
        self.cols_for(self.image_prompt, self.mpos_tail.1)
    }

    /// Before prompt placement, the live image flag and M-RoPE offset still
    /// belong to the previous request. A new text prompt resets both.
    pub fn prompt_verify_cols(&self, has_images: bool) -> usize {
        self.cols_for(has_images, 0)
    }

    fn cols_for(&self, image: bool, delta: u32) -> usize {
        if self.wide.is_some()
            && self.split.is_none()
            && solo_text(self.pair.is_some(), image, delta)
            && self.elog.is_none()
            && self.skip.is_empty()
            && !self.k.hcf.shape.plain
        {
            MAX_VERIFY_COLS
        } else {
            MAX_COLS
        }
    }

    /// Request wider solo windows after all mandatory allocations. Leave
    /// the decoder at W4 on unsupported devices or insufficient headroom.
    /// Allocation and device errors after admission remain fatal.
    pub fn try_wide_verify(&mut self, headroom: u64) -> Result<()> {
        let g = self.gpu;
        if self.wide.is_some() || !supported(self.seq_count(), self.kv_q8, &g.name) {
            return Ok(());
        }
        let (device, bar) = wide_verify_bytes();
        let shared = g.heap_index(Heap::Device)? == g.heap_index(Heap::Bar)?;
        let reserve = headroom.saturating_add(g.device_keep());
        if !fits(shared, device, bar, reserve, |heap, need, keep| {
            g.check_budget(heap, need, keep)
        })? {
            return Ok(());
        }
        let buf = crate::pending::buffer(g, Heap::Device, device)?;
        let step = crate::pending::buffer(g, Heap::Bar, bar)?;
        let (layout, used) = Layout::new(buf.addr);
        assert_eq!(used, device);
        self.wide = Some(Wide {
            buf: buf.commit(),
            step: step.commit(),
            layout,
            windows: std::array::from_fn(|_| None),
            commits: std::array::from_fn(|_| None),
        });
        Ok(())
    }

    pub(super) fn wide_run(
        &mut self,
        toks: &[u32],
        pos: u32,
        ples: &[f32],
        params: &[SampleParams],
    ) -> Result<(Vec<Pick>, Option<gpu::Timings>)> {
        let n = toks.len();
        assert!(n > MAX_COLS && n <= self.verify_cols());
        assert_eq!(ples.len(), n * 2048);
        assert!(pos as usize + n <= self.ctx as usize);
        self.flush()?;
        self.tier_before(tier::TRUNK, pos, n as u32)?;
        let slot = n - MAX_COLS - 1;
        if self.wide.as_ref().unwrap().windows[slot].is_none() {
            let cmd = self.record_wide(n)?;
            self.wide.as_mut().unwrap().windows[slot] = Some(cmd);
        }
        let tw = std::time::Instant::now();
        let wide = self.wide.as_mut().unwrap();
        // SAFETY: the previous submission has completed. Token IDs stay
        // live in the regular header until MTP has caught up.
        let step = unsafe { self.step.bytes_mut() };
        for (c, tok) in toks.iter().enumerate() {
            let at = STEP_WIN_TOK as usize + c * 4;
            step[at..at + 4].copy_from_slice(&tok.to_le_bytes());
        }
        // SAFETY: no in-flight GPU operations read the mapped BAR block.
        let b = unsafe { wide.step.bytes_mut() };
        headers(b, pos, n, false);
        for (src, dst) in ples.iter().zip(b[PLE as usize..].chunks_exact_mut(4)) {
            dst.copy_from_slice(&src.to_le_bytes());
        }
        for (c, p) in params.iter().enumerate() {
            let at = PARAMS as usize + c * STEP_WIN_PARAMS_STRIDE as usize;
            b[at..at + p.as_bytes().len()].copy_from_slice(p.as_bytes());
        }
        self.host.write_s += tw.elapsed().as_secs_f64();
        let tm = self.gpu.run(wide.windows[slot].as_ref().unwrap())?;
        let read = std::time::Instant::now();
        let outs = (0..n).map(|i| Pick::from_bytes(&b[output(i)..])).collect();
        self.host.readback_s += read.elapsed().as_secs_f64();
        self.win_last = (n as u32, self.ws.logits + MAX_VERIFY_COLS as u64 * ROW);
        self.win_pos = pos;
        self.h_src = HSrc::Lost;
        self.awaiting = n as u32;
        Ok((outs, tm))
    }

    pub(super) fn flush_wide(&mut self) -> Result<()> {
        let n = self.commit as usize;
        let slot = n.div_ceil(MAX_COLS) - 2;
        if self.wide.as_ref().unwrap().commits[slot].is_none() {
            let cmd = self.record_wide_commit(n)?;
            self.wide.as_mut().unwrap().commits[slot] = Some(cmd);
        }
        let wide = self.wide.as_mut().unwrap();
        // SAFETY: flush is synchronous and the previous window is complete.
        headers(unsafe { wide.step.bytes_mut() }, self.win_pos, n, true);
        self.gpu.run(wide.commits[slot].as_ref().unwrap())?;
        self.commit = 0;
        Ok(())
    }

    pub(super) fn wide_out(&mut self, col: usize) -> SampleOut {
        let wide = self.wide.as_mut().unwrap();
        // SAFETY: the sampling command has completed with a host barrier.
        let b = unsafe { wide.step.bytes_mut() };
        let at = output(col);
        SampleOut::from_bytes(&b[at..at + SampleOut::BYTES as usize])
    }

    pub(super) fn verify_logits(&self) -> (&Buffer, u64) {
        if self.win_last.0 as usize > MAX_COLS {
            let wide = self.wide.as_ref().unwrap();
            (&wide.buf, wide.layout.logits)
        } else {
            (&self.wscratch.buffer, self.ws.logits)
        }
    }
}

fn output(col: usize) -> usize {
    OUT as usize + col * STEP_WIN_OUT_STRIDE as usize
}

#[test]
fn solo_after_pair_or_abort_requires_clean_text_positions() {
    for n in 1..=5 {
        assert_eq!(
            supported(n, true, "AMD Radeon RX 7900 XTX (RADV NAVI31)"),
            n <= 2
        );
    }
    assert!(!supported(2, false, "RX 7900 XTX"));
    assert!(!supported(1, true, "RX 7900 XT"));
    for (pair, image, delta, allowed) in [
        (false, false, 0, true),
        (true, false, 0, false),
        (false, false, 0, true),
        (false, true, 0, false),
        (false, true, 80, false),
        (false, false, 80, false),
        (false, false, 0, true),
    ] {
        assert_eq!(solo_text(pair, image, delta), allowed);
    }
}

#[test]
fn seat_changes_drop_both_recordings() {
    let mut windows = [None; 8];
    let mut commits = [None; 2];
    for seat in ['A', 'B', 'A'] {
        assert!(windows.iter().chain(&commits).all(Option::is_none));
        windows.fill(Some(seat));
        commits.fill(Some(seat));
        discard(&mut windows, &mut commits);
    }
}

fn fits(
    shared: bool,
    device: u64,
    bar: u64,
    reserve: u64,
    check: impl Fn(Heap, u64, u64) -> std::result::Result<(), gpu::Error>,
) -> Result<bool> {
    let budget =
        check(Heap::Device, device + if shared { bar } else { 0 }, reserve).and_then(|_| {
            if shared {
                Ok(())
            } else {
                check(Heap::Bar, bar, 0)
            }
        });
    match budget {
        Ok(()) => Ok(true),
        Err(e @ gpu::Error::OutOfBudget { .. }) => {
            eprintln!("engine: using four-column verification: {e}");
            Ok(false)
        }
        Err(e) => Err(e),
    }
}

#[test]
fn budget_shortfall_falls_back_but_device_errors_propagate() {
    for (shared, vram, bar, ok) in [
        (true, 15, 0, true),
        (true, 14, 0, false),
        (false, 13, 2, true),
        (false, 12, 2, false),
        (false, 13, 1, false),
    ] {
        assert_eq!(
            fits(shared, 10, 2, 3, |heap, bytes, reserve| {
                let free = if matches!(heap, Heap::Device) {
                    vram
                } else {
                    bar
                };
                let need = bytes + reserve;
                if need <= free {
                    Ok(())
                } else {
                    Err(gpu::Error::OutOfBudget { heap, need, free })
                }
            })
            .unwrap(),
            ok
        );
    }
    assert!(matches!(
        fits(false, 10, 2, 3, |_, _, _| Err(gpu::Error::DeviceLost(
            "test".into()
        ))),
        Err(gpu::Error::DeviceLost(_))
    ));
}
