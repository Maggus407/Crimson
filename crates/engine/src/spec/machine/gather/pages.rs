//! Advise only the pages an 8K gather or a verification window will touch.
//! A failed sample or hint leaves the regular gather in charge of all reads.
use super::{TILE, Weights, ple};
use gguf::GgmlType;
use model::ngram;
use std::io;
use std::ops::Range;

#[cfg(test)]
mod tests;

const PAGE: usize = 4096;
const ROW: usize = 72;
const BATCH: usize = 8192;
const SAMPLES: usize = BATCH / TILE;

// Short and repeated requests can spend more on page probes than
// they save. Keep the unhinted gather unless explicitly requested.
fn requested(value: Option<&std::ffi::OsStr>) -> bool {
    value == Some(std::ffi::OsStr::new("1"))
}

pub(super) fn enabled() -> bool {
    requested(std::env::var_os("PF_PLE_READAHEAD").as_deref())
}

fn cold(mut resident: impl FnMut(usize, usize) -> io::Result<bool>) -> io::Result<bool> {
    let mut missing = 0;
    for i in 0..SAMPLES {
        // One token per CPU tile. Each head contributes four samples.
        let token = i * TILE + (73 * i + 37) % TILE;
        let head = (5 * i + 3) % ple::N_HEADS;
        missing += usize::from(!resident(token, head)?);
    }
    Ok(missing >= 8)
}

fn hints(
    rows: impl Iterator<Item = u64>,
    table: Range<usize>,
    scratch: &mut [f32],
    mut send: impl FnMut(Range<usize>) -> io::Result<()>,
) -> io::Result<()> {
    let bad = io::ErrorKind::InvalidInput;
    // Page numbers below 2^24 are exact in the existing gather buffer.
    // Both gathers overwrite every value. Prompt tiles only reuse rows
    // already written within that tile.
    if table.end.div_ceil(PAGE) > 1 << 24 || table.len() != ROW * ngram::ROWS as usize {
        return Err(bad.into());
    }
    let mut used = 0;
    for row in rows {
        if row >= ngram::ROWS {
            return Err(bad.into());
        }
        let start = table.start + ROW * row as usize;
        for page in start / PAGE..=(start + ROW - 1) / PAGE {
            *scratch.get_mut(used).ok_or(bad)? = page as f32;
            used += 1;
        }
    }
    let pages = &mut scratch[..used];
    pages.sort_unstable_by(f32::total_cmp);
    let mut i = 0;
    while i < pages.len() {
        let start = pages[i] as usize;
        let mut end = start + 1;
        i += 1;
        while i < pages.len() && pages[i] as usize <= end {
            end = pages[i] as usize + 1;
            i += 1;
        }
        send(start * PAGE..(end * PAGE).min(table.end))?;
    }
    Ok(())
}

fn supported(t: ngram::Table) -> bool {
    !t.replacement
        && t.format == GgmlType::IQ4_NL
        && t.row_bytes == ROW as u64
        && t.bytes == ngram::ROWS * t.row_bytes
        && t.offset.checked_add(t.bytes) == Some(t.mapped_bytes)
}

fn mapping(w: &Weights) -> Option<&gguf::GgufFile> {
    let t = w.ngram;
    if !supported(t)
        || w.ple_table.t.shard != 1
        || w.ple_table.t.dims != [128, ngram::ROWS]
        || w.ple_table.row0 != 0
        || w.ple_table.rows != ngram::ROWS
    {
        return None;
    }
    let file = w.model.files.get(w.ple_table.t.shard)?;
    if file.tensors.len() != 1
        || file.tensors[0].name != ngram::NAME
        || file.mmap.len() as u64 != t.mapped_bytes
    {
        return None;
    }
    Some(file)
}

fn resident(file: &gguf::GgufFile, offset: usize, row: u64) -> io::Result<bool> {
    if row >= ngram::ROWS {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    file.page_resident((offset + row as usize * ROW) / PAGE * PAGE)
}

pub(super) fn advise(w: &Weights, ids: &[u32], pos: usize, dst: &mut [f32]) {
    if dst.len() != BATCH * ple::WIDTH || pos.checked_add(BATCH).is_none_or(|end| end > ids.len()) {
        return;
    }
    if !enabled() {
        return;
    }
    let Some(file) = mapping(w) else { return };
    let rows = |i| {
        let j: usize = pos + i;
        let prev = [
            j.checked_sub(1).map(|p| ids[p]),
            j.checked_sub(2).map(|p| ids[p]),
        ];
        ple::rows(&w.cfg, ids[j], prev)
    };
    let offset = w.ngram.offset as usize;
    let sample = cold(|i, head| resident(file, offset, rows(i)[head]));
    if let Ok(true) = sample {
        let _ = hints(
            (0..BATCH).flat_map(rows),
            offset..file.mmap.len(),
            dst,
            |range| file.will_need(range),
        );
    }
}

// A sparse prompt gather can leave the following draft rows cold. Probe
// one head per group of the first token. Even a single miss warrants
// queuing the other pages before the serial verification gather.
fn cold_window(mut hit: impl FnMut(usize) -> io::Result<bool>) -> io::Result<bool> {
    Ok(!hit(2)? || !hit(11)?)
}

// A few consecutive hits are common even in a sparsely populated table.
// Only back off while this generation has seen no misses. Each new
// generation starts fresh, including a cached continuation.
#[derive(Default)]
pub(super) struct Probe {
    hits: u8,
    skip: u8,
    sparse: bool,
}

impl Probe {
    pub(super) fn observe(&mut self, missing: impl FnOnce() -> bool) {
        if self.skip != 0 {
            self.skip -= 1;
        } else if missing() {
            self.sparse = true;
        } else if !self.sparse {
            self.hits = (self.hits + 1).min(4);
            if self.hits == 4 {
                self.skip = 31;
            }
        }
    }
}

pub(super) fn window(w: &Weights, history: &[u32], ids: &[u32], dst: &mut [f32]) -> bool {
    let Some((&token, rest)) = ids.split_first() else {
        return false;
    };
    let Some(file) = mapping(w) else { return false };
    let mut tail = history.iter().rev().copied();
    let mut prev = [tail.next(), tail.next()];
    let first = ple::rows(&w.cfg, token, prev);
    let offset = w.ngram.offset as usize;
    if let Ok(true) = cold_window(|head| resident(file, offset, first[head])) {
        prev = [Some(token), prev[0]];
        let rows = first.into_iter().chain(rest.iter().flat_map(|&id| {
            let heads = ple::rows(&w.cfg, id, prev);
            prev = [Some(id), prev[0]];
            heads
        }));
        let _ = hints(rows, offset..file.mmap.len(), dst, |range| {
            file.will_need(range)
        });
        return true;
    }
    false
}
