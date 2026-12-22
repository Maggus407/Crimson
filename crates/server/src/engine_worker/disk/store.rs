//! Quota is shared by all authenticated v3 profiles. Only successful reads advance LRU.
use super::*;
use directory::{Directory, Id};
use format::{Blocks, Header};
use std::time::Duration;

#[derive(Clone)]
struct Entry {
    name: String,
    id: Id,
    key: Key,
    bytes: u64,
    used: SystemTime,
}

pub(super) fn filename(hash: Key, kind: &str) -> String {
    use std::fmt::Write;
    let mut name = String::from("crimson-");
    for b in hash {
        write!(name, "{b:02x}").unwrap();
    }
    format!("{name}.{kind}")
}

pub(super) struct Candidate {
    pub file: File,
    pub head: Header,
    pub point: u32,
    pub blocks: Blocks,
    entry: Entry,
}

#[derive(Default)]
pub(super) struct Index {
    entries: Vec<Entry>,
    clock: u64,
    pub rates: Rates,
    pub incompatible: bool,
    pub invalid: bool,
}

#[derive(Default)]
pub(super) struct Rates {
    read: (u32, f64),
    prefill: (u32, f64),
}

impl Rates {
    fn observe(avg: &mut (u32, f64), value: f64, baseline: f64) {
        if value.is_finite() && value > 0. {
            let v = value.clamp(baseline / 4., baseline * 4.);
            avg.1 = if avg.0 == 0 { v } else { 0.8 * avg.1 + 0.2 * v };
            avg.0 = avg.0.saturating_add(1);
        }
    }
    pub fn record(&mut self, bytes: u64, seconds: f64, tokens: usize, prefill: f64) {
        if bytes > 0 {
            Self::observe(&mut self.read, bytes as f64 / seconds, BYTES_PER_S);
        }
        if tokens >= 1024 {
            Self::observe(&mut self.prefill, tokens as f64 / prefill, TOKENS_PER_S);
        }
    }
    fn saving(&self, gain: usize, bytes: u64) -> f64 {
        let rate = |r: (u32, f64), base| if r.0 >= 3 { r.1 } else { base };
        gain as f64 / rate(self.prefill, TOKENS_PER_S)
            - 1.5 * bytes as f64 / rate(self.read, BYTES_PER_S)
    }
}

fn open(dir: &Directory, name: &str) -> io::Result<(File, Header, Entry)> {
    let mut file = dir.read(name)?;
    let id = directory::identity(&file)?;
    let meta = file.metadata()?;
    let partial = name.ends_with(".part");
    let head = format::read_head(&mut file, meta.len(), partial)?;
    if filename(head.digest, if partial { "part" } else { "conv" }) != name {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let entry = Entry {
        name: name.into(),
        id,
        key: head.key,
        bytes: meta.len(),
        used: meta.modified()?,
    };
    Ok((file, head, entry))
}

impl Index {
    pub fn scan(dir: &Directory, max: u64, key: Key) -> io::Result<Self> {
        let mut index = Index::default();
        for name in dir.names()? {
            let entry = match open(dir, &name) {
                Ok((_, _, e)) => e,
                Err(_) => {
                    index.invalid = true;
                    continue;
                }
            };
            if name.ends_with(".part") {
                if dir.remove(&name, entry.id).is_ok() {
                    continue;
                }
                eprintln!("engine: disk cache: failed to remove interrupted write");
            }
            index.incompatible |= entry.key != key;
            let tick = entry
                .used
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis();
            index.clock = index.clock.max(u64::try_from(tick).unwrap_or(u64::MAX));
            index.entries.push(entry);
        }
        index.prune(dir, max);
        Ok(index)
    }
    pub fn reserve_times(&mut self, n: usize) -> io::Result<SystemTime> {
        let now = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        self.clock = self
            .clock
            .max(now as u64)
            .checked_add(n as u64)
            .ok_or(io::ErrorKind::InvalidData)?;
        SystemTime::UNIX_EPOCH
            .checked_add(Duration::from_millis(self.clock))
            .ok_or_else(|| io::ErrorKind::InvalidData.into())
    }
    fn prune(&mut self, dir: &Directory, max: u64) {
        self.entries
            .sort_by(|a, b| (&a.used, &a.name).cmp(&(&b.used, &b.name)));
        let mut total = self
            .entries
            .iter()
            .map(|e| u128::from(e.bytes))
            .sum::<u128>();
        self.entries.retain(|e| {
            if total <= u128::from(max) {
                return true;
            }
            if dir.remove(&e.name, e.id).is_err() {
                eprintln!("engine: disk cache: quota deletion failed, keeping charge");
                return true;
            }
            total -= u128::from(e.bytes);
            false
        });
    }

    /// Keep a predecessor until the replacement has been flushed and published.
    /// Recency belongs to the turn, never to its position in the write loop.
    #[allow(clippy::too_many_arguments)]
    pub fn save<E>(
        &mut self,
        dir: &Directory,
        max: u64,
        key: Key,
        s: &Stored,
        payload: u64,
        used: SystemTime,
        export: impl FnOnce(&mut dyn FnMut(&[u8]) -> bool) -> Result<bool, E>,
    ) -> Result<Save, E> {
        let Some((head, hash, bytes)) = format::encode(key, s, payload) else {
            return Ok(Save::skip("invalid"));
        };
        let name = filename(hash, "conv");
        if let Some(e) = self.entries.iter_mut().find(|e| e.name == name) {
            if touch(dir, e, used).is_err() {
                return Ok(Save::skip("changed"));
            }
            return Ok(Save::skip("duplicate"));
        }
        let remaining = self
            .entries
            .iter()
            .filter(|e| e.used >= used)
            .fold(max, |r, e| r.saturating_sub(e.bytes));
        if bytes > remaining {
            return Ok(Save::skip("quota"));
        }
        let mut tmp = match dir.create(&filename(hash, "part"), bytes) {
            Ok(v) => v,
            Err(_) => return Ok(Save::skip("create")),
        };
        if tmp.file.write_all(&head).is_err() {
            return Ok(Save::skip("header_write"));
        }
        let mut blocks = Blocks::new(hash, payload);
        let mut attempted = false;
        if !export(&mut |b| {
            attempted = true;
            blocks.put(&mut tmp.file, b)
        })? || !blocks.complete()
        {
            return Ok(Save::skip(if attempted {
                "short_write"
            } else {
                "save_skipped_budget"
            }));
        }
        let t = Instant::now();
        let Ok(id) = tmp.publish(&name, bytes, used) else {
            return Ok(Save::skip("publish"));
        };
        blocks.io_s += t.elapsed().as_secs_f64();
        self.entries.push(Entry {
            name,
            id,
            bytes,
            key,
            used,
        });
        self.prune(dir, max);
        Ok(Save {
            reason: "saved",
            bytes,
            transferred: blocks.bytes,
            io_s: blocks.io_s,
            hash_s: blocks.hash_s,
        })
    }

    /// Evaluate *all* compatible candidates, including cheaper short histories.
    /// A positive estimate is a hint. Reopen and validate the winner before parking.
    pub fn best(
        &mut self,
        dir: &Directory,
        key: Key,
        ident: &[u32],
        have: usize,
        layout: impl Fn(u32, usize) -> Option<u64>,
    ) -> Option<Candidate> {
        let mut best: Option<(f64, Candidate)> = None;
        for e in &self.entries {
            if e.key != key || !e.name.ends_with(".conv") {
                continue;
            }
            let Ok((file, head, entry)) = open(dir, &e.name) else {
                self.invalid = true;
                continue;
            };
            let s = &head.stored;
            if e.id != entry.id
                || head.key != key
                || layout(s.tokens.len() as u32, s.points.len()) != Some(head.payload)
            {
                self.invalid = true;
                continue;
            }
            let point = s.reach(ident);
            let gain = point.saturating_sub(have);
            let saving = self.rates.saving(gain, e.bytes);
            if gain < 1024
                || saving <= 0.
                || best.as_ref().is_some_and(|(score, _)| *score > saving)
            {
                continue;
            }
            let blocks = Blocks::new(head.digest, head.payload);
            best = Some((
                saving,
                Candidate {
                    file,
                    head,
                    point: point as u32,
                    blocks,
                    entry: e.clone(),
                },
            ));
        }
        best.map(|p| p.1)
    }
    pub fn finish(&mut self, dir: &Directory, c: &Candidate, ok: bool) {
        if ok {
            if let Ok(used) = self.reserve_times(1)
                && let Some(e) = self.entries.iter_mut().find(|e| e.id == c.entry.id)
                && touch(dir, e, used).is_err()
            {
                eprintln!("engine: disk cache: touch failed");
            }
        } else {
            self.invalid = true;
            if dir.remove(&c.entry.name, c.entry.id).is_ok() {
                self.entries.retain(|e| e.id != c.entry.id);
            }
        }
    }
}

fn touch(dir: &Directory, e: &mut Entry, used: SystemTime) -> io::Result<()> {
    let f = dir.read(&e.name)?;
    if directory::identity(&f)? != e.id {
        return Err(io::ErrorKind::InvalidData.into());
    }
    e.used = e.used.max(used);
    f.set_modified(e.used)
}
