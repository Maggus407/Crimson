//! Little-endian CRMDK003. Authenticate every block independently of the size of the
//! Vulkan transfer. Validate the entire header before using model or device offsets.
use super::*;
use engine::decode::{DISK_BLOCK, DISK_POINTS};
use std::io::Read;

const MAGIC: &[u8; 8] = b"CRMDK003";
const MAX: usize = 1 << 20;
const FIXED: usize = 8 + 32 + 8 * 4 + 8;
const LIMIT: u64 = 24 << 30;

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Header {
    pub key: Key,
    pub digest: Key,
    pub bytes: u64,
    pub payload: u64,
    pub stored: Stored,
}

fn size(header: u64, payload: u64) -> Option<u64> {
    if payload == 0 || payload > LIMIT {
        return None;
    }
    header
        .checked_add(payload)?
        .checked_add(payload.div_ceil(DISK_BLOCK) * 32)
}

fn digest(fixed: &[u8], body: &[u8]) -> Key {
    Sha256::new()
        .chain_update(b"Crimson/header/v3")
        .chain_update(fixed)
        .chain_update(body)
        .finalize()
        .into()
}

pub(super) fn encode(key: Key, s: &Stored, payload: u64) -> Option<(Vec<u8>, Key, u64)> {
    if !s.valid() {
        return None;
    }
    let mut b = Vec::new();
    b.extend(MAGIC);
    b.extend(key);
    for v in [
        s.tokens.len(),
        s.np,
        s.points.len(),
        s.pins.len(),
        s.headers.len(),
        s.chunks.len(),
        usize::from(s.end_win) | (usize::from(s.end_new) << 1),
        DISK_BLOCK as usize,
    ] {
        b.extend((v as u32).to_le_bytes());
    }
    b.extend(payload.to_le_bytes());
    for id in s
        .points
        .iter()
        .chain(&s.pins)
        .chain(&s.headers)
        .chain(s.chunks.iter().flat_map(|(a, b)| [a, b]))
        .chain(&s.tokens)
    {
        b.extend(id.to_le_bytes());
    }
    let h = digest(&b[..FIXED], &b[FIXED..]);
    b.extend(h);
    let bytes = size(b.len() as u64, payload)?;
    Some((b, h, bytes))
}

fn invalid() -> io::Error {
    io::ErrorKind::InvalidData.into()
}

pub(super) fn read_head(f: &mut impl Read, bytes: u64, partial: bool) -> io::Result<Header> {
    let mut fixed = [0; FIXED];
    f.read_exact(&mut fixed)?;
    if &fixed[..8] != MAGIC {
        return Err(invalid());
    }
    let key = fixed[8..40].try_into().unwrap();
    let at = |i: usize| {
        let a = 40 + 4 * i;
        u32::from_le_bytes(fixed[a..a + 4].try_into().unwrap()) as usize
    };
    let (n, np, k, p, h, c, flags) = (at(0), at(1), at(2), at(3), at(4), at(5), at(6));
    let payload = u64::from_le_bytes(fixed[72..].try_into().unwrap());
    if !(8..=MAX).contains(&n)
        || !(1..=n).contains(&np)
        || !(1..=DISK_POINTS).contains(&k)
        || p > 2
        || h > n
        || c > n
        || flags > 3
        || at(7) as u64 != DISK_BLOCK
    {
        return Err(invalid());
    }
    let len = 4 * (n + k + p + h + 2 * c);
    let start = (FIXED + len + 32) as u64;
    let expected = size(start, payload).ok_or_else(invalid)?;
    if bytes < start || bytes > expected || (!partial && bytes != expected) {
        return Err(invalid());
    }
    let mut body = vec![0; len];
    f.read_exact(&mut body)?;
    let mut hash = [0; 32];
    f.read_exact(&mut hash)?;
    if hash != digest(&fixed, &body) {
        return Err(invalid());
    }
    let mut ids = body
        .chunks_exact(4)
        .map(|p| u32::from_le_bytes(p.try_into().unwrap()));
    let points = ids.by_ref().take(k).collect();
    let pins = ids.by_ref().take(p).collect();
    let headers = ids.by_ref().take(h).collect();
    let chunks = (0..c)
        .map(|_| (ids.next().unwrap(), ids.next().unwrap()))
        .collect();
    let stored = Stored {
        tokens: ids.collect(),
        np,
        points,
        pins,
        headers,
        chunks,
        end_win: flags & 1 != 0,
        end_new: flags & 2 != 0,
    };
    if !stored.valid() {
        return Err(invalid());
    }
    Ok(Header {
        key,
        digest: hash,
        bytes,
        payload,
        stored,
    })
}

fn checksum(header: &Key, index: u64, bytes: &[u8]) -> Key {
    Sha256::new()
        .chain_update(b"Crimson/payload/v3")
        .chain_update(header)
        .chain_update(index.to_le_bytes())
        .chain_update((bytes.len() as u64).to_le_bytes())
        .chain_update(bytes)
        .finalize()
        .into()
}

pub(super) struct Blocks {
    hash: Key,
    left: u64,
    pub io_s: f64,
    pub hash_s: f64,
    pub bytes: u64,
    failed: bool,
}

impl Blocks {
    pub fn new(hash: Key, payload: u64) -> Self {
        Self {
            hash,
            left: payload,
            io_s: 0.,
            hash_s: 0.,
            bytes: 0,
            failed: false,
        }
    }
    fn check(&mut self, bytes: &[u8]) -> Key {
        let t = Instant::now();
        let h = checksum(&self.hash, self.bytes / DISK_BLOCK, bytes);
        self.hash_s += t.elapsed().as_secs_f64();
        h
    }
    fn valid(&mut self, n: usize) -> bool {
        let n = n as u64;
        self.failed |= n == 0 || n > self.left || (n != self.left && !n.is_multiple_of(DISK_BLOCK));
        !self.failed
    }
    pub fn put(&mut self, f: &mut impl Write, src: &[u8]) -> bool {
        if !self.valid(src.len()) {
            return false;
        }
        for b in src.chunks(DISK_BLOCK as usize) {
            let h = self.check(b);
            let t = Instant::now();
            let ok = f.write_all(b).and_then(|_| f.write_all(&h)).is_ok();
            self.io_s += t.elapsed().as_secs_f64();
            if !ok {
                self.failed = true;
                return false;
            }
            self.left -= b.len() as u64;
            self.bytes += b.len() as u64;
        }
        true
    }
    pub fn get(&mut self, f: &mut impl Read, dst: &mut [u8]) -> bool {
        if !self.valid(dst.len()) {
            return false;
        }
        for b in dst.chunks_mut(DISK_BLOCK as usize) {
            let mut h = [0; 32];
            let t = Instant::now();
            let ok = f.read_exact(b).and_then(|_| f.read_exact(&mut h)).is_ok();
            self.io_s += t.elapsed().as_secs_f64();
            if !ok || h != self.check(b) {
                self.failed = true;
                return false;
            }
            self.left -= b.len() as u64;
            self.bytes += b.len() as u64;
        }
        if self.left == 0 && !matches!(f.read(&mut [0]), Ok(0)) {
            self.failed = true;
            return false;
        }
        true
    }
    pub fn complete(&self) -> bool {
        self.left == 0 && !self.failed
    }
}
