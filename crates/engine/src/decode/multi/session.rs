//! Independent queues, bounded to one in-flight packet per rank.
//! An error poisons the session. Dropping it drains owned GPU work.
use super::*;
use std::sync::Arc;

#[derive(Debug)]
pub struct Trace {
    pub epoch: u64,
    pub rank: usize,
    pub pos: u32,
    pub n: u32,
    pub decode: bool,
    pub begin: u64,
    pub submit: u64,
    pub fence: u64,
    pub end: u64,
    pub hash: Option<u64>,
    pub bytes: usize,
}

pub struct Session {
    ranks: Vec<Rank>,
    ctx: u32,
    epoch: u64,
    prefix: Vec<u32>,
    saved: Option<Vec<u32>>,
    poisoned: bool,
    trace: Vec<Trace>,
    // Each credit follows its packet through all stages until retirement.
    pool: Vec<Vec<u8>>,
    schedule: Schedule,
    local: bool,
    moved: (usize, Duration),
}

fn done(
    rank: &Rank,
    index: usize,
    key: Key,
    trace: &mut Vec<Trace>,
) -> Check<(Packet, Option<u32>)> {
    match rank.recv()? {
        Reply::Complete(job, t, id)
            if job.key == key
                && t.rank == index
                && t.epoch == key.epoch
                && t.pos == key.pos
                && t.n == key.n
                && t.decode == key.decode =>
        {
            trace.push(t);
            Ok((job, id))
        }
        _ => Err("wrong completion".into()),
    }
}
fn packet(epoch: u64, ids: &[u32], at: usize, n: usize, decode: bool) -> Packet {
    Packet {
        key: Key {
            epoch,
            pos: at as u32,
            n: n as u32,
            decode,
        },
        ids: ids[at..at + n].to_vec(),
        prev: [
            at.checked_sub(1).map(|p| ids[p]),
            at.checked_sub(2).map(|p| ids[p]),
        ],
        data: Vec::new(),
        sampler: None,
    }
}
// The PLE table is mapped by a single Arc<Weights> shared across the
// group (including replicas). Worker-local buffers remain additive.
#[derive(Default)]
struct Ram {
    private: u64,
    shared: u64,
    free: Option<u64>,
}

impl Ram {
    fn include(&mut self, private: u64, shared: u64, free: u64) -> Check<()> {
        let private = self.private.checked_add(private).ok_or("RAM overflow")?;
        let shared = self.shared.max(shared);
        let limit = self.free.map_or(free, |a| a.min(free));
        let total = private.checked_add(shared).ok_or("RAM overflow")?;
        if total > limit {
            return Err(format!("shared RAM need {total}, free {limit}"));
        }
        *self = Self {
            private,
            shared,
            free: Some(limit),
        };
        Ok(())
    }
}

struct Prepared {
    ranks: Vec<Rank>,
    schedule: Schedule,
    ram: Ram,
}
mod pipeline;
mod replicas;
impl Session {
    /// Validate all devices and print their budgets without uploading.
    pub fn probe(plan: Plan) -> Check<()> {
        let w = Arc::new(model::Weights::open(&plan.model).map_err(|e| e.to_string())?);
        Self::probe_with(plan, w)
    }
    pub fn probe_with(plan: Plan, w: Arc<model::Weights>) -> Check<()> {
        Self::admit(&plan, w).map(drop)
    }
    fn admit(plan: &Plan, w: Arc<model::Weights>) -> Check<Prepared> {
        let schedule = plan.check()?;
        qwen::validate(&w)?;
        let clock = Instant::now();
        let mut ranks = Vec::new();
        let mut ram = Ram::default();
        for (i, part) in schedule.ranks.iter().enumerate() {
            let rank = worker::spawn(plan.clone(), w.clone(), i, part.clone(), clock)?;
            let Reply::Price(private, shared, avail) = rank.recv()? else {
                return Err("missing admission".into());
            };
            ram.include(private, shared, avail)?;
            ranks.push(rank);
        }
        Ok(Prepared {
            ranks,
            schedule,
            ram,
        })
    }
    pub fn open(plan: Plan) -> Check<Self> {
        let w = Arc::new(model::Weights::open(&plan.model).map_err(|e| e.to_string())?);
        Self::open_with(plan, w)
    }
    /// Reuse the same, already verified model mappings as the tokenizer.
    pub fn open_with(plan: Plan, w: Arc<model::Weights>) -> Check<Self> {
        let prepared = Self::admit(&plan, w)?;
        Self::load(plan, prepared)
    }
    fn load(plan: Plan, prepared: Prepared) -> Check<Self> {
        let Prepared {
            ranks, schedule, ..
        } = prepared;
        for rank in &ranks {
            rank.send(Command::Load)?;
            if !matches!(rank.recv()?, Reply::Ready) {
                return Err("load failure".into());
            }
        }
        Ok(Self {
            ranks,
            ctx: plan.ctx,
            epoch: 0,
            prefix: Vec::new(),
            saved: None,
            poisoned: false,
            trace: vec![],
            schedule,
            local: false,
            moved: Default::default(),
            pool: if plan.devices.len() > 1 {
                vec![vec![]; plan.devices.len()]
            } else {
                vec![]
            },
        })
    }
    pub fn trace(&self) -> &[Trace] {
        &self.trace
    }
    /// State bytes and wall time of the last advance, including both copies.
    pub fn transferred(&self) -> (usize, Duration) {
        self.moved
    }
    fn reunite(&mut self, n: u32, cancel: &impl Fn() -> bool) -> Check<bool> {
        let t = Instant::now();
        let mut size = 0usize;
        // Transfer one span at a time so only one extra state buffer is live.
        let sources = if n == 0 { 0..1 } else { 1..self.ranks.len() };
        for source in sources {
            if cancel() {
                return Ok(false);
            }
            let bytes = if n == 0 {
                Vec::new()
            } else {
                self.ranks[source].send(Command::Export(self.epoch, n))?;
                match self.ranks[source].recv()? {
                    Reply::State(g, len, data) if g == self.epoch && len == n => data,
                    _ => return Err("stale handoff".into()),
                }
            };
            size = size
                .checked_add(bytes.len())
                .ok_or("state extent overflow")?;
            self.ranks[0].send(Command::Import(self.epoch, n, source, bytes))?;
            if !matches!(self.ranks[0].recv()?, Reply::Ready) {
                return Err("handoff rejected".into());
            }
        }
        self.local = true;
        self.moved = (size, t.elapsed());
        Ok(true)
    }
    pub fn committed(&self) -> usize {
        self.prefix.len()
    }

    /// Save a single drained prefix on this exact set of workers. Only after
    /// all local copies complete may another request overwrite the live KV.
    pub fn park(&mut self) -> Check<()> {
        if self.schedule.migrate || self.poisoned || self.prefix.is_empty() || self.saved.is_some()
        {
            return Err("no live prefix or parking slot unavailable".into());
        }
        self.poisoned = true;
        for r in &self.ranks {
            r.send(Command::Park(self.epoch, self.prefix.len() as u32))?;
        }
        self.ready()?;
        self.saved = Some(std::mem::take(&mut self.prefix));
        self.poisoned = false;
        Ok(())
    }

    /// Replace the live conversation with the parked prefix. A partial
    /// restore poisons this session. No worker-local state is exported.
    pub fn resume(&mut self) -> Check<()> {
        if self.poisoned {
            return Err("discard failed session".into());
        }
        let saved = self.saved.take().ok_or("no parked prefix")?;
        self.poisoned = true;
        self.epoch = self.epoch.checked_add(1).ok_or("epoch overflow")?;
        for r in &self.ranks {
            r.send(Command::Resume(self.epoch, saved.len() as u32))?;
        }
        self.ready()?;
        self.prefix = saved;
        self.poisoned = false;
        Ok(())
    }

    fn ready(&self) -> Check<()> {
        for rank in &self.ranks {
            if !matches!(rank.recv()?, Reply::Ready) {
                return Err("incomplete transition".into());
            }
        }
        Ok(())
    }

    /// `ids` includes the token to decode. A warm turn must extend the
    /// exact committed prefix on this live group. Returns the sampled ID.
    pub fn advance(
        &mut self,
        ids: &[u32],
        warm: bool,
        pipeline: bool,
        cancel: impl Fn() -> bool,
    ) -> Check<u32> {
        self.sample(ids, warm, pipeline, SampleParams::greedy(), cancel)
    }

    /// The caller may reuse only a complete committed prefix with room for
    /// the row padding of the final prefill chunk.
    pub fn can_extend(&self, ids: &[u32]) -> bool {
        let n = self.prefix.len();
        !self.poisoned
            && n != 0
            && ids.len() > n
            && ids.starts_with(&self.prefix)
            && self.schedule.fits(n, ids.len(), self.ctx as usize)
    }

    /// All devices share one logical draw. Only the rank with the LM
    /// head reads the sampling parameters or writes the next token.
    pub fn sample(
        &mut self,
        ids: &[u32],
        warm: bool,
        pipeline: bool,
        params: SampleParams,
        cancel: impl Fn() -> bool,
    ) -> Check<u32> {
        if self.poisoned {
            return Err("discard failed session".into());
        }
        if params.n_hist as usize > crate::sample::MAX_HIST {
            return Err("invalid sampler history".into());
        }
        if ids.is_empty()
            || ids.len() > self.ctx as usize
            || ids.iter().any(|&v| v >= self.schedule.vocabulary)
        {
            return Err("invalid prompt".into());
        }
        if warm
            && (self.prefix.is_empty()
                || !ids.starts_with(&self.prefix)
                || ids.len() <= self.prefix.len())
        {
            return Err("warm prefix mismatch".into());
        }
        let base = if warm { self.prefix.len() } else { 0 };
        if !self.schedule.fits(base, ids.len(), self.ctx as usize) {
            return Err("padded chunk would exceed context".into());
        }
        self.poisoned = true;
        self.trace.clear();
        self.moved = Default::default();
        if !warm {
            self.epoch = self.epoch.checked_add(1).ok_or("epoch overflow")?;
            for rank in &self.ranks {
                rank.send(Command::Reset(self.epoch))?;
            }
            self.ready()?;
            self.prefix.clear();
        }
        if !warm {
            self.local = false;
            if self.schedule.migrate
                && !self.schedule.split_prompt(ids.len())
                && !self.reunite(0, &cancel)?
            {
                return self.abort();
            }
        }
        if !self.prefill(ids, pipeline, &cancel)? {
            return self.abort();
        }
        if self.schedule.migrate && !self.local && !self.reunite((ids.len() - 1) as u32, &cancel)? {
            return self.abort();
        }
        let Some(id) = self.decode_one(ids, params, &cancel)? else {
            return self.abort();
        };
        self.prefix.push(ids[ids.len() - 1]);
        self.poisoned = false;
        Ok(id)
    }

    fn abort(&mut self) -> Check<u32> {
        // All issued commands have drained, including partial migrations.
        self.prefix.clear();
        self.epoch = self.epoch.checked_add(1).ok_or("epoch overflow")?;
        for rank in &self.ranks {
            rank.send(Command::Reset(self.epoch))?;
        }
        self.ready()?;
        self.poisoned = false;
        Err("cancelled".into())
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod simulation;
