//! A rank has at most one outstanding command. Retire from the last rank
//! backwards so the next receiver is always free. No unbounded mailboxes.
use super::*;

impl Session {
    fn width(&self) -> usize {
        if self.local { 1 } else { self.ranks.len() }
    }

    fn start_packet(&mut self, ids: &[u32], at: usize, n: usize, decode: bool) -> Check<Packet> {
        let mut pkt = packet(self.epoch, ids, at, n, decode);
        if self.width() > 1 {
            pkt.data = self.pool.pop().ok_or("packet not retired")?;
            pkt.data.clear();
        }
        Ok(pkt)
    }

    fn receive(&mut self, i: usize, key: Key) -> Check<(Packet, Option<u32>)> {
        let (pkt, id) = done(&self.ranks[i], i, key, &mut self.trace)?;
        if self.width() > 1 && Some(pkt.data.len()) != self.schedule.packet_bytes(key.n as usize) {
            return Err("wrong activation extent".into());
        }
        if id.is_some() != (key.decode && i + 1 == self.width())
            || id.is_some_and(|x| x >= self.schedule.vocabulary)
        {
            return Err("unexpected sampler output".into());
        }
        Ok((pkt, id))
    }

    pub(super) fn prefill(
        &mut self,
        ids: &[u32],
        pipeline: bool,
        cancel: &impl Fn() -> bool,
    ) -> Check<bool> {
        let mut cursor = self.prefix.len();
        let end = ids.len() - 1;
        if cursor == end {
            return Ok(true);
        }
        let width = self.width();
        let mut flight = vec![None; width];
        let mut stopped = false;
        loop {
            if !stopped && cursor < end && (pipeline || flight.iter().all(Option::is_none)) {
                stopped = cancel();
                if !stopped {
                    let n = (end - cursor).min(self.schedule.chunk);
                    let pkt = self.start_packet(ids, cursor, n, false)?;
                    flight[0] = Some(pkt.key);
                    self.ranks[0].send(Command::Run(pkt))?;
                    cursor += n;
                }
            }
            for i in (0..width).rev() {
                let Some(key) = flight[i].take() else {
                    continue;
                };
                let (pkt, _) = self.receive(i, key)?;
                if i + 1 < width && !stopped {
                    stopped = cancel();
                    if !stopped {
                        flight[i + 1] = Some(key);
                        self.ranks[i + 1].send(Command::Run(pkt))?;
                        continue;
                    }
                }
                if width > 1 {
                    self.pool.push(pkt.data);
                }
                if !stopped {
                    let at = key.pos as usize;
                    if at != self.prefix.len() {
                        return Err("out of order prefix".into());
                    }
                    self.prefix.extend_from_slice(&ids[at..at + key.n as usize]);
                }
            }
            if (stopped || cursor == end) && flight.iter().all(Option::is_none) {
                return Ok(!stopped);
            }
        }
    }

    pub(super) fn decode_one(
        &mut self,
        ids: &[u32],
        params: SampleParams,
        cancel: &impl Fn() -> bool,
    ) -> Check<Option<u32>> {
        let width = self.width();
        let mut pkt = self.start_packet(ids, ids.len() - 1, 1, true)?;
        pkt.sampler = Some(Box::new(crate::spec::with_hist(
            params,
            params.rnd,
            ids,
            &[],
        )));
        let key = pkt.key;
        let mut id = None;
        for i in 0..width {
            if cancel() {
                id = None;
                break;
            }
            self.ranks[i].send(Command::Run(pkt))?;
            (pkt, id) = self.receive(i, key)?;
        }
        if width > 1 {
            self.pool.push(pkt.data);
        }
        Ok(if id.is_some() && cancel() { None } else { id })
    }
}
