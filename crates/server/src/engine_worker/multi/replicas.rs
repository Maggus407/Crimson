//! At most one job per replica, with preference for an exact live prefix.
//! Control commands form a barrier. Each GPU remains on its original worker.
use super::*;
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;

pub(super) fn serve(
    rx: &Receiver<Command>,
    next: &mut Option<Command>,
    sessions: Vec<Session>,
    service: Service<'_>,
    mut load: f64,
) -> Result<(), Failure> {
    let count = sessions.len();
    std::thread::scope(|scope| {
        let (tx, done) = channel();
        let mut free: Vec<_> = sessions.into_iter().map(|g| (g, false)).collect();
        loop {
            while let Ok((group, reuse, result)) = done.try_recv() {
                result?;
                free.push((group, reuse));
            }
            if free.is_empty() {
                let (group, reuse, result) = done
                    .recv()
                    .map_err(|_| Failure::Internal("replica disappeared".into()))?;
                result?;
                free.push((group, reuse));
            }
            if next.is_none() {
                *next = if free.len() == count {
                    service.recv(rx)
                } else {
                    match rx.recv_timeout(Duration::from_millis(2)) {
                        Ok(c) => Some(c),
                        Err(RecvTimeoutError::Disconnected) => None,
                        Err(RecvTimeoutError::Timeout) => continue,
                    }
                };
            }
            if matches!(next, None | Some(Command::Unload { .. })) {
                while free.len() != count {
                    let (group, reuse, result) = done
                        .recv()
                        .map_err(|_| Failure::Internal("replica disappeared".into()))?;
                    result?;
                    free.push((group, reuse));
                }
                return Ok(());
            }
            let command = next.take().unwrap();
            let matched = free.iter().position(|(group, reuse)| {
                let Command::Gen(job) = &command else {
                    return false;
                };
                *reuse
                    && job.req.cache_prompt
                    && !job.req.match_prefill
                    && group.can_extend(&job.req.prompt)
            });
            let (mut group, mut reuse) = free.swap_remove(matched.unwrap_or(0));
            let finished = tx.clone();
            scope.spawn(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    service.execute(&mut group, command, &mut reuse, load)
                }))
                .unwrap_or_else(|_| Err(Failure::Internal("replica job panicked".into())));
                let _ = finished.send((group, reuse, result));
            });
            load = 0.;
        }
    })
}
