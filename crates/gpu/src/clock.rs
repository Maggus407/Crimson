#[cfg(doc)]
use super::Gpu;
/// Host-side time of every [`Gpu::run`] (and so of [`Gpu::once`]) since the device was opened
/// (TODO B4). Cumulative: callers take the difference of two readings.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct HostClock {
    /// Submissions.
    pub runs: u64,
    /// Fence creation, `vkQueueSubmit` and fence destruction.
    pub submit_s: f64,
    /// Spinning on the fence: the GPU's execution as the host sees it, plus the wake-up.
    pub wait_s: f64,
    /// Reading the timestamps back after a timed or spanned run (profiling only).
    pub stamps_s: f64,
}

impl std::ops::Sub for HostClock {
    type Output = HostClock;
    fn sub(self, o: HostClock) -> HostClock {
        HostClock {
            runs: self.runs - o.runs,
            submit_s: self.submit_s - o.submit_s,
            wait_s: self.wait_s - o.wait_s,
            stamps_s: self.stamps_s - o.stamps_s,
        }
    }
}

impl std::ops::AddAssign for HostClock {
    fn add_assign(&mut self, o: HostClock) {
        self.runs += o.runs;
        self.submit_s += o.submit_s;
        self.wait_s += o.wait_s;
        self.stamps_s += o.stamps_s;
    }
}
