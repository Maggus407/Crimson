//! Synchronous host-staged link diagnostic. No GPU pointer leaves its device.
//! Measures two one-off submissions and the same two host copies as Stage.
use super::*;

pub struct Window {
    pub source: usize,
    pub bytes: usize,
    pub copies: usize,
    pub elapsed: Duration,
    pub wait_s: f64,
}

const MIB: usize = 1 << 20;
const MAX: usize = 128 * MIB;
const PAD: usize = 64;
const TOTAL: u64 = (MAX + 2 * PAD) as u64;

struct End<'a> {
    gpu: &'a Gpu,
    buf: Buffer,
    stage: Stage,
}
fn endpoint<'g>(gpu: &'g Gpu) -> Result<Pending<End<'g>, impl FnOnce(End<'g>)>> {
    gpu.check_budget(Heap::Device, TOTAL, 4096 << 20)?;
    gpu.check_budget(Heap::Host, 2 * TOTAL, HOST_KEEP)?;
    let dev = crate::pending::buffer(gpu, Heap::Device, TOTAL)?;
    let host = gpu.buffer(Heap::Host, TOTAL)?;
    Ok(Pending::new(
        End {
            gpu,
            buf: dev.commit(),
            stage: Stage {
                start: 0,
                end: 0,
                active: true,
                host,
            },
        },
        |end| {
            gpu.free(end.stage.host);
            gpu.free(end.buf);
        },
    ))
}
impl End<'_> {
    fn download(&mut self, offset: u64, wire: &mut [u8]) -> Result<()> {
        self.gpu.once(|r| {
            r.barrier();
            r.copy(&self.buf, offset, &self.stage.host, 0, wire.len() as u64);
            r.barrier_host();
        })?;
        self.stage.exchange(wire, super::Direction::Send);
        Ok(())
    }
    fn upload(&mut self, wire: &mut [u8]) -> Result<()> {
        self.stage.exchange(wire, super::Direction::Receive);
        self.gpu.once(|r| {
            r.barrier();
            r.copy(
                &self.stage.host,
                0,
                &self.buf,
                PAD as u64,
                wire.len() as u64,
            );
            r.barrier();
        })
    }
}
fn direction(
    source: usize,
    src: &mut End<'_>,
    dst: &mut End<'_>,
    report: &mut impl FnMut(Window),
) -> Result<()> {
    let mut wire = vec![0u8; MAX];
    let mut check = vec![0u8; TOTAL as usize];
    let mut expected = vec![0u8; MAX];
    for (i, b) in expected.iter_mut().enumerate() {
        *b = (i.wrapping_mul(31) ^ (i >> 7) ^ (i >> 19) ^ (source * 97)) as u8;
    }
    src.upload(&mut expected)?;
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(1) {
        src.download(PAD as u64, &mut wire[..MIB])?;
        dst.upload(&mut wire[..MIB])?;
    }
    for n in [
        4,
        63,
        64,
        1024,
        8192,
        32768,
        ROW_BYTES,
        256 * 1024,
        MIB,
        4 * MIB,
        8 * MIB,
        16 * MIB,
        32 * MIB,
        1024 * ROW_BYTES,
        64 * MIB,
        2048 * ROW_BYTES,
        MAX,
    ] {
        let copies = if n < MIB { 32 } else { 1 };
        let packet = &mut wire[..n];
        for _ in 0..7 {
            dst.gpu.once(|r| {
                r.fill(
                    &dst.buf,
                    0,
                    (n + 2 * PAD).next_multiple_of(4) as u64,
                    0xa5a5a5a5,
                )
            })?;
            let a = src.gpu.clock();
            let b = dst.gpu.clock();
            let t = Instant::now();
            for _ in 0..copies {
                src.download(PAD as u64, packet)?;
                dst.upload(packet)?;
            }
            let elapsed = t.elapsed();
            let wait_s = (src.gpu.clock() - a).wait_s + (dst.gpu.clock() - b).wait_s;
            dst.download(0, &mut check[..n + 2 * PAD])?;
            if check[PAD..PAD + n] != expected[..n]
                || !check[..PAD]
                    .iter()
                    .chain(&check[PAD + n..2 * PAD + n])
                    .all(|&b| b == 0xa5)
            {
                return Err(gpu::Error::Missing(format!(
                    "payload or guard corruption, source {source}, {n} bytes"
                )));
            }
            report(Window {
                source,
                bytes: n,
                copies,
                elapsed,
                wait_s,
            });
        }
    }
    Ok(())
}
/// One direction at a time. Both guard regions checked outside each window.
pub fn measure(devices: [[u8; 16]; 2], mut report: impl FnMut(Window)) -> Result<()> {
    if devices[0] == devices[1] || devices.contains(&[0; 16]) {
        return Err(gpu::Error::Missing("need two distinct UUIDs".into()));
    }
    if gpu::placement_ram().unwrap_or(0) < HOST_KEEP + 6 * TOTAL {
        return Err(gpu::Error::Missing("insufficient shared RAM".into()));
    }
    let a = Gpu::open_uuid(devices[0])?;
    let b = Gpu::open_uuid(devices[1])?;
    let mut first = endpoint(&a)?;
    let mut second = endpoint(&b)?;
    direction(0, &mut first, &mut second, &mut report)?;
    direction(1, &mut second, &mut first, &mut report)
}
