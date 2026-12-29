//! Exercise synchronous command reuse across nested calls, completed replays,
//! and destruction of previously referenced buffers. Run both with the default
//! and with CRIMSON_RECORD_POOL=once. No weights or external services required.
use gpu::{Gpu, Heap};

#[test]
#[ignore = "requires local XTX"]
fn command_reuse_resets_buffer_references() {
    let g = Gpu::new().unwrap();
    let dst = g.buffer(Heap::Device, 1024).unwrap();
    let mut replay = g.record(false).unwrap();
    replay.fill(&dst, 0, dst.size, 0xeeeeeeee);
    replay.barrier();
    let replay = replay.finish().unwrap();
    let mut data = [0; 1024];
    for i in 1..=16 {
        let src = g.buffer(Heap::Device, 1024).unwrap();
        g.run(&replay).unwrap();
        g.once(|outer| {
            g.once(|inner| {
                inner.fill(&src, 0, src.size, i);
                inner.barrier();
            })
            .unwrap();
            outer.copy(&src, 0, &dst, 128, 512);
            outer.barrier();
        })
        .unwrap();
        g.free(src);
        g.download(&dst, 0, &mut data).unwrap();
        for (j, word) in data.chunks_exact(4).enumerate() {
            let expected = if (32..160).contains(&j) {
                i
            } else {
                0xeeeeeeee
            };
            assert_eq!(u32::from_le_bytes(word.try_into().unwrap()), expected);
        }
    }
    drop(replay);
    g.free(dst);
    for heap in [Heap::Device, Heap::Bar, Heap::Host] {
        assert_eq!(g.held(heap).buffers, 0);
    }
}
