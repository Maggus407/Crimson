//! Optional Linux page-cache hints for immutable mappings.
use super::GgufFile;
use std::io;
use std::ops::Range;

impl GgufFile {
    /// A snapshot for choosing read-ahead only. Even a resident page must
    /// be read normally because the kernel can evict it at any moment.
    pub fn page_resident(&self, offset: usize) -> io::Result<bool> {
        resident(&self.mmap, offset)
    }

    /// Ask for bytes in this mapping without waiting for them or pinning them.
    pub fn will_need(&self, bytes: Range<usize>) -> io::Result<()> {
        if bytes.is_empty() || bytes.end > self.mmap.len() {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        self.mmap
            .advise_range(memmap2::Advice::WillNeed, bytes.start, bytes.len())
    }
}

fn resident(map: &[u8], offset: usize) -> io::Result<bool> {
    let first = map.get(offset).ok_or(io::ErrorKind::InvalidInput)?;
    let address = std::ptr::from_ref(first);
    // SAFETY: sysconf takes no pointers. This path uses 4 KiB file pages.
    if unsafe { libc::sysconf(libc::_SC_PAGESIZE) } != 4096 {
        return Err(io::ErrorKind::Unsupported.into());
    }
    if !address.addr().is_multiple_of(4096) {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let mut bit = 0;
    // SAFETY: the aligned address points into a live slice. mincore only
    // queries the mapping. Its one-byte range needs one byte of output.
    if unsafe { libc::mincore(address.cast_mut().cast(), 1, &mut bit) } == 0 {
        Ok(bit & 1 != 0)
    } else {
        Err(io::Error::last_os_error())
    }
}

#[test]
fn single_page_query_requires_a_live_aligned_byte() {
    #[repr(align(4096))]
    struct Aligned([u8; 4096]);
    let data = std::hint::black_box(Aligned([45; 4096]));
    assert!(resident(&[], 0).is_err());
    assert!(resident(&data.0, 1).is_err());
    assert!(resident(&data.0, 4096).is_err());
    assert!(resident(&data.0, usize::MAX).is_err());
    match resident(&data.0[..1], 0) {
        Ok(bit) => assert!(bit),
        Err(e) => assert!(matches!(
            e.kind(),
            io::ErrorKind::Unsupported | io::ErrorKind::PermissionDenied
        )),
    }
    assert_eq!(data.0[0], 45);
}
