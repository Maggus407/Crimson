//! Revalidate a hash of the open mapping without following a possibly replaced
//! path. This is only a veto on reuse. A fresh process must hash the data again.
//! As for all mmap readers, modifying mapped model files is unsupported.
use super::{File, GgufFile};
use std::io;
use std::os::unix::fs::MetadataExt;

type Stamp = (u64, u64, u64, i64, i64, i64, i64);

fn stamp(st: &std::fs::Metadata) -> Stamp {
    (
        st.dev(),
        st.ino(),
        st.len(),
        st.mtime(),
        st.mtime_nsec(),
        st.ctime(),
        st.ctime_nsec(),
    )
}

pub struct MappingGuard {
    file: File,
    original: Stamp,
}

impl MappingGuard {
    pub fn unchanged(&self) -> bool {
        self.file
            .metadata()
            .is_ok_and(|s| stamp(&s) == self.original)
    }
}

impl GgufFile {
    pub fn mapping_guard(&self) -> io::Result<MappingGuard> {
        let guard = MappingGuard {
            file: self.lanes[0].try_clone()?,
            original: stamp(&self.opened),
        };
        if !guard.unchanged() {
            return Err(io::Error::other("mapped model changed"));
        }
        Ok(guard)
    }
}

#[test]
fn same_length_and_restored_mtime_cannot_revalidate_changed_mapping() {
    use std::io::{Seek, SeekFrom, Write};
    let path = std::env::temp_dir().join(format!("gguf-mapping-test-{}", std::process::id()));
    let mut f = File::create_new(&path).unwrap();
    f.write_all(b"GGUF\x03\0\0\0").unwrap();
    f.set_len(2 << 20).unwrap();
    let m = GgufFile::open(&path, 0).unwrap();
    let original = f.metadata().unwrap().modified().unwrap();
    let guard = m.mapping_guard().unwrap();
    assert!(guard.unchanged());
    drop(m);
    // Keep only the descriptor, never mutate a live mapping in a test.
    std::thread::sleep(std::time::Duration::from_millis(20));
    f.seek(SeekFrom::End(-1)).unwrap();
    f.write_all(&[1]).unwrap();
    f.set_modified(original).unwrap();
    assert!(!guard.unchanged());
    std::fs::remove_file(path).unwrap();
}
