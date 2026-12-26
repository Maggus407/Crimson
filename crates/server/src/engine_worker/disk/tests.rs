use super::*;
use directory::Directory;
use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
use store::Index;

mod corrupt;
mod crash;
const KEY: Key = [7; 32];
const CAP: u64 = 1 << 30;
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        use std::os::unix::fs::DirBuilderExt;
        let name = format!(
            "crimson-{}-{:?}-{}",
            std::process::id(),
            std::thread::current().id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let dir = std::env::temp_dir().join(name);
        fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
        Self(dir)
    }
    /// A child process that another test starts holds our lock between its fork and its exec.
    fn open(&self) -> Directory {
        for _ in 0..200 {
            match Directory::open(self.0.clone()) {
                Err(e) if e.get_ref().is_some_and(|e| e.is::<fs::TryLockError>()) => {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                d => return d.unwrap(),
            }
        }
        panic!("the lock is still held after a second");
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn conv(id: u32) -> Stored {
    Stored {
        tokens: vec![id; 6000],
        np: 5500,
        points: vec![3000, 6000],
        end_win: true,
        end_new: true,
        pins: vec![25],
        headers: vec![24],
        chunks: vec![(0, 2048), (2048, 4096)],
    }
}
fn save(d: &Directory, i: &mut Index, id: u32, max: u64, time: SystemTime) -> Save {
    i.save::<()>(d, max, KEY, &conv(id), 3000, time, |sink| {
        Ok(sink(&[id as u8; 3000]))
    })
    .unwrap()
}
fn best(d: &Directory, i: &mut Index, id: u32) -> Option<store::Candidate> {
    i.best(d, KEY, &vec![id; 6001], 0, |_, _| Some(3000))
}

#[test]
fn r01_profiles_survive_roundtrip_and_same_adapter_keeps_key() {
    let t = Temp::new();
    let d = t.open();
    let mut i = Index::scan(&d, CAP, KEY).unwrap();
    assert_eq!(save(&d, &mut i, 1, CAP, SystemTime::now()).reason, "saved");
    assert_eq!(
        save(&d, &mut i, 1, CAP, SystemTime::now()).reason,
        "duplicate"
    );
    drop(d);
    let d = t.open();
    let mut other = Index::scan(&d, CAP, [0; 32]).unwrap();
    assert!(other.incompatible);
    assert!(
        other
            .best(&d, [0; 32], &[1; 6001], 0, |_, _| Some(3000))
            .is_none()
    );
    let mut i = Index::scan(&d, CAP, KEY).unwrap();
    let mut c = best(&d, &mut i, 1).unwrap();
    assert_eq!(c.head.stored, conv(1));
    let mut b = [0; 3000];
    assert!(c.blocks.get(&mut c.file, &mut b) && c.blocks.complete());
    assert_eq!(b, [1; 3000]);
    i.finish(&d, &c, true);
    assert!(
        i.best(&d, KEY, &[1; 6001], 5000, |_, _| Some(3000))
            .is_none()
    );
    assert!(i.best(&d, KEY, &[1; 2000], 0, |_, _| Some(3000)).is_none());
    assert_eq!(
        i.best(&d, KEY, &[1; 3500], 0, |_, _| Some(3000))
            .unwrap()
            .point,
        3000
    );
    let key = |uuid: u8, dims: &[u64], target: &str| {
        identity::layout(KEY, &[uuid; 16], "XTX", dims, "f16", target).key()
    };
    let dims = [131072, 131072, 2048, 8192, 12, 3, 0];
    let h = key(1, &dims, "");
    assert_eq!(h, key(1, &dims, ""));
    assert_ne!(h, key(2, &dims, ""));
    for j in 0..dims.len() {
        let mut v = dims;
        v[j] += 1;
        assert_ne!(h, key(1, &v, ""))
    }
    let profiles = ["gre", "7800", "7600xt", ""];
    let keys = profiles.map(|p| key(1, &dims, p));
    assert_eq!(
        keys.into_iter()
            .collect::<std::collections::HashSet<_>>()
            .len(),
        4
    );
    assert_eq!(keys[3], h);
}

#[test]
fn r05_live_wins_and_quota_reapplied_before_use() {
    let t = Temp::new();
    let d = t.open();
    let mut i = Index::scan(&d, CAP, KEY).unwrap();
    let size = format::encode(KEY, &conv(1), 3000).unwrap().2;
    let top = i.reserve_times(3).unwrap();
    assert_eq!(save(&d, &mut i, 1, size - 1, top).reason, "quota");
    assert_eq!(save(&d, &mut i, 1, size, top).bytes, size);
    for id in 2..=3 {
        assert_eq!(
            save(&d, &mut i, id, size, top - Duration::from_millis(id.into())).reason,
            "quota"
        );
    }
    assert!(best(&d, &mut i, 1).is_some());
    let future = top + Duration::from_secs(86400);
    save(&d, &mut i, 2, CAP, future);
    let mut i = Index::scan(&d, size, KEY).unwrap();
    assert!(best(&d, &mut i, 2).is_some());
    assert!(best(&d, &mut i, 1).is_none());
    assert!(i.reserve_times(1).unwrap() > future);
    Index::scan(&d, 1, KEY).unwrap();
    assert!(d.names().unwrap().is_empty());
}

#[test]
fn r06_score_all_eligible_candidates() {
    // Sparse extents exercise true physical format lengths without allocating the payload.
    let t = Temp::new();
    let d = t.open();
    let bytes = |n: u32, k: usize| 12672 * u64::from(n) + 66213888 * k as u64;
    for points in [vec![8192, 9000, 11000, 240000], vec![4096, 8000, 16384]] {
        let n = *points.last().unwrap();
        let mut s = conv(3);
        s.tokens = vec![2; n as usize];
        s.tokens[..points[0] as usize].fill(1);
        s.points = points;
        let (head, h, size) = format::encode(KEY, &s, bytes(n, s.points.len())).unwrap();
        let name = store::filename(h, "conv");
        let mut f = d
            .create(&store::filename(h, "part"), head.len() as u64)
            .unwrap();
        f.file.write_all(&head).unwrap();
        f.file.set_len(size).unwrap();
        f.publish(&name, size, SystemTime::now()).unwrap();
    }
    let mut i = Index::scan(&d, 8 * CAP, KEY).unwrap();
    assert_eq!(
        i.best(&d, KEY, &[1; 9000], 0, |n, k| Some(bytes(n, k)))
            .unwrap()
            .point,
        4096
    );
    assert!(
        i.best(&d, KEY, &[1; 9000], 3900, |n, k| Some(bytes(n, k)))
            .is_none()
    );
}
#[test]
fn r07_full_mapped_shards_detect_changed_tail() {
    use std::io::{Seek, SeekFrom};
    let t = Temp::new();
    let path = t.0.join("weights");
    let mut f = File::create_new(&path).unwrap();
    f.set_len(2 << 20).unwrap();
    let m = f.metadata().unwrap().modified().unwrap();
    let before = identity::shard(&fs::read(&path).unwrap()).unwrap();
    f.seek(SeekFrom::Start(1 << 20)).unwrap();
    f.write_all(&[1]).unwrap();
    f.set_modified(m).unwrap();
    assert_ne!(before, identity::shard(&fs::read(&path).unwrap()).unwrap());
}
#[test]
fn r09_similar_branches_and_distinct_points_survive() {
    let mut a = conv(1);
    a.np = 5010;
    let mut b = a.clone();
    b.tokens[5000..].fill(2);
    b.np = 5020;
    assert!(!a.continued_by(&b));
    let mut c = a.clone();
    c.points[0] = 4000;
    let t = Temp::new();
    let d = t.open();
    let mut i = Index::scan(&d, CAP, KEY).unwrap();
    for s in [&a, &b, &c] {
        assert_eq!(
            i.save::<()>(&d, CAP, KEY, s, 1, SystemTime::now(), |f| Ok(f(&[0])))
                .unwrap()
                .reason,
            "saved"
        );
    }
    assert_eq!(d.names().unwrap().len(), 3);
}

#[test]
fn cli_limits_and_unsupported_combinations() {
    let check = |v: &[&str]| {
        crate::args::check(&v.iter().map(|s| s.to_string()).collect::<Vec<_>>()).is_ok()
    };
    assert!(check(&["--disk-cache", "foo"]));
    for v in ["1", "40", "4096"] {
        assert!(check(&["--disk-cache", "foo", "--disk-cache-gib", v]));
    }
    for v in ["", "-2", "0", "4097", "NaN", "18446744073709551616"] {
        assert!(!check(&[
            "--print-plan",
            "--disk-cache",
            "foo",
            "--disk-cache-gib",
            v
        ]));
    }
    assert!(!check(&["--disk-cache-gib", "22"]));
    assert!(!check(&["--disk-cache", ""]));
    assert!(!check(&["--disk-cache", "a", "--disk-cache", "b"]));
    assert!(!check(&["--disk-cache"]));
    let mut o = Options::serving();
    assert!(unsupported(&o, true).is_some());
    o.seqs = 2;
    assert!(unsupported(&o, false).is_some());
    o.seqs = 1;
    o.depth = engine::spec::Depth::Off;
    assert!(unsupported(&o, false).is_some());
}
