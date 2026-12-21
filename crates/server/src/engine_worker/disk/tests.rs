use super::*;

const KEY: [u8; 32] = [7; 32];

fn conv(tokens: impl Iterator<Item = u32>, np: usize) -> Stored {
    let tokens: Vec<u32> = tokens.collect();
    let n = tokens.len() as u32;
    Stored {
        tokens,
        np,
        points: vec![n / 2, n],
    }
}

fn write(d: &Disk, s: &Stored, fill: u8) -> bool {
    let data = vec![fill; 3000];
    d.save::<()>(s, 3000, |sink| Ok(data.chunks(1100).all(sink)))
        .unwrap()
}

fn read(d: &Disk, ident: &[u32], have: usize) -> Option<(Stored, Option<u8>)> {
    let (s, mut f, path) = d.best(ident, have, &|_, _| Some(3000))?;
    let mut data = vec![0; 3000];
    let ok = data.chunks_mut(1100).all(|p| get(&mut f, p));
    if !ok {
        d.forget(&path);
    }
    let same = data.iter().all(|&b| b == data[0]);
    Some((s, (ok && same).then(|| data[0])))
}

fn names(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<_> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.file_name().unwrap() != "lock")
        .collect();
    v.sort();
    v
}

#[test]
fn conversations_survive_and_nothing_wrong_is_read() {
    let dir = std::env::temp_dir().join(format!("crimson-disk-{}", std::process::id()));
    let open = |max, key| Disk::open(dir.clone(), max, key);
    let a = conv(0..6000, 5000);
    let b = conv(100_000..108_000, 7000);
    let next: Vec<u32> = (0..6000).chain([1, 2, 3]).collect();
    {
        let d = open(1 << 30, KEY).unwrap();
        assert!(open(1 << 30, KEY).is_err(), "one process at a time");
        assert!(read(&d, &next, 0).is_none());
        assert!(write(&d, &a, 1) && write(&d, &b, 2));
        assert!(write(&d, &a, 9), "already there");
    }
    let d = open(1 << 30, KEY).unwrap();
    assert_eq!(names(&dir).len(), 2);
    assert_eq!(read(&d, &next, 0), Some((a.clone(), Some(1))));
    // memory already has most of it; the prompt shares half; it shares too little
    assert!(read(&d, &next, 5000).is_none());
    let half: Vec<u32> = (0..3500).chain(9_000..12_000).collect();
    assert_eq!(read(&d, &half, 0).unwrap().0, a);
    let little: Vec<u32> = (0..2000).chain(9_000..12_000).collect();
    assert!(read(&d, &little, 0).is_none());
    // the next turn replaces its own past and leaves the other conversation
    let longer = conv((0..5000).chain(20_000..23_000), 7900);
    assert!(write(&d, &longer, 3));
    assert_eq!(names(&dir).len(), 2);
    assert!(read(&d, &next, 0).is_none_or(|r| r.0 == longer));
    assert_eq!(
        read(&d, &[&b.tokens[..], &[5]].concat(), 0),
        Some((b, Some(2)))
    );
    // a failed write leaves nothing behind
    let c = conv(200_000..206_000, 6000);
    assert_eq!(d.save::<()>(&c, 3000, |_| Ok(false)), Ok(false));
    assert_eq!(d.save(&c, 3000, |_| Err(5)), Err(5));
    assert_eq!(d.save::<()>(&c, 3000, |s| Ok(s(&[0; 10]))), Ok(false));
    assert_eq!(names(&dir).len(), 2);
    drop(d);
    // any damaged byte: no data, or not even an entry
    for path in names(&dir) {
        let good = fs::read(&path).unwrap();
        let ident = |d: &Disk| {
            let f = d.files.lock().unwrap();
            f.iter()
                .find(|e| e.path == path)
                .map(|e| [&e.stored.tokens[..], &[5]].concat())
        };
        for at in [
            0,
            20,
            41,
            50,
            60,
            FIXED + 30,
            good.len() - 2000,
            good.len() - 1,
        ] {
            let mut bad = good.clone();
            bad[at] ^= 4;
            fs::write(&path, &bad).unwrap();
            let d = open(1 << 30, KEY).unwrap();
            assert!(at != 0 || ident(&d).is_none());
            if let Some(id) = ident(&d) {
                assert_eq!(read(&d, &id, 0).unwrap().1, None, "byte {at}");
                assert!(read(&d, &id, 0).is_none());
            }
            // without its first bytes it is not recognized as ours: never read, but not deleted either
            assert_eq!(path.exists(), at == 0, "byte {at}");
            fs::write(&path, &good).unwrap();
        }
        fs::write(&path, &good[..good.len() - 5]).unwrap();
        let d = open(1 << 30, KEY).unwrap();
        assert_eq!(read(&d, &ident(&d).unwrap(), 0).unwrap().1, None);
        fs::write(&path, &good).unwrap();
    }
    // the quota drops what was used longest ago; another program version drops everything of ours
    let d = open(90_000, KEY).unwrap();
    for i in 0..4u32 {
        assert!(write(
            &d,
            &conv(i * 10_000 + 300_000..i * 10_000 + 306_000, 6000),
            4
        ));
    }
    let last: Vec<u32> = (330_000..336_001).collect();
    assert_eq!(read(&d, &last, 0).unwrap().1, Some(4));
    assert_eq!(names(&dir).len(), 3);
    assert!(
        !write(&d, &conv(0..30_000, 30_000), 5),
        "larger than the quota"
    );
    drop(d);
    fs::write(dir.join("notes.txt"), "not ours").unwrap();
    fs::write(dir.join("1.part"), [MAGIC, &b"interrupted"[..]].concat()).unwrap();
    drop(open(1 << 30, [8; 32]).unwrap());
    assert_eq!(names(&dir), [dir.join("notes.txt")]);
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn only_our_own_files_are_deleted() {
    let dir = std::env::temp_dir().join(format!("crimson-disk-own-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let d = Disk::open(dir.clone(), 1 << 20, KEY).unwrap();
    assert!(write(&d, &conv(0..5000, 4000), 1));
    drop(d);
    let theirs = ["download.part", "notes.conv", "empty.part", "other.txt"];
    for name in theirs {
        fs::write(
            dir.join(name),
            if name == "empty.part" {
                ""
            } else {
                "not ours at all"
            },
        )
        .unwrap();
    }
    let mut cut = MAGIC.to_vec();
    cut.extend([1, 2, 3]);
    fs::write(dir.join("left.part"), cut).unwrap();
    fs::write(dir.join("older.conv"), "CRMDK001 an earlier format").unwrap();
    // another server's key: its files go, and the interrupted one, nothing else
    let d = Disk::open(dir.clone(), 1 << 20, [9; 32]).unwrap();
    assert!(d.files.lock().unwrap().is_empty());
    let mut left: Vec<_> = (fs::read_dir(&dir).unwrap())
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    left.sort();
    assert_eq!(
        left,
        [
            "download.part",
            "empty.part",
            "lock",
            "notes.conv",
            "other.txt"
        ]
    );
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn engine_switches_are_part_of_the_key() {
    let of = |v: &[(&str, &str)]| switches(v.iter().map(|(k, v)| (k.into(), v.into())));
    let a = of(&[("PF_F16", "1"), ("KV_Q8", "0"), ("HOME", "/a")]);
    assert_eq!(a, of(&[("KV_Q8", "0"), ("HOME", "/b"), ("PF_F16", "1")]));
    assert_ne!(a, of(&[("KV_Q8", "0"), ("PF_F16", "0")]));
    assert_ne!(a, of(&[("KV_Q8", "0")]));
    assert_eq!(of(&[("LANG", "C"), ("AMD_ENGINE_MODEL", "/m")]), "");
}
