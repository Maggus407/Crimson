use super::*;
use format::{Blocks, encode, read_head};
use std::io::{Cursor, Seek, SeekFrom};

#[test]
fn bounded_header_and_metadata() {
    let s = conv(1);
    let (b, _, size) = encode(KEY, &s, 3000).unwrap();
    assert_eq!(size, b.len() as u64 + 3000 + 32);
    assert_eq!(read_head(&mut &b[..], size, false).unwrap().stored, s);
    for n in [0, 1, size - 1, size + 1, u64::MAX] {
        assert!(read_head(&mut &b[..], n, false).is_err());
    }
    for i in [
        0,
        7,
        8,
        39,
        40,
        44,
        48,
        52,
        56,
        60,
        64,
        68,
        72,
        79,
        80,
        b.len() - 1,
    ] {
        let mut bad = b.clone();
        bad[i] ^= 0xff;
        assert!(read_head(&mut &bad[..], size, false).is_err());
    }
    for count in [0, 1, 6, 7, 24, 25] {
        let mut v = s.clone();
        v.points = (0..count).rev().map(|n| 6000 - n * 32).collect();
        assert_eq!(encode(KEY, &v, 1).is_some(), matches!(count, 1 | 6));
    }
    for points in [
        vec![0, 6000],
        vec![8, 8, 6000],
        vec![100, 30, 6000],
        vec![500],
        vec![6001],
    ] {
        let mut v = s.clone();
        v.points = points;
        assert!(encode(KEY, &v, 1).is_none());
    }
    for np in [0, 6001, usize::MAX] {
        let mut v = s.clone();
        v.np = np;
        assert!(encode(KEY, &v, 1).is_none());
    }
    let mut v = s.clone();
    v.tokens[5] = u32::MAX;
    assert!(encode(KEY, &v, 1).is_none());
    for bytes in [0, u64::MAX, 25 << 30] {
        assert!(encode(KEY, &s, bytes).is_none());
    }
    for bytes in [(4 << 30) - 1, 4 << 30, (4 << 30) + 1, 13 << 30] {
        let (b, _, size) = encode(KEY, &s, bytes).unwrap();
        assert!(size > 4 << 30);
        assert!(read_head(&mut &b[..], size, false).is_ok());
    }
}

#[test]
fn corruption_reordering_and_smaller_transport() {
    let n = DISK_BLOCK as usize;
    let mut data = vec![42; 2 * n + 13];
    data[n] = 6;
    let len = data.len() as u64;
    let mut w = Blocks::new(KEY, len);
    let mut file = vec![];
    assert!(w.put(&mut file, &data));
    assert!(w.complete());
    let read = |b: &[u8], key| {
        let mut r = Blocks::new(key, len);
        let mut f = Cursor::new(b);
        let mut buf = vec![0; data.len()];
        let ok = buf.chunks_mut(n).all(|p| r.get(&mut f, p)) && r.complete();
        if ok {
            assert_eq!(buf, data)
        }
        ok
    };
    assert!(read(&file, KEY));
    assert!(!read(&file, [0; 32]));
    for i in [0, 1, n, n + 36, 2 * n + 65, file.len() - 1] {
        file[i] ^= 1;
        assert!(!read(&file, KEY));
        file[i] ^= 1;
        assert!(!read(&file[..i], KEY));
    }
    file.push(0);
    assert!(!read(&file, KEY));
    file.pop();
    let (a, b) = file.split_at_mut(n + 32);
    a.swap_with_slice(&mut b[..n + 32]);
    assert!(!read(&file, KEY));
    file.copy_within(0..n + 32, n + 32);
    assert!(!read(&file, KEY));
}

#[test]
fn changed_last_byte_is_not_published_or_touched() {
    let t = Temp::new();
    let d = t.open();
    let mut i = Index::scan(&d, CAP, KEY).unwrap();
    save(&d, &mut i, 1, CAP, SystemTime::now());
    let mut c = best(&d, &mut i, 1).unwrap();
    let path = t.0.join(d.names().unwrap().pop().unwrap());
    let mut f = File::options().write(true).open(path).unwrap();
    f.seek(SeekFrom::End(-2)).unwrap();
    f.write_all(&[1, 2]).unwrap();
    assert!(!c.blocks.get(&mut c.file, &mut [0; 3000]));
    i.finish(&d, &c, false);
    assert!(best(&d, &mut i, 1).is_none());
    assert!(d.names().unwrap().is_empty());
}

#[test]
fn permissions_symlinks_hardlinks_and_exclusive_lock() {
    let t = Temp::new();
    fs::set_permissions(&t.0, fs::Permissions::from_mode(0o755)).unwrap();
    assert!(Directory::open(t.0.clone()).is_err());
    fs::set_permissions(&t.0, fs::Permissions::from_mode(0o700)).unwrap();
    let d = t.open();
    assert_eq!(fs::metadata(&t.0).unwrap().mode() & 0o777, 0o700);
    assert!(Directory::open(t.0.clone()).is_err());
    let lock = t.0.join(".crimson-disk.lock");
    let file = t.0.join("sentinel");
    fs::write(&file, b"CRMDK003").unwrap();
    let p = t.0.join(store::filename(KEY, "conv"));
    symlink(&file, &p).unwrap();
    assert!(d.read(p.file_name().unwrap().to_str().unwrap()).is_err());
    fs::hard_link(&lock, t.0.join("lock2")).unwrap();
    assert!(d.names().is_err());
    drop(d);
    fs::remove_file(&lock).unwrap();
    symlink(&file, &lock).unwrap();
    assert!(Directory::open(t.0.clone()).is_err());
    assert_eq!(fs::read(&file).unwrap(), b"CRMDK003");
    let q = Temp::new();
    let link = q.0.join("root");
    symlink(&t.0, &link).unwrap();
    assert!(Directory::open(link.join("new")).is_err());
    assert!(!t.0.join("new").exists());
}
#[test]
fn no_clobber_or_leak_after_interrupted_publication() {
    let t = Temp::new();
    let d = t.open();
    let mut i = Index::scan(&d, CAP, KEY).unwrap();
    assert!(d.create("too-big", u64::MAX).is_err());
    let (b, hash, bytes) = encode(KEY, &conv(1), 3000).unwrap();
    let part = store::filename(hash, "part");
    let dest = store::filename(hash, "conv");
    let mut temp = d.create(&part, bytes).unwrap();
    assert_eq!(temp.file.metadata().unwrap().mode() & 0o777, 0o600);
    temp.file.write_all(&b).unwrap();
    assert_eq!(save(&d, &mut i, 1, CAP, SystemTime::now()).reason, "create");
    assert_eq!(fs::read(t.0.join(&part)).unwrap(), b);
    // A restart can recognise a complete authenticated header even without payload.
    Index::scan(&d, CAP, KEY).unwrap();
    assert!(!t.0.join(&part).exists());
    drop(temp);
    let unrelated = t.0.join("other.conv");
    fs::write(&unrelated, b"CRMDK").unwrap();
    let path = t.0.join(&dest);
    fs::write(&path, b"CRMDKforeign").unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    assert!(Index::scan(&d, CAP, KEY).unwrap().invalid);
    assert_eq!(
        save(&d, &mut i, 1, CAP, SystemTime::now()).reason,
        "publish"
    );
    assert_eq!(fs::read(&path).unwrap(), b"CRMDKforeign");
    assert_eq!(fs::read(unrelated).unwrap(), b"CRMDK");
    assert!(!t.0.join(&part).exists());
    let rollback = i
        .save::<()>(&d, CAP, KEY, &conv(2), 3000, SystemTime::now(), |f| {
            Ok(f(&[0; 2]))
        })
        .unwrap();
    assert_eq!(rollback.reason, "short_write");
    assert_eq!(d.names().unwrap(), [dest]);
}
