use super::*;

fn scratch(name: &str) -> PathBuf {
    let n = TEMP.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("crimson-hash-{}-{name}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn cached_digest_is_reused_and_a_changed_file_is_not() {
    let dir = scratch("identity");
    let cache = dir.join("sha256.json");
    let file = dir.join("weights.bin");
    std::fs::write(&file, b"abc").unwrap();
    let before = std::fs::metadata(&file).unwrap();
    let identity = Identity::of(&before).unwrap();
    let key = key(&file, None).unwrap();
    assert!(lookup_at(&cache, &key, &identity).is_none());
    store_at(&cache, &key, &identity, &digest(b"abc"));
    assert_eq!(lookup_at(&cache, &key, &identity), Some(digest(b"abc")));
    std::fs::write(&file, b"abd").unwrap();
    let after = std::fs::metadata(&file).unwrap();
    let changed = Identity::of(&after).unwrap();
    assert_ne!(identity, changed);
    assert!(lookup_at(&cache, &key, &changed).is_none());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn whole_file_and_payload_use_separate_entries() {
    let dir = scratch("range");
    let cache = dir.join("sha256.json");
    let file = dir.join("table.bin");
    let bytes = b"headerPAYLOADtrailer";
    std::fs::write(&file, bytes).unwrap();
    let (whole, payload) = sha256_file_and_range_in(Some(&cache), &file, None, bytes, 6, 7);
    assert_eq!(whole, digest(bytes));
    assert_eq!(payload, digest(b"PAYLOAD"));
    let (whole_again, payload_again) =
        sha256_file_and_range_in(Some(&cache), &file, None, bytes, 6, 7);
    assert_eq!((&whole_again, &payload_again), (&whole, &payload));
    // A different identity forces both values to be computed again.
    let changed = b"headerXXXXXXXtrailer";
    std::fs::write(&file, changed).unwrap();
    let (whole_changed, payload_changed) =
        sha256_file_and_range_in(Some(&cache), &file, None, changed, 6, 7);
    assert_eq!(whole_changed, digest(changed));
    assert_eq!(payload_changed, digest(b"XXXXXXX"));
    assert_ne!(payload_changed, payload);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn mapped_identity_ignores_saved_benchmark_digests() {
    let dir = scratch("fresh");
    let cache = dir.join("sha256.json");
    let file = dir.join("table.bin");
    let mut bytes = vec![17; CHUNK + 97];
    bytes[CHUNK + 24] = 9;
    std::fs::write(&file, &bytes).unwrap();
    let st = Identity::of(&file.metadata().unwrap()).unwrap();
    let range = (19, CHUNK + 7);
    let marker = "7c".repeat(32);
    for part in [None, Some(range)] {
        store_at(&cache, &key(&file, part).unwrap(), &st, &marker);
    }
    let cached = sha256_file_and_range_in(Some(&cache), &file, None, &bytes, range.0, range.1);
    assert_eq!(cached, (marker.clone(), marker));
    let (whole, payload) = sha256_mapped_and_range(&bytes, range.0, range.1);
    assert_eq!(whole, digest(&bytes));
    assert_eq!(payload, digest(&bytes[range.0..range.0 + range.1]));
    assert_ne!((whole, payload), cached);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn reading_a_file_through_the_cache_matches_the_direct_hash() {
    let dir = scratch("file");
    let cache = dir.join("sha256.json");
    let file = dir.join("model.gguf");
    std::fs::write(&file, b"model bytes").unwrap();
    assert_eq!(
        sha256_file_in(Some(&cache), &file),
        Some(digest(b"model bytes"))
    );
    assert_eq!(
        sha256_file_in(Some(&cache), &file),
        Some(digest(b"model bytes"))
    );
    let _ = std::fs::remove_dir_all(dir);
}
