use super::*;

#[test]
fn hints_require_explicit_opt_in() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    assert!(!requested(None));
    for v in ["", "0", "01", "yes", " 1", "1 "] {
        assert!(!requested(Some(OsStr::new(v))));
    }
    assert!(!requested(Some(OsStr::from_bytes(&[0xff]))));
    assert!(requested(Some(OsStr::new("1"))));
}

fn table() -> ngram::Table {
    let bytes = ngram::ROWS * ROW as u64;
    ngram::Table {
        replacement: false,
        format: GgmlType::IQ4_NL,
        row_bytes: ROW as u64,
        offset: 192,
        bytes,
        mapped_bytes: 192 + bytes,
    }
}

#[test]
fn only_the_complete_bundled_layout() {
    let t = table();
    assert!(supported(t));
    for other in [
        ngram::Table {
            replacement: true,
            ..t
        },
        ngram::Table {
            format: GgmlType::Q8_0,
            ..t
        },
        ngram::Table {
            format: GgmlType::BF16,
            ..t
        },
        ngram::Table { row_bytes: 73, ..t },
        ngram::Table {
            mapped_bytes: t.mapped_bytes - 1,
            ..t
        },
        ngram::Table {
            bytes: t.bytes - 1,
            ..t
        },
        ngram::Table {
            offset: u64::MAX,
            ..t
        },
    ] {
        assert!(!supported(other));
    }
}

#[test]
fn sample_covers_every_tile_and_head_and_propagates_failures() {
    for count in [0, 1, 7, 8, 63, 64] {
        let mut heads = [0; ple::N_HEADS];
        let mut calls = 0;
        let result = cold(|token, head| {
            assert_eq!(token / TILE, calls);
            assert!(token < BATCH);
            calls += 1;
            heads[head] += 1;
            Ok(calls > count)
        })
        .unwrap();
        assert_eq!(calls, 64);
        assert_eq!(heads, [4; 16]);
        assert_eq!(result, count >= 8);
    }
    let mut calls = 0;
    let err = cold(|_, _| {
        calls += 1;
        if calls == 63 {
            return Err(io::ErrorKind::Interrupted.into());
        }
        Ok(false)
    })
    .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::Interrupted);
    assert_eq!(calls, 63);
}

#[test]
fn merge_adjacent_pages_clip_the_end_and_skip_gaps() {
    let t = table();
    let span = t.offset as usize..t.mapped_bytes as usize;
    let last = (span.end - 1) / PAGE * PAGE;
    let mut buf = [f32::NAN; 20];
    // Row 54 starts at byte 4080 and crosses onto page 1.
    let rows = [ngram::ROWS - 1, 54, 53, 54, 0, 56, 233];
    let mut calls = Vec::new();
    hints(rows.into_iter(), span.clone(), &mut buf, |range| {
        calls.push(range);
        Ok(())
    })
    .unwrap();
    assert_eq!(calls, [0..2 * PAGE, 4 * PAGE..5 * PAGE, last..span.end]);
    for bad in [ngram::ROWS, u64::MAX] {
        assert!(hints([0, bad].into_iter(), span.clone(), &mut buf, |_| panic!()).is_err());
    }
    assert!(hints([54].into_iter(), span.clone(), &mut buf[..1], |_| panic!()).is_err());
    let mut sent = 0;
    let failure = hints(rows.into_iter(), span, &mut buf, |_| {
        sent += 1;
        if sent == 2 {
            return Err(io::ErrorKind::Interrupted.into());
        }
        Ok(())
    });
    assert_eq!(failure.unwrap_err().kind(), io::ErrorKind::Interrupted);
    assert_eq!(sent, 2);
}

#[test]
fn full_batch_ordering_matches_distinct_page_set() {
    use std::collections::BTreeSet;
    let t = table();
    let span = t.offset as usize..t.mapped_bytes as usize;
    let rows = (0..BATCH * ple::N_HEADS).map(|i| (i as u64 * 3907) % ngram::ROWS);
    let expected = rows
        .clone()
        .flat_map(|r| {
            let start = span.start + ROW * r as usize;
            [start / PAGE, (start + ROW - 1) / PAGE]
        })
        .collect::<BTreeSet<_>>();
    let mut seen = Vec::new();
    let mut buf = vec![0.0; 2 * BATCH * ple::N_HEADS];
    hints(rows, span.clone(), &mut buf, |r| {
        assert!(r.start.is_multiple_of(PAGE) && r.end <= span.end);
        seen.extend(r.start / PAGE..r.end.div_ceil(PAGE));
        Ok(())
    })
    .unwrap();
    assert!(seen.into_iter().eq(expected));
}

#[test]
fn verification_probes_both_groups_and_respects_errors() {
    let mut sampled = Vec::new();
    let hot = cold_window(|head| {
        sampled.push(head);
        Ok(true)
    })
    .unwrap();
    assert!(!hot && sampled.len() == 2);
    assert!(sampled[0] < ple::N_HEADS / 2);
    assert!((ple::N_HEADS / 2..ple::N_HEADS).contains(&sampled[1]));
    for miss in sampled {
        assert!(cold_window(|head| Ok(head != miss)).unwrap());
        assert!(
            cold_window(|head| {
                if head == miss {
                    Err(io::ErrorKind::Interrupted.into())
                } else {
                    Ok(true)
                }
            })
            .is_err()
        );
    }
}

#[test]
fn small_window_can_reuse_the_same_page_without_extra_storage() {
    let t = table();
    let span = t.offset as usize..t.mapped_bytes as usize;
    let mut scratch = vec![f32::NAN; ple::WIDTH];
    let mut sent = Vec::new();
    let rows = [0, 0, 1, ngram::ROWS - 1, ngram::ROWS - 1];
    hints(rows.into_iter(), span.clone(), &mut scratch, |r| {
        sent.push(r);
        Ok(())
    })
    .unwrap();
    assert_eq!(sent, [0..PAGE, ((span.end - 1) / PAGE * PAGE)..span.end]);
    assert!(scratch[2 * rows.len()..].iter().all(|v| v.is_nan()));
}

#[test]
fn warm_windows_back_off_per_generation() {
    let mut warm = Probe::default();
    let mut cold = Probe::default();
    let mut sampled = Vec::new();
    for i in 0..100 {
        warm.observe(|| {
            sampled.push(i);
            false
        });
        cold.observe(|| i == 0);
    }
    assert_eq!(sampled, [0, 1, 2, 3, 35, 67, 99]);
}

#[test]
fn one_miss_keeps_probing_even_across_a_run_of_hits() {
    for first_miss in [0, 1, 2, 3, 35, 67] {
        let mut probe = Probe::default();
        let mut sampled = Vec::new();
        for i in 0..first_miss + 100 {
            probe.observe(|| {
                if i >= first_miss {
                    sampled.push(i);
                }
                i == first_miss
            });
        }
        assert!(sampled.into_iter().eq(first_miss..first_miss + 100));
    }
}
