//! A separate libtest child owns the store. Interrupt only this child,
//! while it is blocked inside the real export callback. No device is opened.
use super::*;
use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};

const BLOCK: usize = DISK_BLOCK as usize;
const PAYLOAD: usize = BLOCK + 3000;
const PHASE: &str = "CRIMSON_PR25_SELFTEST_STOP_AFTER";

fn writer(count: usize) {
    assert!([0, BLOCK, PAYLOAD].contains(&count));
    let dir = std::env::current_dir().unwrap();
    assert_eq!(
        fs::read(dir.join("fixture")).unwrap(),
        b"private interrupted export test"
    );
    let d = Directory::open(dir).unwrap();
    let mut i = Index::scan(&d, CAP, KEY).unwrap();
    i.save::<()>(
        &d,
        CAP,
        KEY,
        &conv(2),
        PAYLOAD as u64,
        SystemTime::now(),
        |sink| {
            if count > 0 {
                assert!(sink(&vec![2; count]));
            }
            println!("PR25: pending {count}");
            std::io::stdout().flush().unwrap();
            // Bound the child's lifetime even if the test parent disappears.
            std::thread::sleep(Duration::from_secs(30));
            Err(())
        },
    )
    .unwrap();
    panic!("export unexpectedly continued")
}

#[test]
fn interrupted_real_export_keeps_previous_conversation() {
    if let Ok(phase) = std::env::var(PHASE) {
        return writer(phase.parse().unwrap());
    }
    let test = std::thread::current();
    let name = test.name().unwrap();
    for count in [0, BLOCK, PAYLOAD] {
        let t = Temp::new();
        fs::write(t.0.join("fixture"), b"private interrupted export test").unwrap();
        {
            let d = t.open();
            let mut i = Index::scan(&d, CAP, KEY).unwrap();
            assert_eq!(save(&d, &mut i, 1, CAP, SystemTime::now()).reason, "saved");
        }
        let no_open_checkpoint = crate::engine_worker::tests::SPAWN.write().unwrap();
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name, "--nocapture", "--test-threads=1"])
            .env(PHASE, count.to_string())
            .current_dir(&t.0)
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        drop(no_open_checkpoint);
        let marker = format!("PR25: pending {count}");
        let ready = BufReader::new(child.stdout.take().unwrap())
            .lines()
            .any(|l| l.is_ok_and(|s| s.ends_with(&marker)));
        if ready {
            child.kill().unwrap();
        }
        let status = child.wait().unwrap();
        use std::os::unix::process::ExitStatusExt;
        assert!(
            ready && status.signal() == Some(9),
            "child never reached {marker}"
        );
        let d = t.open();
        let (h, hash, _) = format::encode(KEY, &conv(2), PAYLOAD as u64).unwrap();
        let part = store::filename(hash, "part");
        let partial = d.read(&part).unwrap().metadata().unwrap().len();
        assert_eq!(
            partial,
            h.len() as u64 + count as u64 + 32 * count.div_ceil(BLOCK) as u64
        );
        let mut i = Index::scan(&d, CAP, KEY).unwrap();
        assert!(!t.0.join(part).exists());
        assert!(best(&d, &mut i, 2).is_none());
        let mut c = best(&d, &mut i, 1).unwrap();
        let mut data = [0; 3000];
        assert!(c.blocks.get(&mut c.file, &mut data) && c.blocks.complete());
        assert_eq!(data, [1; 3000]);
        assert_eq!(save(&d, &mut i, 2, CAP, SystemTime::now()).reason, "saved");
        assert!(best(&d, &mut i, 2).is_some());
        println!("interrupted at {count} payload bytes, previous and subsequent turns verified");
    }
}
