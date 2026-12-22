use super::*;
use engine::spec::{CacheEvent, CacheMemory, ParkAttempt, ParkOutcome};

#[test]
fn report_parking_reasons_victims_and_consumed_branches() {
    let mut g = GenStats::default();
    g.session.cache_events = vec![
        CacheEvent::Park(ParkAttempt {
            outcome: ParkOutcome::Refused,
            reason: "host_cache_budget",
            tokens: 9000,
            handed: true,
            requested_bytes: 4096,
            before_bytes: 3072,
            budget_bytes: 8192,
            ..Default::default()
        }),
        CacheEvent::Restore {
            tokens: 5000,
            handed: true,
            reused: 2048,
            retained: false,
            branch: true,
        },
        CacheEvent::Evict {
            tokens: 3100,
            handed: false,
            reason: "shelf_count",
        },
    ];
    g.session.cache_memory = Some(CacheMemory {
        parked_payload_bytes: 3000,
        parked_token_bytes: 72,
        buffers: engine::decode::HostCacheMemory {
            budget_bytes: Some(4096),
            total_bytes: 3000,
            peak_bytes: 4000,
            ..Default::default()
        },
        ..Default::default()
    });
    let t = timings(&g);
    let events = &t["cache_events"];
    assert_eq!(events[0]["reason"], "host_cache_budget");
    assert_eq!(events[0]["result"], "refused");
    assert_eq!(events[0]["changed_existing"], false);
    assert_eq!(events[1]["kind"], "restore");
    assert_eq!(events[1]["branch"], true);
    assert_eq!(events[1]["retained"], false);
    assert_eq!(events[2]["tokens"], 3100);
    let m = &t["cache_memory"];
    assert_eq!(m["shelf_bytes"], 3072);
    assert_eq!(m["total_bytes"], 3000);
    assert_eq!(m["budget_bytes"], 4096);
}

#[test]
fn disk_telemetry_only_when_configured() {
    let mut stats = GenStats::default();
    assert!(timings(&stats).get("disk_cache").is_none());
    let info = json!({"reason":"miss_budget","source":"cold","expected":8000,"reused":0});
    stats.session.disk_cache = Some(info.clone());
    assert_eq!(timings(&stats)["disk_cache"], info);
}
