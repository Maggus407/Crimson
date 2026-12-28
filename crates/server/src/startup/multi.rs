//! Strict opt-in. Unsupported combinations fail before starting a listener.
use super::Flags;
use crate::engine_worker::{Options, multi::Config};
use engine::decode::multi::Plan;

pub(super) struct Split {
    ids: Vec<[u8; 16]>,
    pipeline: bool,
    handoff: bool,
    replicas: bool,
    cuts: Vec<usize>,
    speeds: Option<Vec<u32>>,
    caps: Vec<u64>,
}

fn uuid(s: &str) -> Result<[u8; 16], String> {
    let s = s.replace('-', "");
    if s.len() != 32 || !s.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err("expected full Vulkan device UUIDs".into());
    }
    let mut id = [0; 16];
    for (i, b) in id.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).map_err(|e| e.to_string())?;
    }
    Ok(id)
}

pub(super) fn parse(f: &Flags<'_>, native: bool) -> Result<Option<Split>, String> {
    if ![
        "--devices",
        "--parallel-mode",
        "--device-caps-mib",
        "--layer-cut",
        "--device-speeds",
        "--gpu-transport",
    ]
    .iter()
    .any(|k| f.flag(k))
    {
        return Ok(None);
    }
    if native
        || [
            "--device",
            "--ngram",
            "--mmproj",
            "--disk-cache",
            "--host-expert-layers",
            "--auto-host-experts",
            "--spill-order",
            "--vram-cap-mib",
            "--heap-snapshot",
            "--host-cache-budget",
            "--park-budget",
            "--suffix",
            "--margins",
            "--call-margins",
            "--shortlist",
        ]
        .iter()
        .any(|k| f.flag(k))
        || [
            "AMD_ENGINE_DEVICE",
            "AMD_ENGINE_DEVICE_KEEP_MIB",
            "AMD_ENGINE_VRAM_CAP_MIB",
            "AMD_ENGINE_NGRAM",
            "AMD_H20_SIDE",
        ]
        .iter()
        .any(|k| std::env::var_os(k).is_some())
    {
        return Err(
            "parallel mode conflicts with a single-device, placement, checkpoint, disk cache or draft option"
                .into(),
        );
    }
    let pipeline = match f.arg("--parallel-mode").as_deref() {
        Some("pipeline" | "handoff") => true,
        Some("layer" | "replica") => false,
        _ => return Err("select --parallel-mode layer, pipeline, handoff or replica".into()),
    };
    if !matches!(
        f.arg("--gpu-transport").as_deref(),
        None | Some("host" | "auto")
    ) {
        return Err("only host transport is supported".into());
    }
    let ids = f
        .arg("--devices")
        .ok_or("missing --devices UUID,UUID")?
        .split(',')
        .map(uuid)
        .collect::<Result<Vec<_>, _>>()?;
    let mut seen = std::collections::HashSet::new();
    if ids.len() < 2 || ids.iter().any(|id| *id == [0; 16] || !seen.insert(*id)) {
        return Err("expected at least two distinct device UUIDs".into());
    }
    let replicas = f.arg("--parallel-mode").as_deref() == Some("replica");
    let (cuts, speeds) = if replicas {
        if ["--layer-cut", "--device-speeds", "--gpu-transport"]
            .iter()
            .any(|k| f.flag(k))
        {
            return Err("replicas have no split or transport".into());
        }
        (vec![], None)
    } else if let Some(value) = f.arg("--layer-cut").filter(|s| s != "auto") {
        if f.flag("--device-speeds") {
            return Err("device speeds require auto placement".into());
        }
        let cuts = value
            .split(',')
            .map(|x| x.parse::<usize>().map_err(|_| "invalid layer cut"))
            .collect::<Result<Vec<_>, _>>()?;
        if cuts.len() + 1 != ids.len()
            || cuts.windows(2).any(|p| p[0] >= p[1])
            || cuts.contains(&0)
            || cuts.last().is_some_and(|&n| n >= engine::decode::N_LAYER)
        {
            return Err("expected N-1 increasing interior layer cuts".into());
        }
        (cuts, None)
    } else {
        let speeds = f
            .arg("--device-speeds")
            .map(|v| {
                v.split(',')
                    .map(|x| x.parse::<u32>().map_err(|_| "invalid speed"))
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?
            .unwrap_or_else(|| vec![1; ids.len()]);
        if speeds.len() != ids.len() {
            return Err("supply one speed per device".into());
        }
        (Plan::balanced_cuts(&speeds)?, Some(speeds))
    };
    let caps = f
        .arg("--device-caps-mib")
        .map(|v| {
            v.split(',')
                .map(|x| {
                    x.parse::<u64>()
                        .ok()
                        .filter(|n| (1..=262144).contains(n))
                        .map(|n| n << 20)
                        .ok_or("invalid device cap")
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .transpose()?
        .unwrap_or_default();
    if !caps.is_empty() && caps.len() != ids.len() {
        return Err("supply one cap per device".into());
    }
    if f.arg("--spec").as_deref() != Some("0") || f.arg("--park").as_deref() != Some("0") {
        return Err("experimental multi-GPU server requires --spec 0 --park 0".into());
    }
    Ok(Some(Split {
        replicas,
        ids,
        handoff: f.arg("--parallel-mode").as_deref() == Some("handoff"),
        pipeline,
        cuts,
        speeds,
        caps,
    }))
}

impl Split {
    pub fn resolve(self, w: &model::Weights, opt: &Options) -> Result<Config, String> {
        if opt.seqs != 1
            || !opt.kv_q8
            || opt.hot != opt.ctx
            || opt.depth.drafts() != 0
            || opt.park != 0
            || opt.vision.is_some()
            || opt.suffix.is_some()
            || opt.placement.auto
            || opt.placement.cap.is_some()
        {
            return Err(
                "parallel mode requires one text sequence, Q8 resident KV, no drafts, no offload"
                    .into(),
            );
        }
        let plan = Plan {
            devices: self.ids,
            model: w.model.files[0].path.clone(),
            ctx: opt.ctx,
            cuts: self.cuts,
            caps: self.caps,
            audit: false,
            handoff: self.handoff,
            delay_ms: 0,
        };
        if self.replicas {
            plan.validate_replicas()?;
        } else {
            plan.validate()?;
        }
        Ok(Config {
            speeds: self.speeds,
            replicas: self.replicas,
            plan,
            pipeline: self.pipeline,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn options(s: &str) -> Result<Option<Split>, String> {
        parse(
            &Flags(&s.split_whitespace().map(str::to_owned).collect::<Vec<_>>()),
            false,
        )
    }
    #[test]
    fn variable_device_counts() {
        for count in [2, 3, 4, 7, 8, 16, 39, 40] {
            let ids = (1..=count)
                .map(|i| format!("{i:032x}"))
                .collect::<Vec<_>>()
                .join(",");
            let opts = format!("--devices {ids} --parallel-mode pipeline --spec 0 --park 0");
            let replica = options(&opts.replace("pipeline", "replica"))
                .unwrap()
                .unwrap();
            assert!(replica.cuts.is_empty() && replica.replicas);
            assert_eq!(replica.ids.len(), count);
            if count == 40 {
                assert!(options(&opts).is_err());
                continue;
            }
            let auto = options(&opts).unwrap().unwrap();
            assert_eq!(auto.cuts.len(), count - 1);
            let explicit = auto
                .cuts
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            let manual = options(&format!("{opts} --layer-cut {explicit}"))
                .unwrap()
                .unwrap();
            assert_eq!(manual.cuts, auto.cuts);
            assert!(manual.speeds.is_none());
            assert!(options(&opts.replace(&ids, &format!("{ids},{:032x}", 1))).is_err());
        }
    }

    #[test]
    fn unequal_boards() {
        let ids = (1..=3)
            .map(|i| format!("{i:032x}"))
            .collect::<Vec<_>>()
            .join(",");
        let opts = format!("--devices {ids} --parallel-mode handoff --spec 0 --park 0");
        let p = options(&format!(
            "{opts} --device-speeds 1,2,1 --device-caps-mib 24576,16384,8192"
        ))
        .unwrap()
        .unwrap();
        assert_eq!(p.cuts, [10, 30]);
        assert_eq!(p.caps, [24 << 30, 16 << 30, 8 << 30]);
        for bad in [
            "--layer-cut 20",
            "--layer-cut 9,9",
            "--layer-cut 18,9",
            "--layer-cut 0,1",
            "--layer-cut 10,40",
            "--device-speeds 1,0,1",
            "--device-speeds 1,1",
            "--layer-cut 10,30 --device-speeds 1,2,1",
            "--device-caps-mib 1,2",
        ] {
            assert!(options(&format!("{opts} {bad}")).is_err());
        }
    }
    #[test]
    fn explicit_only() {
        let ids = "00000000050000000000000000000000,00000000850000000000000000000000";
        let opts = format!("--devices {ids} --parallel-mode pipeline --spec 0 --park 0");
        assert!(options("--device 0").unwrap().is_none());
        assert!(options(&opts).unwrap().unwrap().pipeline);
        let replica = opts.replace("pipeline", "replica");
        assert!(options(&replica).unwrap().unwrap().replicas);
        assert!(options(&format!("{replica} --layer-cut 20")).is_err());
        assert!(options(&format!("{replica} --gpu-transport host")).is_err());
        let handoff = options(&opts.replace("pipeline", "handoff"))
            .unwrap()
            .unwrap();
        assert!(handoff.handoff && handoff.pipeline && !handoff.replicas);
        for bad in [
            "--device 0",
            "--gpu-transport peer",
            "--device-caps-mib 1000",
            "--mmproj a",
            "--disk-cache cache",
        ] {
            assert!(options(&format!("{opts} {bad}")).is_err());
        }
        assert!(options(&opts.replace("8500", "0500")).is_err());
        assert!(options(&opts.replace("pipeline", "tensor")).is_err());
        assert!(options(&opts.replace("--spec 0", "--spec 2")).is_err());
    }
}
