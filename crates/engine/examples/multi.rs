//! Experimental, explicit UUIDs only. Run with --features multi-gpu.
use engine::decode::multi::{Plan, Session};
use serde_json::json;
use std::io::BufRead;
use std::time::Instant;
fn uuid(s: &str) -> Result<[u8; 16], String> {
    let s = s.replace('-', "");
    if s.len() != 32 || !s.is_ascii() {
        return Err("UUID must have 32 hex digits".into());
    }
    let mut id = [0; 16];
    for (i, x) in id.iter_mut().enumerate() {
        *x = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).map_err(|e| e.to_string())?;
    }
    Ok(id)
}
fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [mode, devices, cut, ctx] = args.as_slice() else {
        return Err("single|serial|pipeline|handoff UUID[,UUID...] auto|CUT[,CUT...] CTX or estimate|estimate-handoff MIB[,MIB...] RAM_MIB CTX".into());
    };
    if matches!(mode.as_str(), "estimate" | "estimate-handoff") {
        let mib = |s: &str| {
            s.parse::<u64>()
                .ok()
                .and_then(|n| n.checked_mul(1 << 20))
                .ok_or("invalid MiB")
        };
        let caps = devices.split(',').map(mib).collect::<Result<Vec<_>, _>>()?;
        let w = model::Weights::open(benchrun::default_model()).map_err(|e| e.to_string())?;
        let est = Plan::estimate(
            &w,
            caps,
            mib(cut)?,
            ctx.parse().map_err(|_| "ctx")?,
            mode == "estimate-handoff",
        )?;
        println!(
            "{}",
            json!({"offline":true,"mode":mode,"cuts":est.cuts,"device_bytes":est.device,"ram_bytes":est.ram})
        );
        return Ok(());
    }
    let devices = devices
        .split(',')
        .map(uuid)
        .collect::<Result<Vec<_>, _>>()?;
    if mode == "link" {
        return engine::decode::multi::link::measure(devices.try_into().map_err(|_|"link requires two devices")?, |w|{
            println!("{}",json!({"source":w.source,"bytes":w.bytes,"copies":w.copies,"elapsed_ns":w.elapsed.as_nanos(),"wait_s":w.wait_s}));
        }).map_err(|e|e.to_string());
    }
    if !matches!(
        (mode.as_str(), devices.len()),
        ("single", 1) | ("pipeline" | "serial" | "handoff", 2..)
    ) {
        return Err("mode/device mismatch".into());
    }
    let audit = std::env::var_os("MG_AUDIT").is_some();
    let speeds = vec![1; devices.len()];
    let cuts = if cut == "auto" {
        Plan::balanced_cuts(&speeds)?
    } else if mode == "single" && cut == &engine::decode::N_LAYER.to_string() {
        vec![]
    } else {
        cut.split(',')
            .map(|c| c.parse().map_err(|_| "cut"))
            .collect::<Result<Vec<_>, _>>()?
    };
    let mut plan = Plan {
        devices,
        model: benchrun::default_model(),
        cuts,
        ctx: ctx.parse().map_err(|_| "ctx")?,
        caps: std::env::var("MG_CAPS_MIB")
            .ok()
            .map(|s| {
                s.split(',')
                    .map(|x| {
                        x.parse::<u64>()
                            .ok()
                            .and_then(|n| n.checked_mul(1 << 20))
                            .ok_or("invalid cap")
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?
            .unwrap_or_default(),
        delay_ms: std::env::var("MG_DELAY_MS")
            .unwrap_or_else(|_| "0".into())
            .parse()
            .map_err(|_| "invalid delay")?,
        handoff: mode == "handoff",
        audit,
    };
    plan.validate()?;
    if cut == "auto" && speeds.len() > 1 {
        let w = model::Weights::open(&plan.model).map_err(|e| e.to_string())?;
        plan.fit(&w, &speeds)?;
    }
    eprintln!("mode={mode} plan={plan:?}");
    if std::env::var_os("MG_PROBE").is_some() {
        return Session::probe(plan);
    }
    let ctx = plan.ctx as usize;
    let w = model::Weights::open(&plan.model).map_err(|e| e.to_string())?;
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).map_err(|e| e.to_string())?;
    let template = template::ChatTemplate::from_gguf(&w.model).map_err(|e| e.to_string())?;
    let stop: Vec<_> = ["<|im_end|>", "<|endoftext|>"]
        .iter()
        .flat_map(|x| tok.encode(x, true))
        .collect();
    let start = Instant::now();
    let mut session = Session::open(plan)?;
    println!(
        "{}",
        json!({"loaded_ms":start.elapsed().as_millis(),"mode":mode,"chunk":engine::decode::pf_max()})
    );
    let mut seq: Vec<u32> = vec![];
    let mut parked = None;
    for line in std::io::stdin().lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        let v: serde_json::Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
        let resume = v
            .get("resume")
            .map(|x| x.as_bool().ok_or("invalid resume"))
            .transpose()?
            .unwrap_or(false);
        let park = v
            .get("park")
            .map(|x| x.as_bool().ok_or("invalid park"))
            .transpose()?
            .unwrap_or(false);
        let warm = v
            .get("warm")
            .map(|x| x.as_bool().ok_or("invalid warm flag"))
            .transpose()?
            .unwrap_or(false);
        if v.get("text").is_some() == v.get("ids").is_some() || warm && v.get("text").is_some() {
            return Err("expected cold text or token IDs".into());
        }
        let begin = Instant::now();
        if resume {
            if !warm {
                return Err("resume requires a warm request".into());
            }
            session.resume()?;
            seq = parked.take().ok_or("missing saved tokens")?;
        }
        if !warm {
            seq.clear();
        }
        let mut ids = if let Some(text) = v["text"].as_str() {
            let msgs = json!([{"role":"user","content":text}]);
            let p = template
                .render(&template::normalize_messages(&msgs), None, None, true)
                .map_err(|e| e.to_string())?;
            tok.encode(&p, true)
        } else {
            serde_json::from_value(v["ids"].clone()).map_err(|e| e.to_string())?
        };
        if ids.is_empty() {
            return Err("empty request".into());
        }
        seq.append(&mut ids);
        let prompt = seq.len();
        let number = |k: &str| {
            v.get(k)
                .map(|x| x.as_u64().ok_or("invalid unsigned integer"))
                .transpose()
        };
        let max = number("max_tokens")?.unwrap_or(1);
        if max == 0 || max > (ctx + 1).saturating_sub(prompt) as u64 {
            return Err("request exceeds context or zero output".into());
        }
        let cancel = number("cancel_ms")?;
        let mut generated = vec![];
        let mut first = None;
        let mut last = 0;
        for i in 0..max {
            let result = session.advance(
                &seq,
                warm || i != 0,
                matches!(mode.as_str(), "pipeline" | "handoff"),
                || cancel.is_some_and(|x| begin.elapsed().as_millis() >= u128::from(x)),
            );
            let elapsed = begin.elapsed().as_nanos() as u64;
            last = elapsed;
            if first.is_none() {
                first = Some(elapsed);
            }
            for t in session.trace() {
                if !t.decode || audit {
                    eprintln!(
                        "trace epoch={} rank={} pos={} n={} decode={} begin={} submit={} fence={} end={} bytes={} hash={:?}",
                        t.epoch,
                        t.rank,
                        t.pos,
                        t.n,
                        t.decode,
                        t.begin,
                        t.submit,
                        t.fence,
                        t.end,
                        t.bytes,
                        t.hash
                    );
                }
            }
            if matches!(&result,Err(e) if e=="cancelled") {
                seq.clear();
                generated.clear();
                first = None;
                break;
            }
            let token = result?;
            generated.push(token);
            seq.push(token);
            if stop.contains(&token) {
                break;
            }
        }
        let elapsed = begin.elapsed().as_nanos() as u64;
        let committed = session.committed();
        if park && committed != 0 {
            session.park()?;
            parked = Some(std::mem::take(&mut seq));
        }
        println!(
            "{}",
            json!({"prompt":prompt,"committed":committed,"ids":generated,"text":String::from_utf8_lossy(&tok.decode(&generated)),"first_ns":first,"last_ns":last,"wall_ns":elapsed,"cancelled":committed==0,"warm":warm})
        );
    }
    Ok(())
}
