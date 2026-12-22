//! Batched, offline --print-plan. Does not construct a device, worker or listener.
//! One model, one F16 prefill policy and no per-case environment changes.
use super::*;
use serde_json::{Value, json};
use std::io::{BufRead, Write};

pub fn replay_plans() -> Result<(), String> {
    let (w, _, _) = profile::select(None, None, true)?;
    let ids = tokenizer::Tokenizer::from_gguf(&w.model)?.special_ids();
    let mut plans = engine::budget::Plans::replay(&w.model);
    engine::decode::set_prefill_format(engine::decode::PrefillFormat::F16);
    let mut out = std::io::stdout().lock();
    for line in std::io::stdin().lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        let row: Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
        let id = row["id"].as_str().ok_or("row requires id")?;
        let mut a: Vec<String> =
            serde_json::from_value(row["args"].clone()).map_err(|e| e.to_string())?;
        a.push("--print-plan".into());
        if args::check(&a)? != args::Early::Serve {
            return Err("unsupported replay option".into());
        }
        let f = Flags(&a);
        for (k, _) in args::options(&a) {
            if !matches!(
                k,
                "--print-plan"
                    | "--ctx"
                    | "--seqs"
                    | "--kv"
                    | "--spec"
                    | "--experimental-context"
                    | "--kv-hot"
                    | "--auto-host-experts"
                    | "--host-expert-layers"
                    | "--spill-order"
                    | "--vram-cap-mib"
                    | "--park"
                    | "--park-budget"
                    | "--host-cache-budget"
                    | "--disk-cache"
                    | "--disk-cache-gib"
                    | "--shortlist"
                    | "--confirm-context"
            ) {
                return Err(format!("unsupported replay option {k}"));
            }
        }
        let mut o = engine_worker::Options::serving();
        let ctx = f.cache(&mut o);
        if ctx > 262144 && ctx as usize > w.cfg.context_train {
            return Err("above trained context".into());
        }
        engine_worker::placement::configure(&mut o, |k| f.arg(k), |k| f.flag(k))?;
        f.speculation(&mut o);
        f.cache_limits(&mut o);
        let off = engine_worker::placement::replay(&w, &o, &ids, &row["snapshot"], &mut plans)?;
        o.disk_requested = engine_worker::disk::unsupported(&o, false).is_none();
        let on = engine_worker::placement::replay(&w, &o, &ids, &row["snapshot"], &mut plans)?;
        let result = json!({"id":id,"off":off,"on":on});
        writeln!(out, "{result}").map_err(|e| e.to_string())?;
    }
    Ok(())
}
