#[cfg(feature = "multi-gpu")]
mod multi;
mod options;
use options::Flags;
mod report;
use std::sync::atomic::Ordering;
mod settings;
use crate::{args, profile};

use crate::api::{App, router};
use crate::engine_worker;
use std::sync::{Arc, atomic::AtomicBool};

pub fn die(msg: String) -> ! {
    eprintln!("crimson-server: {msg}");
    std::process::exit(2)
}

/// Shared CLI bootstrap. As in the standalone server, invalid options
/// terminate the command. No listener is created here.
pub fn start(a: Vec<String>) -> Option<(String, axum::Router, std::thread::JoinHandle<()>)> {
    start_native(a, None)
}

/// The optional directory comes from the leased local session, never a request.
pub fn start_native(
    a: Vec<String>,
    checkpoint: Option<(std::path::PathBuf, std::fs::File)>,
) -> Option<(String, axum::Router, std::thread::JoinHandle<()>)> {
    start_interruptible(a, checkpoint, Arc::default())
}

fn serving(a: &[String]) -> bool {
    match args::check(a).unwrap_or_else(|e| die(e)) {
        args::Early::Help => {
            print!("{}", args::USAGE);
            return false;
        }
        args::Early::Version => {
            println!("crimson-server {}", env!("ENGINE_VERSION"));
            return false;
        }
        args::Early::ListDevices => {
            let all = gpu::devices().unwrap_or_else(|e| die(e.to_string()));
            all.iter().for_each(|d| println!("{d}"));
            return false;
        }
        args::Early::Serve => {}
    }

    true
}
pub fn start_interruptible(
    a: Vec<String>,
    checkpoint: Option<(std::path::PathBuf, std::fs::File)>,
    shutdown: Arc<AtomicBool>,
) -> Option<(String, axum::Router, std::thread::JoinHandle<()>)> {
    let (addr, app, worker) = start_app(a, checkpoint, shutdown)?;
    Some((addr, router(app), worker))
}

#[cfg(feature = "probe4")]
pub fn start_probe_lab(a: Vec<String>) -> Option<(Arc<App>, std::thread::JoinHandle<()>)> {
    let (_, mut app, worker) = start_app(a, None, Arc::default())?;
    if app.private_scores() {
        let config = &mut Arc::get_mut(&mut app)?.config;
        for cap in ["private_group", "raw_pair"] {
            config["capabilities"][cap] = serde_json::json!(true);
        }
    }
    Some((app, worker))
}

fn start_app(
    a: Vec<String>,
    checkpoint: Option<(std::path::PathBuf, std::fs::File)>,
    shutdown: Arc<AtomicBool>,
) -> Option<(String, Arc<App>, std::thread::JoinHandle<()>)> {
    if !serving(&a) || shutdown.load(Ordering::Acquire) {
        return None;
    }
    args::check_prefill_chunk().unwrap_or_else(|e| die(e));
    let flags = Flags(&a);
    let arg = |k: &str| flags.arg(k);
    let flag = |k: &str| flags.flag(k);
    let addr = flags.address();
    #[cfg(feature = "multi-gpu")]
    let split = multi::parse(&flags, checkpoint.is_some()).unwrap_or_else(|e| die(e));
    let (w, mut opt, mtp) = profile::select(
        arg("--model"),
        arg("--ngram"),
        arg("--spec").and_then(|v| v.parse::<usize>().ok()) != Some(0),
    )
    .unwrap_or_else(|e| die(e));
    if let Some(d) = arg("--device") {
        gpu::select_device(&d);
    }
    let ctx_class = flags.cache(&mut opt);
    if opt.seqs > 2 && checkpoint.is_some() {
        die("--experimental-seqs cannot restore a native checkpoint".into());
    }
    if ctx_class > 262144 && ctx_class as usize > w.cfg.context_train {
        die(format!(
            "--ctx {ctx_class} exceeds the model's trained context of {}",
            w.cfg.context_train
        ));
    }
    engine_worker::placement::configure(&mut opt, arg, flag).unwrap_or_else(|e| die(e));
    let spec = flags.speculation(&mut opt);
    opt.shutdown = shutdown.clone();
    let resident = flags.resources(&mut opt);
    if shutdown.load(Ordering::Acquire) {
        return None;
    }
    let vision = flags.images(&mut opt);
    // Keep --print-plan's structured refusal. A lazy server must surface the
    // same configuration error before accepting its first HTTP request.
    if !flag("--print-plan") {
        engine::decode::Decoder::check_sweep_layout(
            opt.ctx,
            opt.hot,
            opt.kv_q8,
            opt.seqs,
            opt.vision.is_some(),
        )
        .unwrap_or_else(|e| die(e.to_string()));
    }
    if shutdown.load(Ordering::Acquire) {
        return None;
    }
    let (tx, rx) = std::sync::mpsc::channel();
    let loaded = Arc::new(AtomicBool::new(false));
    let mut app =
        App::new(&w.model, opt.ctx as usize, tx, loaded.clone()).unwrap_or_else(|e| die(e));
    flags.tokenizer(&mut opt, &mut app, &spec);
    flags.sampling(&mut app);
    #[cfg(feature = "multi-gpu")]
    let split = split.map(|config| {
        let mut cfg = config.resolve(&w, &opt).unwrap_or_else(|e| die(e));
        if let Some(speeds) = &cfg.speeds
            && (!flag("--print-config") || flag("--print-plan"))
        {
            cfg.plan.fit(&w, speeds).unwrap_or_else(|e| die(e));
        }
        cfg
    });
    let (n, shortlist) = (spec.n, spec.shortlist);
    app.vision = vision;
    let special = app.tok.special_ids();
    if flag("--disk-cache") {
        match engine_worker::disk::unsupported(&opt, checkpoint.is_some()) {
            Some(reason) => eprintln!("engine: disk cache: off, {reason}"),
            None => opt.disk_requested = true,
        }
    }
    #[cfg(feature = "multi-gpu")]
    if let Some(config) = &split
        && flag("--print-plan")
    {
        config.probe(&w).unwrap_or_else(|e| die(e));
        return None;
    }
    if flag("--print-plan") {
        engine_worker::placement::print(&w, &opt, &special, arg("--heap-snapshot"))
            .unwrap_or_else(|e| die(e));
        return None;
    }
    app.placement = opt.placement.report.clone();
    let effective = if opt.shortlist == 0 {
        0
    } else {
        engine::decode::Decoder::shortlist_static_len(
            &engine::spec::shortlist_ids(&special, opt.shortlist),
            engine::spec::SHORTLIST_RING,
        )
        .unwrap_or_else(|e| die(format!("--shortlist {shortlist} failed validation. {e}")))
    };
    if effective != opt.shortlist {
        eprintln!("crimson-server: --shortlist {shortlist} uses {effective} static tokens");
    }
    let persist = checkpoint.is_some() && engine_worker::snapshot::supported(&opt);
    let report = report::Resolved {
        n,
        ctx_class,
        resident,
        effective,
        mtp,
    };
    #[cfg(feature = "multi-gpu")]
    if let Some(config) = &split {
        app.config["parallel"] = config.describe();
        app.config["parallel"]["preview"] = serde_json::json!(flag("--print-config"));
    }
    if !report.configure(&flags, &addr, &w, &opt, &mut app) {
        return None;
    }
    if shutdown.load(Ordering::Acquire) {
        return None;
    }
    if let Some((dir, lease)) = checkpoint {
        if persist {
            match engine_worker::snapshot::Snapshot::new(dir, lease, &app.config, &w) {
                Ok(snapshot) => opt.snapshot = Some(snapshot),
                Err(e) => eprintln!("engine: cannot identify checkpoint build: {e}"),
            }
        }
        app.config["native_checkpoint"] = serde_json::json!(opt.snapshot.is_some());
    }
    opt.disk = flags.disk(&opt, &w);
    opt.disk_requested = opt.disk.is_some();
    if flag("--disk-cache") {
        app.config["disk_cache_enabled"] = serde_json::json!(opt.disk_requested);
    }
    if shutdown.load(Ordering::Acquire) {
        return None;
    }
    #[cfg(feature = "multi-gpu")]
    if let Some(config) = split {
        config.probe(&w).unwrap_or_else(|e| die(e));
        let stopped = app.stopped.clone();
        let eog = app.eog.clone();
        let worker = std::thread::Builder::new()
            .name("parallel-engine".into())
            .spawn(move || engine_worker::multi::run(rx, w, config, eog, opt, loaded, stopped))
            .unwrap_or_else(|e| die(format!("cannot start multi-GPU worker: {e}")));
        return Some((addr, Arc::new(app), worker));
    }
    gpu::validate_device().unwrap_or_else(|e| die(e.to_string()));
    let stopped = app.stopped.clone();
    let eog = app.eog.clone();
    opt.turn_start = app.tok.token_id("<|im_start|>");
    opt.system_role = match app.tok.encode("system", false)[..] {
        [id] => Some(id),
        _ => None,
    };
    let worker = std::thread::Builder::new()
        .name("engine".into())
        .spawn(move || engine_worker::run(rx, w, eog, special, opt, loaded, stopped))
        .unwrap_or_else(|e| die(format!("cannot start engine worker: {e}")));

    Some((addr, Arc::new(app), worker))
}

#[test]
fn cancelled_before_model_lookup() {
    assert!(
        start_interruptible(
            vec!["--model".into(), "missing".into()],
            None,
            Arc::new(AtomicBool::new(true))
        )
        .is_none()
    );
}

#[cfg(feature = "disk-validation")]
mod replay;
#[cfg(feature = "disk-validation")]
pub use replay::replay_plans;
