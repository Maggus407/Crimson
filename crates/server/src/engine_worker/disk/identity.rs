//! Two stages. Immutable mapping hashes belong to the process. A compatibility key
//! belongs to one successful allocation, including any fallback of the verifier.
use super::*;
use engine::{decode, spec::Depth, weights::DeviceWeights};
use gpu::Gpu;

pub(super) struct Fields(Sha256);
impl Fields {
    pub fn new(domain: &[u8]) -> Self {
        let mut f = Self(Sha256::new().chain_update(b"Crimson\0disk\x03"));
        f.bytes(domain);
        f
    }
    pub fn bytes(&mut self, bytes: &[u8]) {
        self.num(bytes.len() as u64);
        self.0.update(bytes);
    }
    pub fn num(&mut self, n: u64) {
        self.0.update(n.to_le_bytes());
    }
    fn depth(&mut self, d: Depth) {
        self.num(d.drafts() as u64);
        let margins = d.margins().unwrap_or_default();
        self.num(margins.len() as u64);
        for m in margins {
            self.num(m.to_bits().into());
        }
    }
    pub fn key(self) -> Key {
        self.0.finalize().into()
    }
}

fn from_hex(v: &Value) -> Option<Key> {
    let s = v.as_str()?;
    if s.len() != 64 || !s.is_ascii() {
        return None;
    }
    let mut key = [0; 32];
    for (i, d) in key.iter_mut().enumerate() {
        *d = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).ok()?
    }
    Some(key)
}

/// profile::ngram computed these in this process on these exact mappings, if requested.
/// They never come from CLI or persistent metadata. GGUF contains tokenizer, template,
/// architecture and positional parameters. Shaders are linked into the executable.
pub(super) fn shard(bytes: &[u8]) -> Key {
    Sha256::digest(bytes).into()
}

pub(super) fn model(w: &model::Weights, config: &Value) -> io::Result<Key> {
    let mut h = Fields::new(b"mapped");
    h.num(w.model.files.len() as u64);
    let active = w.ple_table.t.shard;
    for (i, f) in w.model.files.iter().enumerate() {
        let known = if i == 0 {
            from_hex(&config["ngram"]["primary_sha256"])
        } else if i == active {
            from_hex(&config["ngram"]["file_sha256"])
        } else {
            None
        };
        h.num(f.mmap.len() as u64);
        h.bytes(&known.unwrap_or_else(|| shard(&f.mmap[..])));
    }
    h.num(active as u64);
    h.num(w.ngram.offset);
    h.num(w.ngram.bytes);
    h.bytes(w.ngram.format.name().as_bytes());
    let mut binary = Sha256::new();
    use io::Read;
    let mut exe = File::open("/proc/self/exe")?;
    let mut buf = vec![0; 128 << 10];
    loop {
        let n = exe.read(&mut buf)?;
        if n == 0 {
            break;
        }
        binary.update(&buf[..n]);
    }
    h.bytes(&binary.finalize());
    Ok(h.key())
}

/// Keep experimental math overrides conservative. Never bind a selector, path,
/// benchmark sink, sampling seed or thread count. Layout defaults are resolved below.
fn math(h: &mut Fields) {
    const GROUPS: [&str; 11] = [
        "PF_", "MV", "ATTN_", "GDN_", "HC_", "MOE_", "MTP_", "KT_", "WIN_", "DUO_", "DECODE_",
    ];
    let mut flags: Vec<_> = std::env::vars_os()
        .filter(|(k, _)| {
            let k = k.as_encoded_bytes();
            (GROUPS.iter().any(|g| k.starts_with(g.as_bytes()))
                || matches!(
                    k,
                    b"AMD_ENGINE_NO_WMMA"
                        | b"CRIMSON_ADAPTIVE_MTP"
                        | b"CRIMSON_COPY_POLICY"
                        | b"CRIMSON_FULL_TWO"
                        | b"CRIMSON_DRAFT_BRIDGE"
                        | b"CRIMSON_KEEP_TAIL"
                ))
                && !matches!(
                    k,
                    b"PF_F16"
                        | b"PF_MAX_TOK"
                        | b"PF_BATCH_TOK"
                        | b"PF_XTX_PREFILL"
                        | b"PF_PLE_READAHEAD"
                )
        })
        .collect();
    flags.sort();
    h.num(flags.len() as u64);
    for (k, v) in flags {
        h.bytes(k.as_encoded_bytes());
        h.bytes(v.as_encoded_bytes());
    }
}

/// Same physical GPU in another ordinal is compatible. Another UUID under the
/// same marketing name is not. Deliberately keep profile emulation separate.
pub(super) fn layout(
    base: Key,
    adapter: &[u8],
    name: &str,
    dims: &[u64],
    format: &str,
    target: &str,
) -> Fields {
    let mut h = Fields::new(b"decoder");
    h.bytes(&base);
    h.bytes(adapter);
    h.bytes(name.as_bytes());
    h.bytes(target.as_bytes());
    h.bytes(format.as_bytes());
    h.num(dims.len() as u64);
    for &d in dims {
        h.num(d)
    }
    h
}

pub(super) fn runtime(
    base: Key,
    opt: &Options,
    g: &Gpu,
    dw: &DeviceWeights,
    dec: &Decoder,
    tower: Option<&crate::tower::Tower>,
) -> Option<(Key, Value)> {
    let adapter = g.cache_identity()?;
    let hot = dec.kv_hot().unwrap_or(dec.ctx);
    let slots = engine::attn::seq_slots(dec.ctx, hot, opt.seqs);
    let bulk = !gpu::window_prefill();
    let (chunk, batch) = if bulk {
        (decode::pf_max(), decode::pf_batch())
    } else {
        (0, 0)
    };
    let xtx = bulk && Decoder::xtx_prefill_for(&g.name, chunk, batch);
    let width = dec.verify_cols();
    let depth = opt.request_depth(
        false,
        opt.auto_solo && width == decode::MAX_VERIFY_COLS,
        false,
    );
    let fmt = decode::prefill_format().name();
    let state = decode::checkpoint_capacity(opt.seqs);
    #[cfg(feature = "disk-validation")]
    let target = std::env::var("CRIMSON_VALIDATION_PROFILE").unwrap_or_default();
    #[cfg(not(feature = "disk-validation"))]
    let target = String::new();
    let mut h = layout(
        base,
        &adapter,
        &g.name,
        &[
            dec.ctx.into(),
            hot.into(),
            slots.into(),
            opt.seqs as u64,
            opt.kv_q8.into(),
            state,
            dec.disk_bytes(8, 1)?,
            chunk.into(),
            batch.into(),
            xtx.into(),
            width as u64,
            dec.expert_replica_active().into(),
            opt.shortlist as u64,
            opt.vision.is_some().into(),
            opt.auto_solo.into(),
        ],
        fmt,
        &target,
    );
    h.num(gpu::paged_ple().into());
    h.depth(depth);
    h.depth(opt.depth);
    h.num(opt.suffix.is_some().into());
    if let Some(s) = opt.suffix {
        for k in s.min_k {
            h.num(k.map_or(u64::MAX, |x| x as u64))
        }
        h.num(s.marks.is_some().into());
        for v in s.marks.unwrap_or_default() {
            h.num(v.into())
        }
        h.num(s.call_depth.is_some().into());
        if let Some(d) = s.call_depth {
            h.depth(d)
        }
    }
    if let Some(v) = &opt.vision {
        let (hash, bytes) = tower?.identity?;
        h.num(v.max_tokens.into());
        h.bytes(&hash);
        h.num(bytes);
    }
    let mut tensors: Vec<_> = dw.tensors.iter().collect();
    tensors.sort_unstable_by_key(|t| &t.name);
    h.num(tensors.len() as u64);
    let mut host = 0;
    let mut placed = std::collections::BTreeMap::<usize, u64>::new();
    for t in tensors {
        h.bytes(t.name.as_bytes());
        h.num(t.heap as u64);
        h.num(t.arena as u64);
        h.num(t.offset);
        h.num(t.bytes);
        if t.heap == gpu::Heap::Host {
            host += t.bytes;
            if let Some((layer, name)) = t.name.strip_prefix("blk.").and_then(|n| n.split_once('.'))
                && matches!(
                    name,
                    "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight"
                )
            {
                *placed.entry(layer.parse().ok()?).or_default() += t.bytes;
            }
        }
    }
    math(&mut h);
    Some((
        h.key(),
        json!({
            "schema":3,"ctx":dec.ctx,"hot":hot,"kv":if opt.kv_q8 {"q8"}else{"f16"},
            "slots":slots,"checkpoint_capacity":state,"prefill":fmt,"chunk":chunk,
            "batch":batch,"xtx_prefill":xtx,"window_prefill":!bulk,"verify_cols":width,
            "mtp_depth":depth.drafts(),"stop_depth":opt.depth.drafts(),"target_profile":target,
            "host_weights_bytes":host,"vision":opt.vision.is_some(),"expert_replica":dec.expert_replica_active(),
            "cache_target":dec.host_cache_memory().budget_bytes,"host_layer_bytes":placed
        }),
    ))
}
