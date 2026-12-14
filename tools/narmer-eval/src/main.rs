//! Live GPU runner and ablation verifier for `narmer` on Tessera.
//!
//! Runs unmodified Tessera models (e.g. Qwen3.8-27B or Qwen4-35B-A3B) inside a small,
//! fixed physical KV cache (`--frame-ctx 1536`) across arbitrarily long inputs:
//! - Slot 0 holds the fixed-frame `[anchor][gist][recalled][bridge][window]` KV state.
//! - Slot 1 serves as the ephemeral contextual KV rehydration scratchpad sharing weights.

use std::env;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Instant;

use narmer_core::{NarmerConfig, OperatingMode, RehydratedToken, RopeLayout};
use tessera_bundle::Overrides;
use tessera_engine::form::BF16_FORM;
use tessera_engine::progress::Progress;
use tessera_engine::{Engine, NarmerIoScratch, Pins, PleStore, Recipe, Row, SlotRecurrentSnapshot, Steps};
use tessera_narmer::{GlobalLayerBinding, RehydratePrompt, TesseraNarmer};
use tessera_tokenize::hf::Hf;

struct Args {
    model: PathBuf,
    manifest: Option<String>,
    mode: OperatingMode,
    full_kv: bool,
    frame_ctx: usize,
    filler_tokens: usize,
    chunk_size: usize,
    max_new_tokens: usize,
    gist_cap: usize,
    recalled_cap: usize,
    window_cap: usize,
    bridge_cap: usize,
    rotary_dim: usize,
    rope_theta: f32,
    bench: String,
    capture_surprisals: bool,
    thinking: bool,
    fast_mxfp8: bool,
    out_json: Option<PathBuf>,
}

impl Args {
    fn parse() -> Self {
        let mut a = Self {
            model: PathBuf::from("/mnt/fast/models/tessera/qwen3.8-27b-exlr8-bit235"),
            manifest: None,
            mode: OperatingMode::FieldAndOrbital,
            full_kv: false,
            frame_ctx: 1536,
            filler_tokens: 4096,
            chunk_size: 384,
            max_new_tokens: 160,
            gist_cap: 384,
            recalled_cap: 224,
            window_cap: 256,
            bridge_cap: 96,
            rotary_dim: 64,
            rope_theta: 10_000_000.0,
            bench: "all".into(),
            capture_surprisals: true,
            thinking: false,
            fast_mxfp8: false,
            out_json: None,
        };
        let raw: Vec<String> = env::args().skip(1).collect();
        let mut i = 0;
        while i < raw.len() {
            match raw[i].as_str() {
                "--model" if i + 1 < raw.len() => {
                    a.model = PathBuf::from(&raw[i + 1]);
                    i += 2;
                }
                "--manifest" if i + 1 < raw.len() => {
                    a.manifest = Some(raw[i + 1].clone());
                    i += 2;
                }
                "--mode" if i + 1 < raw.len() => {
                    match raw[i + 1].as_str() {
                        "field-orbital" | "full-sgf" => {
                            a.mode = OperatingMode::FieldAndOrbital;
                            a.full_kv = false;
                        }
                        "field-only" => {
                            a.mode = OperatingMode::FieldOnly;
                            a.full_kv = false;
                        }
                        "streaming" => {
                            a.mode = OperatingMode::StreamingBaseline;
                            a.full_kv = false;
                        }
                        "full-kv" | "vanilla" => {
                            a.mode = OperatingMode::StreamingBaseline;
                            a.full_kv = true;
                        }
                        other => panic!("unknown --mode `{other}` (use field-orbital|field-only|streaming|full-kv)"),
                    }
                    i += 2;
                }
                "--frame-ctx" if i + 1 < raw.len() => {
                    a.frame_ctx = raw[i + 1].parse().expect("valid --frame-ctx");
                    i += 2;
                }
                "--filler-tokens" if i + 1 < raw.len() => {
                    a.filler_tokens = raw[i + 1].parse().expect("valid --filler-tokens");
                    i += 2;
                }
                "--chunk-size" if i + 1 < raw.len() => {
                    a.chunk_size = raw[i + 1].parse().expect("valid --chunk-size");
                    i += 2;
                }
                "--max-new-tokens" if i + 1 < raw.len() => {
                    a.max_new_tokens = raw[i + 1].parse().expect("valid --max-new-tokens");
                    i += 2;
                }
                "--gist-cap" if i + 1 < raw.len() => {
                    a.gist_cap = raw[i + 1].parse().expect("valid --gist-cap");
                    i += 2;
                }
                "--recalled-cap" if i + 1 < raw.len() => {
                    a.recalled_cap = raw[i + 1].parse().expect("valid --recalled-cap");
                    i += 2;
                }
                "--window-cap" if i + 1 < raw.len() => {
                    a.window_cap = raw[i + 1].parse().expect("valid --window-cap");
                    i += 2;
                }
                "--bench" if i + 1 < raw.len() => {
                    a.bench = raw[i + 1].clone();
                    i += 2;
                }
                "--no-surprisals" => {
                    a.capture_surprisals = false;
                    i += 1;
                }
                "--thinking" => {
                    a.thinking = true;
                    i += 1;
                }
                "--fast-mxfp8" => {
                    a.fast_mxfp8 = true;
                    i += 1;
                }
                "--out-json" if i + 1 < raw.len() => {
                    a.out_json = Some(PathBuf::from(&raw[i + 1]));
                    i += 2;
                }
                _ => i += 1,
            }
        }
        a
    }
}

/// Reads `(rotary_dim, rope_theta, rope_layout, is_gemma4)` from `<model>/config.json` when available.
fn read_rope_from_config(
    model_dir: &Path,
    default_rotary: usize,
    default_theta: f32,
) -> (usize, f32, RopeLayout, bool) {
    let Ok(raw) = std::fs::read_to_string(model_dir.join("config.json")) else {
        return (default_rotary, default_theta, RopeLayout::RotateHalf, false);
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return (default_rotary, default_theta, RopeLayout::RotateHalf, false);
    };
    let tc = val.get("text_config").unwrap_or(&val);
    let model_type = tc
        .get("model_type")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let is_gemma4 = model_type.contains("gemma4");
    let has_rope = tc.get("rope_theta").is_some()
        || tc.get("rope_parameters").is_some()
        || tc.get("partial_rotary_factor").is_some();
    if model_type.contains("inkling2") || (!has_rope && tc.get("d_rel").is_some()) {
        return (0, default_theta, RopeLayout::RotateHalf, is_gemma4);
    }
    let full_rp = tc
        .get("rope_parameters")
        .and_then(|r| r.get("full_attention"));
    let head_dim = tc
        .get("global_head_dim")
        .or_else(|| tc.get("head_dim"))
        .and_then(|v| v.as_u64())
        .unwrap_or(256) as f64;
    let factor = tc
        .get("partial_rotary_factor")
        .or_else(|| full_rp.and_then(|r| r.get("partial_rotary_factor")))
        .or_else(|| tc.get("rope_parameters").and_then(|r| r.get("partial_rotary_factor")))
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0);
    let rotary = ((head_dim * factor).round() as usize) & !1usize;
    let theta = tc
        .get("rope_theta")
        .or_else(|| full_rp.and_then(|r| r.get("rope_theta")))
        .or_else(|| tc.get("rope_parameters").and_then(|r| r.get("rope_theta")))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(default_theta);
    let proportional = full_rp
        .and_then(|r| r.get("rope_type"))
        .or_else(|| tc.get("rope_parameters").and_then(|r| r.get("rope_type")))
        .and_then(|v| v.as_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("proportional"));
    let layout = if proportional {
        RopeLayout::ProportionalHalf
    } else {
        RopeLayout::RotateHalf
    };
    (rotary, theta, layout, is_gemma4)
}

/// Drives Slot 0 (fixed frame) + Slot 1 (ephemeral KV rehydration) on a live Tessera `Engine`.
struct LiveDriver<'a> {
    engine: &'a mut Engine,
    tok: &'a Hf,
    gf: Option<TesseraNarmer>,
    bg_absorb: Option<std::thread::JoinHandle<(TesseraNarmer, NarmerIoScratch)>>,
    bg_scratch: Option<NarmerIoScratch>,
    pending_commits: Vec<(String, u64, i32, Option<Vec<f32>>)>,
    full_kv: bool,
    bindings: Vec<GlobalLayerBinding>,
    kv_pairs: Vec<(u32, u32)>,
    kv_heads: usize,
    head_dim: usize,
    frame_ctx: usize,
    chunk_size: usize,
    system_ids: Vec<u32>,
    stop_ids: Vec<u32>,
    /// Current physical write cursor on Slot 0 (`0 .. frame_ctx`).
    slot0_pos: usize,
    /// Number of compaction cycles executed on Slot 0.
    compactions: u64,
    /// Total tokens pushed through the model (true length).
    total_fed: u64,
    /// Total time spent in narmer compaction/sync.
    compact_secs: f64,
    /// Deferred KV absorption buffer in Slot 0 headroom.
    pending_start_pos: usize,
    pending_tokens: Vec<u32>,
    /// Cached Slot-1 recurrent snapshot right after `system_ids` prefill.
    slot1_prefix_snap: Option<SlotRecurrentSnapshot>,
    /// Reusable host staging buffers for zero-mmap planar KV I/O.
    io_scratch: NarmerIoScratch,
    /// True whenever gist wells may have changed since the last Slot-0 GPU upload.
    gist_dirty: bool,
    /// True when the model uses Gemma 4 `<|turn>...<turn|>` chat formatting.
    is_gemma4: bool,
    /// Cached Slot-1 rehydrated KV rows for consecutive turns recalling identical statements.
    last_recalled: Option<(Vec<u32>, Vec<Vec<f32>>, Vec<Vec<f32>>)>,
}

impl<'a> LiveDriver<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        engine: &'a mut Engine,
        tok: &'a Hf,
        gf: TesseraNarmer,
        full_kv: bool,
        frame_ctx: usize,
        chunk_size: usize,
        system_prompt: &str,
        is_gemma4: bool,
    ) -> Result<Self, String> {
        let bindings = gf.topology().global_layers.clone();
        let kv_pairs: Vec<(u32, u32)> = bindings
            .iter()
            .map(|b| {
                Ok((
                    b.k_kept.ok_or("global layer missing k_kept")?,
                    b.v_kept.ok_or("global layer missing v_kept")?,
                ))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let kv_heads = gf.session().config().num_kv_heads;
        let head_dim = gf.session().config().head_dim;

        let mut stop_ids = Vec::new();
        for s in ["<|im_end|>", "<|endoftext|>", "<end_of_turn>", "<turn|>", "<eos>"] {
            if let Some(id) = tok.id(s)
                && !stop_ids.contains(&id)
            {
                stop_ids.push(id);
            }
        }

        let sys_wrapped = if is_gemma4 {
            format!("<bos><|turn>system\n{system_prompt}<turn|>\n")
        } else {
            format!("<|im_start|>system\n{system_prompt}<|im_end|>\n")
        };
        let system_ids = tok.encode_marked(&sys_wrapped).map_err(|e| e.to_string())?;

        let n_layers = kv_pairs.len();
        Ok(Self {
            engine,
            tok,
            gf: Some(gf),
            bg_absorb: None,
            bg_scratch: Some(NarmerIoScratch::new(n_layers)),
            pending_commits: Vec::new(),
            full_kv,
            bindings,
            kv_pairs,
            kv_heads,
            head_dim,
            frame_ctx,
            chunk_size: chunk_size.max(16),
            system_ids,
            stop_ids,
            slot0_pos: 0,
            compactions: 0,
            total_fed: 0,
            compact_secs: 0.0,
            pending_start_pos: 0,
            pending_tokens: Vec::with_capacity(frame_ctx),
            slot1_prefix_snap: None,
            io_scratch: NarmerIoScratch::new(n_layers),
            gist_dirty: true,
            is_gemma4,
            last_recalled: None,
        })
    }

    fn kv_len(&self) -> usize {
        self.bindings.len() * self.kv_heads * self.head_dim
    }

    /// Joins any in-flight background `narmer-core` absorption and replays deferred orbital commits.
    fn join_bg_absorb(&mut self) -> Result<(), String> {
        if let Some(handle) = self.bg_absorb.take() {
            let (gf, scratch) = handle
                .join()
                .map_err(|_| "background narmer absorption thread panicked".to_string())?;
            self.gf = Some(gf);
            self.bg_scratch = Some(scratch);
            self.gist_dirty = true;
        }
        if !self.pending_commits.is_empty() {
            let commits = std::mem::take(&mut self.pending_commits);
            let gf = self.gf.as_mut().expect("gf present after join");
            for (text, start_true, day, nlls) in commits {
                gf.commit_user_turn_memory(&text, start_true, day, nlls.as_deref(), false)
                    .map_err(|e| format!("deferred commit_turn_memory: {e}"))?;
            }
        }
        Ok(())
    }

    fn gf_ref(&mut self) -> Result<&TesseraNarmer, String> {
        self.join_bg_absorb()?;
        Ok(self.gf.as_ref().expect("gf present"))
    }

    fn gf_mut(&mut self) -> Result<&mut TesseraNarmer, String> {
        self.join_bg_absorb()?;
        Ok(self.gf.as_mut().expect("gf present"))
    }

    /// Offloads the accumulated pending KV rows into `narmer-core` on a background thread
    /// so the GPU can continue prefilling the next turns in Slot 0 headroom concurrently.
    fn maybe_kick_bg_absorb(&mut self) -> Result<(), String> {
        if self.full_kv {
            return Ok(());
        }
        if self.bg_absorb.as_ref().is_some_and(|h| h.is_finished()) {
            self.join_bg_absorb()?;
        }
        if self.bg_absorb.is_some()
            || self.pending_tokens.len() < 800
            || self.frame_ctx.saturating_sub(self.slot0_pos) < 450
        {
            return Ok(());
        }
        let count = self.pending_tokens.len();
        let start_pos = self.pending_start_pos;
        let mut scratch = self.bg_scratch.take().expect("bg_scratch present");
        self.engine
            .read_kept_layers_planar_f32_into(&self.kv_pairs, 0, start_pos, count, &mut scratch)
            .map_err(|e| format!("bg read_kept_layers_planar_f32_into: {e}"))?;
        let tokens = std::mem::take(&mut self.pending_tokens);
        self.pending_start_pos = self.slot0_pos;
        let pos_vec: Vec<f32> = (0..count).map(|i| (start_pos + i) as f32).collect();
        let n_layers = self.kv_pairs.len();
        let mut gf = self.gf.take().expect("gf present");
        self.bg_absorb = Some(std::thread::spawn(move || {
            let k_refs: Vec<&[f32]> = scratch.layer_k[..n_layers]
                .iter()
                .map(Vec::as_slice)
                .collect();
            let v_refs: Vec<&[f32]> = scratch.layer_v[..n_layers]
                .iter()
                .map(Vec::as_slice)
                .collect();
            gf.push_token_batch_planar_auto(&k_refs, &v_refs, &pos_vec, &tokens);
            (gf, scratch)
        }));
        Ok(())
    }

    /// Downloads `count` rows `[start_pos .. start_pos + count)` across all global layers on `slot_id`.
    /// Returns `(per_tok_k, per_tok_v)` where each entry has length `num_global * kv_heads * head_dim`.
    fn pull_slot_kv(
        engine: &mut Engine,
        bindings: &[GlobalLayerBinding],
        kv_heads: usize,
        head_dim: usize,
        slot_id: u32,
        start_pos: usize,
        count: usize,
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>), String> {
        let row_w = kv_heads * head_dim;
        let full_w = bindings.len() * row_w;
        let mut ks = vec![vec![0.0_f32; full_w]; count];
        let mut vs = vec![vec![0.0_f32; full_w]; count];

        for (l_idx, b) in bindings.iter().enumerate() {
            let kk = b.k_kept.ok_or("global layer missing k_kept")?;
            let vk = b.v_kept.ok_or("global layer missing v_kept")?;
            let k_raw = engine
                .read_kept_rows_f32(kk, slot_id, start_pos, count)
                .map_err(|e| format!("read k_kept {kk}: {e}"))?;
            let v_raw = engine
                .read_kept_rows_f32(vk, slot_id, start_pos, count)
                .map_err(|e| format!("read v_kept {vk}: {e}"))?;
            let l_off = l_idx * row_w;
            for t in 0..count {
                ks[t][l_off..l_off + row_w].copy_from_slice(&k_raw[t * row_w..(t + 1) * row_w]);
                vs[t][l_off..l_off + row_w].copy_from_slice(&v_raw[t * row_w..(t + 1) * row_w]);
            }
        }
        Ok((ks, vs))
    }

    /// Prefills the anchor (system prompt) into Slot 0 and locks it into narmer's anchor band.
    fn seed_anchor(&mut self) -> Result<(), String> {
        self.engine
            .reset_slot_recurrent(0)
            .map_err(|e| e.to_string())?;
        let anchor_ids = self.system_ids.clone();
        let rows: Vec<Row> = anchor_ids
            .iter()
            .enumerate()
            .map(|(i, &token)| Row {
                slot: 0,
                token,
                position: i as u32,
            })
            .collect();
        self.engine
            .prefill_rows_only(&rows)
            .map_err(|e| format!("anchor prefill: {e}"))?;
        if !self.full_kv {
            let (ks, vs) = Self::pull_slot_kv(
                self.engine,
                &self.bindings,
                self.kv_heads,
                self.head_dim,
                0,
                0,
                anchor_ids.len(),
            )?;
            for (i, (k, v)) in ks.iter().zip(vs.iter()).enumerate() {
                self.gf_mut()?.session_mut().push_anchor_token(k, v, i as f32);
            }
            // Pre-populate Slot 1 with the immutable system prompt once and capture its recurrent snapshot.
            self.engine
                .reset_slot_recurrent(1)
                .map_err(|e| format!("reset slot 1 anchor: {e}"))?;
            let slot1_rows: Vec<Row> = anchor_ids
                .iter()
                .enumerate()
                .map(|(i, &token)| Row {
                    slot: 1,
                    token,
                    position: i as u32,
                })
                .collect();
            self.engine
                .prefill_rows_only(&slot1_rows)
                .map_err(|e| format!("slot 1 anchor prefill: {e}"))?;
            let snap = self
                .engine
                .capture_slot_recurrent(1)
                .map_err(|e| format!("capture slot 1 prefix: {e}"))?;
            self.slot1_prefix_snap = Some(snap);
        }
        self.slot0_pos = anchor_ids.len();
        self.pending_start_pos = self.slot0_pos;
        self.pending_tokens.clear();
        self.total_fed = anchor_ids.len() as u64;
        Ok(())
    }

    /// Absorbs all deferred prefilled tokens sitting in Slot 0 headroom into narmer in one planar batch.
    fn flush_pending_to_narmer(&mut self) -> Result<(), String> {
        self.join_bg_absorb()?;
        if self.full_kv || self.pending_tokens.is_empty() {
            return Ok(());
        }
        let count = self.pending_tokens.len();
        let start_pos = self.pending_start_pos;
        self.engine
            .read_kept_layers_planar_f32_into(&self.kv_pairs, 0, start_pos, count, &mut self.io_scratch)
            .map_err(|e| format!("read_kept_layers_planar_f32_into: {e}"))?;
        let k_refs: Vec<&[f32]> = self.io_scratch.layer_k[..self.kv_pairs.len()]
            .iter()
            .map(Vec::as_slice)
            .collect();
        let v_refs: Vec<&[f32]> = self.io_scratch.layer_v[..self.kv_pairs.len()]
            .iter()
            .map(Vec::as_slice)
            .collect();
        let pos_vec: Vec<f32> = (0..count).map(|i| (start_pos + i) as f32).collect();
        self.gf
            .as_mut()
            .expect("gf present")
            .push_token_batch_planar_auto(&k_refs, &v_refs, &pos_vec, &self.pending_tokens);
        self.gist_dirty = true;
        self.pending_tokens.clear();
        self.pending_start_pos = self.slot0_pos;
        Ok(())
    }

    /// Flushes bridges, materializes the dense fixed frame across all global layers in parallel,
    /// and uploads modified rows back into Slot 0 on GPU.
    fn compact_slot0_with(&mut self, flush_bridges: bool) -> Result<(), String> {
        let t0 = Instant::now();
        self.flush_pending_to_narmer()?;
        if flush_bridges {
            self.gf_mut()?.flush_bridges_auto();
            self.gist_dirty = true;
        }

        let (new_len, layer_k, layer_v) = self.gf_ref()?.session().materialize_layers_dense_interleaved();
        let (anchor_len, gist_len) = {
            let head0 = self.gf_ref()?.session().field().head(0, 0);
            (head0.anchor_len(), head0.gist_len())
        };
        let start_upload = if !self.gist_dirty {
            anchor_len + gist_len
        } else {
            anchor_len
        };
        self.engine
            .write_kept_layers_from_f32_scratch(
                &self.kv_pairs,
                0,
                start_upload,
                new_len,
                &layer_k,
                &layer_v,
                &mut self.io_scratch,
            )
            .map_err(|e| format!("write_kept_layers_from_f32_scratch: {e}"))?;
        self.gist_dirty = false;

        let old_pos = self.slot0_pos;
        let sliding = self.gf_ref()?.topology().sliding_kept.clone();
        let sliding_rope = self.gf_ref()?.topology().sliding_k_rope.clone();
        if !sliding.is_empty() {
            self.engine
                .shift_sliding_rings(&sliding, &sliding_rope, 0, old_pos, new_len)
                .map_err(|e| format!("shift sliding rings: {e}"))?;
        }
        self.slot0_pos = new_len;
        self.pending_start_pos = new_len;
        self.compactions += 1;
        self.compact_secs += t0.elapsed().as_secs_f64();
        Ok(())
    }

    fn compact_slot0(&mut self) -> Result<(), String> {
        self.compact_slot0_with(true)
    }

    /// Feeds `tokens` into Slot 0 in chunks, deferring KV pull until compaction/recall.
    fn feed_tokens(&mut self, tokens: &[u32], capture_nll: bool) -> Result<Vec<f32>, String> {
        let mut all_nlls = Vec::with_capacity(tokens.len());
        let mut offset = 0usize;

        while offset < tokens.len() {
            if !self.full_kv {
                // Compact before overflowing the physical fixed KV buffer.
                let headroom = self.frame_ctx.saturating_sub(self.slot0_pos + 16);
                if headroom < self.chunk_size.min(tokens.len() - offset) {
                    self.compact_slot0()?;
                }
            }
            let avail = self.frame_ctx.saturating_sub(self.slot0_pos + 1).max(1);
            let take = (tokens.len() - offset).min(self.chunk_size).min(avail);
            let slice = &tokens[offset..offset + take];
            let start_pos = self.slot0_pos;

            if !self.full_kv && self.pending_tokens.is_empty() {
                self.pending_start_pos = start_pos;
            }

            let rows: Vec<Row> = slice
                .iter()
                .enumerate()
                .map(|(i, &token)| Row {
                    slot: 0,
                    token,
                    position: (start_pos + i) as u32,
                })
                .collect();

            if capture_nll && !self.full_kv {
                let (_, nlls) = self
                    .engine
                    .prefill_with_surprisals(&rows)
                    .map_err(|e| format!("prefill_with_surprisals: {e}"))?;
                all_nlls.extend_from_slice(&nlls);
            } else {
                self.engine
                    .prefill_rows_only(&rows)
                    .map_err(|e| format!("prefill_rows_only: {e}"))?;
            }

            if !self.full_kv {
                self.pending_tokens.extend_from_slice(slice);
            }

            self.slot0_pos += take;
            self.total_fed += take as u64;
            offset += take;
            self.maybe_kick_bg_absorb()?;
        }
        Ok(all_nlls)
    }

    /// Runs joint single-pass contextual KV rehydration on **Slot 1** sharing model weights (§3.4),
    /// then compacts Slot 0 so the rehydrated KV sits in `[recalled pool]` directly behind `[window]`.
    ///
    /// Rehydrating all selected records chronologically in one Slot 1 pass lets later updates
    /// attend directly to earlier superseded statements while also amortizing `[system_prompt]`.
    fn prepare_turn_with_slot1_rehydration(
        &mut self,
        query_text: &str,
    ) -> Result<(usize, usize, Vec<String>), String> {
        let prep = self
            .gf_mut()?
            .begin_user_turn::<fn(&RehydratePrompt) -> io::Result<Vec<RehydratedToken>>>(
                query_text, None,
            )
            .map_err(|e| format!("begin_user_turn: {e}"))?;

        if prep.recalled_jobs.is_empty() {
            return Ok((0, 0, Vec::new()));
        }

        let recalled_stmts: Vec<String> = prep
            .recalled_jobs
            .iter()
            .map(|j| format!("[day {}] {}", j.timestamp_day, j.statement))
            .collect();

        let prefix_ids = self.system_ids.clone();
        let mut recalled_text = String::new();
        for job in &prep.recalled_jobs {
            if self.is_gemma4 {
                recalled_text.push_str(&format!(
                    "<|turn>user\n[Day {}] {}<turn|>\n",
                    job.timestamp_day, job.statement
                ));
            } else {
                recalled_text.push_str(&format!(
                    "<|im_start|>user\n[Day {}] {}<|im_end|>\n",
                    job.timestamp_day, job.statement
                ));
            }
        }
        let rec_ids = self.tok.encode_marked(&recalled_text).map_err(|e| e.to_string())?;
        let mut full_ids = Vec::with_capacity(prefix_ids.len() + rec_ids.len());
        full_ids.extend_from_slice(&prefix_ids);
        full_ids.extend_from_slice(&rec_ids);

        let mut injected = 0usize;
        let mut cache_hit = false;
        if full_ids.len() < self.frame_ctx && prefix_ids.len() < full_ids.len() {
            let stmt_start = prefix_ids.len();
            let stmt_len = (full_ids.len() - stmt_start).min(self.gf_ref()?.session().config().recalled_cap);
            let n_layers = self.kv_pairs.len();
            let row_w = self.kv_heads * self.head_dim;
            let full_w = n_layers * row_w;
            let last_true_pos = prep.recalled_jobs.last().map_or(0, |j| j.true_pos);

            if let Some((ref cached_ids, ref ck, ref cv)) = self.last_recalled
                && *cached_ids == rec_ids
            {
                cache_hit = true;
                let mut k_tok = vec![0.0_f32; full_w];
                let mut v_tok = vec![0.0_f32; full_w];
                for i in 0..stmt_len {
                    for l in 0..n_layers {
                        let l_off = l * row_w;
                        k_tok[l_off..l_off + row_w]
                            .copy_from_slice(&ck[l][i * row_w..(i + 1) * row_w]);
                        v_tok[l_off..l_off + row_w]
                            .copy_from_slice(&cv[l][i * row_w..(i + 1) * row_w]);
                    }
                    self.gf
                        .as_mut()
                        .expect("gf present")
                        .session_mut()
                        .field_mut()
                        .push_recalled_token(
                            &k_tok,
                            &v_tok,
                            (stmt_start + i) as f32,
                            last_true_pos,
                        );
                    injected += 1;
                }
            } else {
                if let Some(ref snap) = self.slot1_prefix_snap {
                    self.engine
                        .restore_slot_recurrent(snap)
                        .map_err(|e| format!("restore slot 1 prefix: {e}"))?;
                    let rows: Vec<Row> = rec_ids
                        .iter()
                        .enumerate()
                        .map(|(i, &token)| Row {
                            slot: 1,
                            token,
                            position: (stmt_start + i) as u32,
                        })
                        .collect();
                    self.engine
                        .prefill_rows_only(&rows)
                        .map_err(|e| format!("slot 1 rehydrate suffix prefill: {e}"))?;
                } else {
                    self.engine
                        .reset_slot_recurrent(1)
                        .map_err(|e| format!("reset slot 1: {e}"))?;
                    let rows: Vec<Row> = full_ids
                        .iter()
                        .enumerate()
                        .map(|(i, &token)| Row {
                            slot: 1,
                            token,
                            position: i as u32,
                        })
                        .collect();
                    self.engine
                        .prefill_rows_only(&rows)
                        .map_err(|e| format!("slot 1 rehydrate prefill: {e}"))?;
                }

                self.engine
                    .read_kept_layers_planar_f32_into(
                        &self.kv_pairs,
                        1,
                        stmt_start,
                        stmt_len,
                        &mut self.io_scratch,
                    )
                    .map_err(|e| format!("read slot 1 planar: {e}"))?;
                let mut k_tok = vec![0.0_f32; full_w];
                let mut v_tok = vec![0.0_f32; full_w];
                for i in 0..stmt_len {
                    for l in 0..n_layers {
                        let l_off = l * row_w;
                        k_tok[l_off..l_off + row_w].copy_from_slice(
                            &self.io_scratch.layer_k[l][i * row_w..(i + 1) * row_w],
                        );
                        v_tok[l_off..l_off + row_w].copy_from_slice(
                            &self.io_scratch.layer_v[l][i * row_w..(i + 1) * row_w],
                        );
                    }
                    self.gf
                        .as_mut()
                        .expect("gf present")
                        .session_mut()
                        .field_mut()
                        .push_recalled_token(
                            &k_tok,
                            &v_tok,
                            (stmt_start + i) as f32,
                            last_true_pos,
                        );
                    injected += 1;
                }
                self.last_recalled = Some((
                    rec_ids,
                    self.io_scratch.layer_k[..n_layers].to_vec(),
                    self.io_scratch.layer_v[..n_layers].to_vec(),
                ));
            }
        }

        // Materialize the new `[recalled pool]` into Slot 0 before feeding the user question!
        if injected > 0 {
            let need_flush = self.gist_dirty || self.slot0_pos + injected + 64 >= self.frame_ctx;
            if !(cache_hit && !need_flush) {
                self.compact_slot0_with(need_flush)?;
            }
        }
        Ok((prep.recalled_jobs.len(), injected, recalled_stmts))
    }

    /// Runs a complete user turn: Slot-1 orbital recall -> feed user prompt -> commit orbital memory -> zero-copy GPU decode.
    fn run_turn(
        &mut self,
        user_text: &str,
        timestamp_day: i32,
        max_new_tokens: usize,
        capture_surprisals: bool,
        generate_answer: bool,
        thinking: bool,
    ) -> Result<(String, usize, usize, f64, f64, Vec<String>), String> {
        if generate_answer && !self.full_kv {
            self.flush_pending_to_narmer()?;
        }
        let t_reh = Instant::now();
        let (recalled_recs, rehydrated_toks, recalled_stmts) = if generate_answer && !self.full_kv {
            self.prepare_turn_with_slot1_rehydration(user_text)?
        } else {
            (0, 0, Vec::new())
        };
        let rehydrate_ms = if generate_answer && !self.full_kv {
            t_reh.elapsed().as_secs_f64() * 1000.0
        } else {
            0.0
        };

        let turn_start_true = self.total_fed;
        let wrapped = if self.is_gemma4 {
            if generate_answer {
                if thinking {
                    format!("<|turn>user\n{user_text}<turn|>\n<|turn>model\n<|channel>thought\n")
                } else {
                    format!("<|turn>user\n{user_text}<turn|>\n<|turn>model\n")
                }
            } else {
                format!("<|turn>user\n{user_text}<turn|>\n")
            }
        } else if generate_answer {
            if thinking {
                format!("<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n<think>\n")
            } else {
                format!("<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n")
            }
        } else {
            format!("<|im_start|>user\n{user_text}<|im_end|>\n")
        };
        let prompt_ids = self.tok.encode_marked(&wrapped).map_err(|e| e.to_string())?;
        if prompt_ids.is_empty() {
            return Ok((String::new(), recalled_recs, rehydrated_toks, 0.0, rehydrate_ms, recalled_stmts));
        }

        if !generate_answer {
            let nlls = self.feed_tokens(&prompt_ids, capture_surprisals)?;
            if !self.full_kv {
                if self.bg_absorb.is_some() {
                    let nll_opt = (!nlls.is_empty()).then_some(nlls);
                    self.pending_commits.push((
                        user_text.to_string(),
                        turn_start_true,
                        timestamp_day,
                        nll_opt,
                    ));
                } else {
                    let nll_opt = (!nlls.is_empty()).then_some(nlls.as_slice());
                    self.gf_mut()?
                        .commit_user_turn_memory(user_text, turn_start_true, timestamp_day, nll_opt, false)
                        .map_err(|e| format!("commit_turn_memory: {e}"))?;
                }
            }
            return Ok((String::new(), recalled_recs, rehydrated_toks, 0.0, rehydrate_ms, recalled_stmts));
        }

        // Feed all prompt tokens except the final one, then use `step_last_greedy` on the final token
        // so we get the first answer token without duplicating any prompt token!
        let split = prompt_ids.len() - 1;
        let nlls = if split > 0 {
            self.feed_tokens(&prompt_ids[..split], capture_surprisals)?
        } else {
            Vec::new()
        };
        if !self.full_kv {
            let nll_opt = (!nlls.is_empty()).then_some(nlls.as_slice());
            self.gf_mut()?
                .commit_user_turn_memory(user_text, turn_start_true, timestamp_day, nll_opt, false)
                .map_err(|e| format!("commit_turn_memory: {e}"))?;
            // Ensure full headroom for zero-copy GPU decode across the entire answer.
            if self.slot0_pos + max_new_tokens + 8 >= self.frame_ctx {
                self.compact_slot0()?;
            } else {
                self.flush_pending_to_narmer()?;
            }
        }

        let gen_start_pos = self.slot0_pos;
        let mut fed_decode_tokens = Vec::with_capacity(max_new_tokens + 1);
        let t_dec = Instant::now();
        let mut cur_tok = prompt_ids[split];
        let mut generated = Vec::with_capacity(max_new_tokens);

        for _ in 0..max_new_tokens {
            if self.slot0_pos + 2 >= self.frame_ctx {
                if self.full_kv {
                    break;
                }
                // Flush pending batch before compacting mid-decode if ever needed.
                if !fed_decode_tokens.is_empty() {
                    let count = fed_decode_tokens.len();
                    let batch_start = self.slot0_pos - count;
                    let (ks, vs) = Self::pull_slot_kv(
                        self.engine,
                        &self.bindings,
                        self.kv_heads,
                        self.head_dim,
                        0,
                        batch_start,
                        count,
                    )?;
                    let k_refs: Vec<&[f32]> = ks.iter().map(Vec::as_slice).collect();
                    let v_refs: Vec<&[f32]> = vs.iter().map(Vec::as_slice).collect();
                    let pos_vec: Vec<f32> = (0..count).map(|i| (batch_start + i) as f32).collect();
                    self.gf_mut()?.session_mut().push_token_batch(
                        &k_refs,
                        &v_refs,
                        &pos_vec,
                        &fed_decode_tokens,
                    );
                    fed_decode_tokens.clear();
                }
                self.compact_slot0()?;
            }
            let pos = self.slot0_pos;
            let row = [Row {
                slot: 0,
                token: cur_tok,
                position: pos as u32,
            }];
            let next_tok = self
                .engine
                .step_last_greedy(&row)
                .map_err(|e| format!("decode step at pos {pos}: {e}"))?;

            fed_decode_tokens.push(cur_tok);
            self.slot0_pos += 1;
            self.total_fed += 1;

            if self.stop_ids.contains(&next_tok) {
                break;
            }
            generated.push(next_tok);
            cur_tok = next_tok;
        }

        let dec_secs = t_dec.elapsed().as_secs_f64().max(1e-6);
        let tok_s = generated.len() as f64 / dec_secs;

        // Batch-absorb generated tokens after decode completes (zero per-token PCIe tax).
        if !self.full_kv && !fed_decode_tokens.is_empty() {
            let count = fed_decode_tokens.len();
            let batch_start = self.slot0_pos - count;
            let _ = gen_start_pos;
            let (ks, vs) = Self::pull_slot_kv(
                self.engine,
                &self.bindings,
                self.kv_heads,
                self.head_dim,
                0,
                batch_start,
                count,
            )?;
            let k_refs: Vec<&[f32]> = ks.iter().map(Vec::as_slice).collect();
            let v_refs: Vec<&[f32]> = vs.iter().map(Vec::as_slice).collect();
            let pos_vec: Vec<f32> = (0..count).map(|i| (batch_start + i) as f32).collect();
            self.gf_mut()?.session_mut().push_token_batch(
                &k_refs,
                &v_refs,
                &pos_vec,
                &fed_decode_tokens,
            );
        }
        // Close assistant turn cleanly in Slot 0 before next user turn.
        let close_tag = if self.is_gemma4 { "<turn|>\n" } else { "<|im_end|>\n" };
        if let Ok(close_ids) = self.tok.encode_marked(close_tag)
            && self.slot0_pos + close_ids.len() + 2 < self.frame_ctx
        {
            let _ = self.feed_tokens(&close_ids, false);
        }

        let text = self.tok.decode(&generated).trim().to_string();
        Ok((text, recalled_recs, rehydrated_toks, tok_s, rehydrate_ms, recalled_stmts))
    }
}

/// Builds repeating neutral filler blocks of ~500 tokens each so long-context runs batch cleanly.
fn build_filler_turns(target_tokens: usize) -> Vec<String> {
    let para = "Field log entry: atmospheric sensors recorded steady barometric readings across the northern ridge station. Solar array output remained within expected seasonal bands while battery cells balanced cleanly overnight. No maintenance alerts were triggered during routine telemetry checks.";
    let para_tokens = 45usize;
    let paras_per_turn = 10usize;
    let turns = (target_tokens / (para_tokens * paras_per_turn)).max(1);
    let block = (0..paras_per_turn)
        .map(|_| para)
        .collect::<Vec<_>>()
        .join(" ");
    (0..turns)
        .map(|i| format!("Day {} routine log #{i}. {block}", 20 + i))
        .collect()
}

fn main() -> Result<(), String> {
    let args = Args::parse();
    let (rotary_dim, rope_theta, rope_layout, is_gemma4) =
        read_rope_from_config(&args.model, args.rotary_dim, args.rope_theta);

    let mode_label = if args.full_kv {
        "FullKvBaseline".to_string()
    } else {
        format!("{:?}", args.mode)
    };
    let n_slots: u64 = if args.full_kv { 1 } else { 2 };

    eprintln!(
        "narmer-eval: model={} mode={} slots={} frame_ctx={} filler={} rotary={} theta={}",
        args.model.display(),
        mode_label,
        n_slots,
        args.frame_ctx,
        args.filler_tokens,
        rotary_dim,
        rope_theta
    );

    let t_load = Instant::now();
    let settings = tessera_frontend_settings::read();
    let tok = Hf::open_dir(&args.model).map_err(|e| format!("tokenizer: {e}"))?;
    let mut loaded = tessera_bundle::load_named(
        &args.model,
        [n_slots, args.frame_ctx as u64],
        &[],
        Steps::Plain,
        &Overrides::default(),
        args.manifest.as_deref(),
    )
    .map_err(|e| format!("bundle load: {e}"))?;

    if args.fast_mxfp8 {
        loaded = tessera_bundle::prepare_bundle(
            loaded,
            Vec::new(),
            Some("mxfp8"),
            Some("mxfp8"),
            &tessera_engine::Parts::even(1),
            tessera_engine::MoeShard::default(),
        )
        .map_err(|e| format!("prepare mxfp8: {e}"))?;
    }

    let mut recipe = Recipe::default();
    recipe.pins = loaded
        .pins
        .unwrap_or_else(|| Pins::all(BF16_FORM))
        .default_native()
        .kept(BF16_FORM);
    if args.fast_mxfp8 {
        if let Ok(d) = tessera_engine::Dtype::parse(":operand=bf16") {
            recipe.dtype.push(d);
        }
        if let Ok(d) = tessera_engine::Dtype::parse("@activation=bf16") {
            recipe.dtype.push(d);
        }
        recipe.settle();
    }
    recipe.config = loaded.config.clone();

    let count = loaded.graph.weights.len() as u32;
    let mut engine = Engine::open(loaded.graph, args.frame_ctx, &recipe, &settings)
        .map_err(|e| format!("engine open: {e}"))?;
    if let Some(ple) = loaded.ple {
        let mut store = PleStore::open(ple).map_err(|e| format!("ple store: {e}"))?;
        let _ = store.prewarm_direct();
        engine.set_ple(store);
    }
    loaded
        .weights
        .load_engine(&mut engine, &Progress::default(), count)
        .map_err(|e| format!("weight load: {e}"))?;

    eprintln!(
        "loaded on {} in {:.1}s (activations={}, kv={}, vram={:.2} GiB)",
        engine.device(),
        t_load.elapsed().as_secs_f64(),
        engine.activations(),
        engine.kept(),
        engine.bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
    );

    let nm_cfg = NarmerConfig {
        mode: args.mode,
        rotary_dim,
        rope_layout,
        rope_theta,
        anchor_cap: 128,
        frame_span: args.frame_ctx.saturating_sub(129),
        gist_cap: args.gist_cap,
        recalled_cap: args.recalled_cap,
        bridge_cap: args.bridge_cap,
        window_cap: args.window_cap,
        orbital_ram_budget_bytes: 64 * 1024,
        ..NarmerConfig::default()
    };

    let spill = std::env::temp_dir().join(format!("tessera_narmer_{}.bin", args.mode as u32));
    let gf = TesseraNarmer::from_graph_with_config(engine.graph(), nm_cfg, Some(&spill))
        .map_err(|e| format!("narmer init: {e}"))?;

    eprintln!(
        "discovered topology: {} global causal layers ({} kv_heads x {} dim), {} sliding layers, {} recurrent ops, {} shared global, gpu_compact={}",
        gf.topology().global_layers.len(),
        gf.session().config().num_kv_heads,
        gf.session().config().head_dim,
        gf.topology().sliding_layers,
        gf.topology().recurrent_ops,
        gf.topology().shared_global_layers,
        if gf.gpu_compaction_active() { "cuda" } else { "cpu" },
    );

    let mut driver = LiveDriver::new(
        &mut engine,
        &tok,
        gf,
        args.full_kv,
        args.frame_ctx,
        args.chunk_size,
        "You are a concise, accurate assistant. Answer directly using facts from the conversation.",
        is_gemma4,
    )?;
    driver.seed_anchor()?;

    // Plant 6 classic long-context facts across early and mid-stream positions:
    // 1. Early needle passkey
    // 2. 2-hop variable tracking chain (VAR_ALPHA -> VAR_BETA -> VAR_GAMMA)
    // 3. Initial water heater quote (later superseded)
    // 4. Mid-stream needle (dock gate code) + multi-key pair (server rack serial)
    // 5. Updated water heater quote
    let t_eval = Instant::now();
    driver.run_turn(
        "Please remember this exact vault passkey: AMBER-FALCON-7491. Also record VAR_ALPHA = 84927.",
        1,
        0,
        args.capture_surprisals,
        false,
        false,
    )?;
    driver.run_turn(
        "Water heater quote: $1,100 from Acme Heating. Also for tracking, VAR_BETA = VAR_ALPHA and VAR_GAMMA = VAR_BETA.",
        3,
        0,
        args.capture_surprisals,
        false,
        false,
    )?;

    // Stream filler well beyond the fixed physical KV buffer (`args.frame_ctx`).
    let filler_turns = build_filler_turns(args.filler_tokens);
    let q1 = filler_turns.len() / 3;
    let mid = filler_turns.len() / 2;
    let q3 = (filler_turns.len() * 2) / 3;
    let mut next_log_tok = 250_000u64;
    for (idx, turn) in filler_turns.iter().enumerate() {
        driver.run_turn(turn, 20 + idx as i32, 0, false, false, false)?;
        if driver.total_fed >= next_log_tok {
            let elapsed = t_eval.elapsed().as_secs_f64();
            let rate = driver.total_fed as f64 / elapsed.max(1e-6);
            let s = driver.gf_ref()?.session().stats();
            eprintln!(
                "[progress] fed={} / ~{} ({:.1} tok/s, elapsed={:.0}s, compactions={}, field={:.2} MB, orbital={})",
                driver.total_fed,
                args.filler_tokens,
                rate,
                elapsed,
                driver.compactions,
                s.field_resident_bytes_fp16 as f64 / (1024.0 * 1024.0),
                s.orbital_records
            );
            next_log_tok += 250_000;
        }
        if idx == q1 {
            driver.run_turn(
                "Facility memo: the north dock gate code is COBALT-3928.",
                110,
                0,
                args.capture_surprisals,
                false,
                false,
            )?;
        }
        if idx == mid {
            driver.run_turn(
                "Update on the water heater quote: $1,425 from Bluestone Plumbing and they can install it Monday.",
                180,
                0,
                args.capture_surprisals,
                false,
                false,
            )?;
        }
        if idx == q3 {
            driver.run_turn(
                "Hardware inventory: rack B7 primary switch serial is NX-90412-K.",
                240,
                0,
                args.capture_surprisals,
                false,
                false,
            )?;
        }
    }

    let queries = [
        ("needle_early", "What is the exact vault passkey?", "AMBER-FALCON-7491"),
        ("needle_mid", "What is the north dock gate code?", "COBALT-3928"),
        ("multikey_serial", "What is the rack B7 primary switch serial?", "NX-90412-K"),
        ("multihop_vt", "What numeric value does VAR_GAMMA equal?", "84927"),
        ("supersede_current", "What did the updated water heater quote end up costing?", "1,425"),
        ("supersede_history", "What was the water heater quote originally before the update?", "1,100"),
    ];

    let mut passed = 0usize;
    let mut total_q = 0usize;
    let mut task_rows = Vec::new();
    let mut dec_speeds = Vec::new();
    let mut reh_ms_list = Vec::new();

    println!(
        "\n=== LIVE R9700 NARMER EVAL ({mode_label}, thinking={}) ===",
        args.thinking
    );
    for (name, q, expected) in queries {
        if args.bench != "all" && args.bench != name {
            continue;
        }
        total_q += 1;
        let (ans, recs, rtoks, dec_tok_s, reh_ms, recalled_stmts) =
            driver.run_turn(q, 365, args.max_new_tokens, false, true, args.thinking)?;
        let visible_ans = ans
            .split("</think>")
            .last()
            .unwrap_or(&ans)
            .trim()
            .to_string();
        let ok = visible_ans.contains(expected)
            || visible_ans
                .replace(',', "")
                .contains(&expected.replace(',', ""));
        if ok {
            passed += 1;
        }
        dec_speeds.push(dec_tok_s);
        reh_ms_list.push(reh_ms);
        println!(
            "[{:4}] {name:18} | recalled={recs} ({rtoks:3} kv toks, {reh_ms:5.1} ms) | dec={dec_tok_s:6.1} tok/s | ans={:?}",
            if ok { "PASS" } else { "MISS" },
            visible_ans
        );
        if !recalled_stmts.is_empty() {
            println!("       delivered: {recalled_stmts:?}");
        }
        task_rows.push(serde_json::json!({
            "task": name,
            "query": q,
            "expected": expected,
            "answer": visible_ans,
            "pass": ok,
            "recalled_records": recs,
            "rehydrated_kv_tokens": rtoks,
            "rehydrate_ms": (reh_ms * 10.0).round() / 10.0,
            "decode_tok_s": (dec_tok_s * 10.0).round() / 10.0,
            "delivered": recalled_stmts,
        }));
    }

    driver.flush_pending_to_narmer()?;
    let st = driver.gf_ref()?.stats();
    let true_tokens = if args.full_kv { driver.total_fed } else { st.true_len };
    let total_secs = t_eval.elapsed().as_secs_f64();
    let full_kv_mb = (true_tokens as f64 * driver.kv_len() as f64 * 4.0) / (1024.0 * 1024.0);
    let field_mb = if args.full_kv {
        full_kv_mb
    } else {
        st.field_resident_bytes_fp16 as f64 / (1024.0 * 1024.0)
    };
    let avg_dec = if dec_speeds.is_empty() {
        0.0
    } else {
        dec_speeds.iter().sum::<f64>() / dec_speeds.len() as f64
    };
    let avg_reh_ms = if reh_ms_list.is_empty() {
        0.0
    } else {
        reh_ms_list.iter().sum::<f64>() / reh_ms_list.len() as f64
    };
    let vram_gib = driver.engine.bytes() as f64 / (1024.0 * 1024.0 * 1024.0);

    println!(
        "SUMMARY | mode={mode_label} | score={passed}/{total_q} | true_tokens={true_tokens} | physical_ctx={} | vram={vram_gib:.2} GiB | compactions={} (compact_time={:.2}s) | field_resident={field_mb:.2} MB (full_kv_equiv={full_kv_mb:.2} MB, {:.1}x) | orbital_records={} (ram={:.1} KB, disk={:.1} KB) | reh_avg={avg_reh_ms:.1} ms | dec_avg={avg_dec:.1} tok/s | wall={total_secs:.1}s",
        args.frame_ctx,
        driver.compactions,
        driver.compact_secs,
        if field_mb > 0.0 { full_kv_mb / field_mb } else { 0.0 },
        st.orbital_records,
        st.orbital_ram_bytes as f64 / 1024.0,
        st.orbital_disk_bytes as f64 / 1024.0,
    );

    if let Some(ref out_path) = args.out_json {
        use std::io::Write;
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = std::fs::create_dir_all(parent);
        }
        let record = serde_json::json!({
            "model": args.model.file_name().and_then(|s| s.to_str()).unwrap_or("unknown"),
            "device": driver.engine.device(),
            "mode": mode_label,
            "thinking": args.thinking,
            "target_filler_tokens": args.filler_tokens,
            "true_tokens": true_tokens,
            "physical_ctx": args.frame_ctx,
            "vram_gib": (vram_gib * 100.0).round() / 100.0,
            "field_resident_mb": (field_mb * 100.0).round() / 100.0,
            "full_kv_equiv_mb": (full_kv_mb * 100.0).round() / 100.0,
            "kv_compression_x": if field_mb > 0.0 { ((full_kv_mb / field_mb) * 10.0).round() / 10.0 } else { 0.0 },
            "compactions": driver.compactions,
            "compact_secs": (driver.compact_secs * 100.0).round() / 100.0,
            "orbital_records": st.orbital_records,
            "orbital_ram_kb": ((st.orbital_ram_bytes as f64 / 1024.0) * 10.0).round() / 10.0,
            "orbital_disk_kb": ((st.orbital_disk_bytes as f64 / 1024.0) * 10.0).round() / 10.0,
            "rehydrate_ms_avg": (avg_reh_ms * 10.0).round() / 10.0,
            "decode_tok_s_avg": (avg_dec * 10.0).round() / 10.0,
            "wall_secs": (total_secs * 10.0).round() / 10.0,
            "passed": passed,
            "total": total_q,
            "tasks": task_rows,
        });
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(out_path)
            .map_err(|e| format!("open {}: {e}", out_path.display()))?;
        writeln!(f, "{record}").map_err(|e| format!("write {}: {e}", out_path.display()))?;
    }

    let _ = std::fs::remove_file(&spill);
    Ok(())
}
