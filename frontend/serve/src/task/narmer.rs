//! Live fixed-memory serving driver for `--narmer <field-orbital|field-only|streaming>`.
//!
//! Runs unmodified Tessera models behind the standard OpenAI/Anthropic HTTP server while
//! keeping every global attention layer inside a fixed physical KV frame (`--narmer-frame`,
//! default `4096` tokens) across arbitrarily long multi-turn chats and one-shot prompts.
//!
//! - Slot 0 holds the fixed-frame `[anchor][gist][recalled][bridge][window]` KV state.
//! - Slot 1 serves as the ephemeral contextual KV rehydration scratchpad sharing weights.
//! - Sliding-window (`Mask::Back`) layers are preserved via modulo-ring shifts on compaction;
//!   recurrent (`Delta` / `Ssm` / `Conv`) layers stay completely untouched in O(1) state.

use super::intake::Feed;
use crate::start::Options;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tessera_engine::progress::Progress;
use tessera_engine::turns::{Seated, Turn};
use tessera_engine::{
    Engine, Event, NarmerIoScratch, Reason, Request, Row, Sampler, Sink, SlotRecurrentSnapshot,
    note,
};
use tessera_narmer::narmer_core::{NarmerConfig, OperatingMode, RehydratedToken, RopeLayout};
use tessera_narmer::{GlobalLayerBinding, GraphTopology, RehydratePrompt, TesseraNarmer};
use tessera_tasks::Job;
use tessera_tokenize::hf::Hf;

/// Parses `--narmer` mode strings into a `NarmerConfig` operating mode.
pub(crate) fn parse_mode(raw: &str) -> Result<OperatingMode, String> {
    match raw {
        "field-orbital" => Ok(OperatingMode::FieldAndOrbital),
        "field-only" => Ok(OperatingMode::FieldOnly),
        "streaming" => Ok(OperatingMode::StreamingBaseline),
        other => Err(format!(
            "unknown --narmer mode `{other}` (expected field-orbital, field-only, or streaming)"
        )),
    }
}

/// Auto-detects `(rotary_dim, rope_theta, rope_layout)` from `<model>/config.json`.
///
/// Models with pure NOPE global layers (e.g. Inkling-2-Mini) return `rotary_dim = 0`.
pub(crate) fn detect_rope_params(model_dir: &Path, head_dim: usize) -> (usize, f32, RopeLayout) {
    let default_rot = head_dim & !1usize;
    let default_theta = 1_000_000.0_f32;
    let Ok(raw) = std::fs::read_to_string(model_dir.join("config.json")) else {
        return (default_rot, default_theta, RopeLayout::RotateHalf);
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return (default_rot, default_theta, RopeLayout::RotateHalf);
    };
    detect_rope_from_json(&val, head_dim)
}

pub(crate) fn detect_rope_from_json(
    val: &serde_json::Value,
    head_dim: usize,
) -> (usize, f32, RopeLayout) {
    let tc = val.get("text_config").unwrap_or(val);
    let model_type = tc
        .get("model_type")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_ascii_lowercase();

    let full_rp = tc
        .get("rope_parameters")
        .and_then(|r| r.get("full_attention"));
    let has_rope_theta = tc.get("rope_theta").is_some()
        || tc
            .get("rope_parameters")
            .and_then(|r| r.get("rope_theta"))
            .is_some()
        || full_rp.and_then(|r| r.get("rope_theta")).is_some();
    let has_partial = tc.get("partial_rotary_factor").is_some()
        || tc
            .get("rope_parameters")
            .and_then(|r| r.get("partial_rotary_factor"))
            .is_some()
        || full_rp
            .and_then(|r| r.get("partial_rotary_factor"))
            .is_some();
    let has_d_rel = tc.get("d_rel").is_some();

    // Inkling-2-Mini and other NOPE global-attention models have no RoPE on global layers.
    if model_type.contains("inkling2") || (!has_rope_theta && !has_partial && has_d_rel) {
        return (0, 1_000_000.0, RopeLayout::RotateHalf);
    }

    let factor = tc
        .get("partial_rotary_factor")
        .or_else(|| full_rp.and_then(|r| r.get("partial_rotary_factor")))
        .or_else(|| {
            tc.get("rope_parameters")
                .and_then(|r| r.get("partial_rotary_factor"))
        })
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0)
        .clamp(0.0, 1.0);
    let rotary = ((head_dim as f64 * factor).round() as usize).min(head_dim) & !1usize;

    let theta = tc
        .get("rope_theta")
        .or_else(|| full_rp.and_then(|r| r.get("rope_theta")))
        .or_else(|| {
            tc.get("rope_parameters")
                .and_then(|r| r.get("rope_theta"))
        })
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .filter(|&v| v.is_finite() && v > 0.0)
        .unwrap_or(1_000_000.0);

    let proportional = full_rp
        .and_then(|r| r.get("rope_type"))
        .or_else(|| tc.get("rope_parameters").and_then(|r| r.get("rope_type")))
        .and_then(|v| v.as_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("proportional"));
    let interleaved = tc
        .get("rope_interleave")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
        || (model_type.contains("gpt_neox") && false);
    let layout = if proportional {
        RopeLayout::ProportionalHalf
    } else if interleaved {
        RopeLayout::Interleaved
    } else {
        RopeLayout::RotateHalf
    };
    (rotary, theta, layout)
}

/// Validates graph compatibility and builds a `NarmerConfig` sized to `frame_ctx`.
pub(crate) fn build_config(
    topo: &GraphTopology,
    mode: OperatingMode,
    frame_ctx: usize,
    rotary_dim: usize,
    rope_theta: f32,
    rope_layout: RopeLayout,
) -> Result<NarmerConfig, String> {
    if topo.global_layers.is_empty() {
        return Err(
            "narmer: model graph has no standard split-KV global causal attention layers \
             (MLA compressed-latent models like GLM-5.3 are not yet supported by narmer)"
                .into(),
        );
    }
    let first = &topo.global_layers[0];
    for (idx, b) in topo.global_layers.iter().enumerate() {
        if b.k_kept.is_none() || b.v_kept.is_none() {
            return Err(format!(
                "narmer: global layer {idx} is missing direct K/V kept bindings (compressed MLA/sparse KV not yet supported)"
            ));
        }
        if b.num_kv_heads != first.num_kv_heads || b.head_dim != first.head_dim {
            return Err(format!(
                "narmer: heterogeneous global KV shape at layer {idx} ({}x{} vs {}x{})",
                b.num_kv_heads, b.head_dim, first.num_kv_heads, first.head_dim
            ));
        }
    }

    let anchor_cap = (frame_ctx / 8).clamp(64, 512);
    let window_cap = (frame_ctx / 6).clamp(192, 512);
    let recalled_cap = (frame_ctx / 8).clamp(160, 512);
    let bridge_cap = (frame_ctx / 32).clamp(48, 96);
    // Cap gist wells at 384 so O(N^2) pairwise merge stays fast on long streams
    // (proven 42/42 from 4K to 1M tokens on Qwen4-35B-A3B).
    let gist_cap = (frame_ctx / 8).clamp(256, 384);
    let min_span = window_cap + bridge_cap + recalled_cap + 16;
    let frame_span = frame_ctx
        .saturating_sub(anchor_cap)
        .saturating_sub(128)
        .max(min_span);

    let cfg = NarmerConfig {
        mode,
        num_global_layers: topo.global_layers.len(),
        num_kv_heads: first.num_kv_heads,
        head_dim: first.head_dim,
        rotary_dim: rotary_dim.min(first.head_dim) & !1usize,
        rope_layout,
        rope_theta,
        anchor_cap,
        frame_span,
        gist_cap,
        recalled_cap,
        bridge_cap,
        window_cap,
        ..NarmerConfig::default()
    };
    cfg.validate()
        .map_err(|e| format!("narmer config invalid for frame_ctx={frame_ctx}: {e}"))?;
    Ok(cfg)
}

fn fresh_spill_path() -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    std::env::temp_dir().join(format!(
        "tessera-narmer-{}-{nanos}.bin",
        std::process::id()
    ))
}

/// Cleans special chat-template markup from a decoded turn snippet for orbital indexing/recall.
fn clean_turn_text(raw: &str) -> String {
    let mut s = raw.to_string();
    for marker in [
        "<|im_start|>system\n",
        "<|im_start|>user\n",
        "<|im_start|>assistant\n",
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>\n</think>\n",
        "<think>\n",
        "<think>",
        "</think>",
        "<start_of_turn>user\n",
        "<start_of_turn>model\n",
        "<end_of_turn>",
        "<|turn>system\n",
        "<|turn>user\n",
        "<|turn>model\n",
        "<turn|>",
        "<bos>",
    ] {
        s = s.replace(marker, " ");
    }
    s.trim().to_string()
}

/// Finds a natural end of the leading system prompt inside `tokens[..cap]`, if present.
fn find_anchor_len(tokens: &[u32], tok: &Hf, anchor_cap: usize) -> usize {
    let limit = tokens.len().saturating_sub(1).min(anchor_cap);
    if limit == 0 {
        return 0;
    }
    // Prefer ending right after the first end-of-turn marker inside the anchor budget.
    let mut eot_ids = Vec::new();
    for m in ["<|im_end|>", "<end_of_turn>", "<|eot_id|>", "<|end|>"] {
        if let Some(id) = tok.id(m) {
            eot_ids.push(id);
        }
    }
    if let Some(pos) = tokens[..limit].iter().position(|id| eot_ids.contains(id)) {
        // Include trailing newline token after eot if it fits.
        return (pos + 2).min(limit);
    }
    if tokens.len() <= 96 {
        (tokens.len() / 3).max(1).min(limit)
    } else {
        limit.min(tokens.len() / 4).max(32.min(limit))
    }
}

/// Finds where the final user query begins near the tail of a long prompt.
/// Returns `(tail_start, found_turn_marker)`.
fn find_tail_start(tokens: &[u32], tok: &Hf, anchor_len: usize, tail_cap: usize) -> (usize, bool) {
    let n = tokens.len();
    if n <= anchor_len + 16 {
        return (anchor_len, false);
    }
    let min_start = anchor_len.max(n.saturating_sub(tail_cap));
    let mut sot_ids = Vec::new();
    for m in ["<|im_start|>", "<start_of_turn>", "<|start_header_id|>"] {
        if let Some(id) = tok.id(m) {
            sot_ids.push(id);
        }
    }
    if !sot_ids.is_empty() {
        // Only treat as a distinct user turn when both the trailing assistant opener AND
        // the preceding user opener fall inside the tail window.
        let mut hits = Vec::new();
        for i in (min_start..n).rev() {
            if sot_ids.contains(&tokens[i]) {
                hits.push(i);
                if hits.len() == 2 {
                    return (hits[1], true);
                }
            }
        }
    }
    (min_start, false)
}

/// Extracts a focused recall query from a decoded tail snippet.
/// For single giant user prompts (no turn boundary in the tail), uses the trailing paragraph(s)
/// so preceding document filler does not drown out BM25/entity recall.
fn focused_recall_query(cleaned_tail: &str, had_turn_boundary: bool) -> String {
    if had_turn_boundary || cleaned_tail.len() <= 320 {
        return cleaned_tail.to_string();
    }
    let paras: Vec<&str> = cleaned_tail
        .split("\n\n")
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect();
    if let Some(&last) = paras.last() {
        if last.len() >= 24 {
            return last.to_string();
        }
        if paras.len() >= 2 {
            return format!("{}\n{}", paras[paras.len() - 2], last);
        }
    }
    cleaned_tail
        .chars()
        .rev()
        .take(320)
        .collect::<String>()
        .chars()
        .rev()
        .collect()
}

struct NarmerServer<'a> {
    engine: &'a mut Engine,
    tok: &'a Hf,
    cfg: NarmerConfig,
    bindings: Vec<GlobalLayerBinding>,
    kv_pairs: Vec<(u32, u32)>,
    sliding_kept: Vec<(u32, usize)>,
    sliding_k_rope: Vec<(u32, f32, usize, bool)>,
    gf: TesseraNarmer,
    spill_path: PathBuf,
    frame_ctx: usize,
    chunk_size: usize,
    slot0_pos: usize,
    total_fed: u64,
    turn_idx: i32,
    compactions: u64,
    cached_tokens: Vec<u32>,
    last_prompt_tokens: Vec<u32>,
    anchor_tokens: Vec<u32>,
    slot1_prefix_snap: Option<SlotRecurrentSnapshot>,
    io_scratch: NarmerIoScratch,
    progress: &'a Progress,
}

impl Drop for NarmerServer<'_> {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.spill_path);
    }
}

impl<'a> NarmerServer<'a> {
    fn new(
        engine: &'a mut Engine,
        tok: &'a Hf,
        cfg: NarmerConfig,
        frame_ctx: usize,
        chunk_size: usize,
        progress: &'a Progress,
    ) -> Result<Self, String> {
        let spill_path = fresh_spill_path();
        let gf = TesseraNarmer::from_graph_with_config(
            engine.graph(),
            cfg.clone(),
            Some(&spill_path),
        )
        .map_err(|e| format!("init TesseraNarmer: {e}"))?;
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
        let sliding_kept = gf.topology().sliding_kept.clone();
        let sliding_k_rope = gf.topology().sliding_k_rope.clone();
        let n_layers = kv_pairs.len();
        Ok(Self {
            engine,
            tok,
            cfg,
            bindings,
            kv_pairs,
            sliding_kept,
            sliding_k_rope,
            gf,
            spill_path,
            frame_ctx,
            chunk_size: chunk_size.clamp(64, 1024),
            slot0_pos: 0,
            total_fed: 0,
            turn_idx: 0,
            compactions: 0,
            cached_tokens: Vec::new(),
            last_prompt_tokens: Vec::new(),
            anchor_tokens: Vec::new(),
            slot1_prefix_snap: None,
            io_scratch: NarmerIoScratch::new(n_layers),
            progress,
        })
    }

    fn reset_session(&mut self) -> Result<(), String> {
        let _ = std::fs::remove_file(&self.spill_path);
        self.spill_path = fresh_spill_path();
        self.gf = TesseraNarmer::from_graph_with_config(
            self.engine.graph(),
            self.cfg.clone(),
            Some(&self.spill_path),
        )
        .map_err(|e| format!("reset TesseraNarmer: {e}"))?;
        self.engine
            .reset_slot_recurrent(0)
            .map_err(|e| format!("reset slot 0 recurrent: {e}"))?;
        self.slot0_pos = 0;
        self.total_fed = 0;
        self.turn_idx = 0;
        self.cached_tokens.clear();
        self.last_prompt_tokens.clear();
        self.anchor_tokens.clear();
        self.slot1_prefix_snap = None;
        Ok(())
    }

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
        if count == 0 {
            return Ok((ks, vs));
        }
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

    fn compact_slot0(&mut self) -> Result<(), String> {
        let old_pos = self.slot0_pos;
        self.gf.flush_bridges_auto();

        let (new_len, layer_k, layer_v) = self.gf.session().materialize_layers_dense_interleaved();
        let anchor_len = self.gf.session().field().head(0, 0).anchor_len();
        self.engine
            .write_kept_layers_from_f32_scratch(
                &self.kv_pairs,
                0,
                anchor_len,
                new_len,
                &layer_k,
                &layer_v,
                &mut self.io_scratch,
            )
            .map_err(|e| format!("write_kept_layers_from_f32_scratch: {e}"))?;

        if !self.sliding_kept.is_empty() {
            self.engine
                .shift_sliding_rings(&self.sliding_kept, &self.sliding_k_rope, 0, old_pos, new_len)
                .map_err(|e| format!("shift sliding rings: {e}"))?;
        }

        self.slot0_pos = new_len;
        self.compactions += 1;
        Ok(())
    }

    fn seed_anchor(&mut self, anchor: &[u32]) -> Result<(), String> {
        if anchor.is_empty() {
            return Ok(());
        }
        let rows: Vec<Row> = anchor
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
        let (ks, vs) = Self::pull_slot_kv(
            self.engine,
            &self.bindings,
            self.cfg.num_kv_heads,
            self.cfg.head_dim,
            0,
            0,
            anchor.len(),
        )?;
        for (i, (k, v)) in ks.iter().zip(vs.iter()).enumerate() {
            self.gf.session_mut().push_anchor_token(k, v, i as f32);
        }
        // Pre-populate Slot 1 with immutable anchor prefix once for fast turn rehydration.
        self.engine
            .reset_slot_recurrent(1)
            .map_err(|e| format!("reset slot 1 anchor: {e}"))?;
        let slot1_rows: Vec<Row> = anchor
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
        self.slot1_prefix_snap = Some(
            self.engine
                .capture_slot_recurrent(1)
                .map_err(|e| format!("capture slot 1 anchor: {e}"))?,
        );
        self.anchor_tokens = anchor.to_vec();
        self.slot0_pos = anchor.len();
        self.total_fed = anchor.len() as u64;
        Ok(())
    }

    fn feed_tokens(
        &mut self,
        tokens: &[u32],
        capture_surprisals: bool,
        commit_chunks: bool,
    ) -> Result<Vec<f32>, String> {
        let mut all_nlls = if capture_surprisals {
            Vec::with_capacity(tokens.len())
        } else {
            Vec::new()
        };
        let mut offset = 0usize;
        while offset < tokens.len() {
            let remaining = tokens.len() - offset;
            let want = remaining.min(self.chunk_size);
            let headroom = self.frame_ctx.saturating_sub(self.slot0_pos + 16);
            if headroom < want {
                self.compact_slot0()?;
            }
            let avail = self.frame_ctx.saturating_sub(self.slot0_pos + 2).max(1);
            let take = want.min(avail);
            let slice = &tokens[offset..offset + take];
            let start_pos = self.slot0_pos;
            let chunk_start_true = self.total_fed;

            let rows: Vec<Row> = slice
                .iter()
                .enumerate()
                .map(|(i, &token)| Row {
                    slot: 0,
                    token,
                    position: (start_pos + i) as u32,
                })
                .collect();

            let chunk_nlls = if capture_surprisals {
                let (_, nlls) = self
                    .engine
                    .prefill_with_surprisals(&rows)
                    .map_err(|e| format!("prefill_with_surprisals: {e}"))?;
                all_nlls.extend_from_slice(&nlls);
                Some(nlls)
            } else {
                self.engine
                    .prefill_rows_only(&rows)
                    .map_err(|e| format!("prefill_rows_only: {e}"))?;
                None
            };

            self.engine
                .read_kept_layers_planar_f32_into(
                    &self.kv_pairs,
                    0,
                    start_pos,
                    take,
                    &mut self.io_scratch,
                )
                .map_err(|e| format!("read_kept_layers_planar_f32_into: {e}"))?;
            let n_layers = self.kv_pairs.len();
            let k_refs: Vec<&[f32]> = self.io_scratch.layer_k[..n_layers]
                .iter()
                .map(Vec::as_slice)
                .collect();
            let v_refs: Vec<&[f32]> = self.io_scratch.layer_v[..n_layers]
                .iter()
                .map(Vec::as_slice)
                .collect();
            let pos_vec: Vec<f32> = (0..take).map(|i| (start_pos + i) as f32).collect();
            self.gf
                .push_token_batch_planar_auto(&k_refs, &v_refs, &pos_vec, slice);

            if commit_chunks && self.cfg.mode == OperatingMode::FieldAndOrbital {
                let text = clean_turn_text(&self.tok.decode(slice));
                if !text.is_empty() {
                    self.turn_idx += 1;
                    let _ = self.gf.commit_user_turn_memory(
                        &text,
                        chunk_start_true,
                        self.turn_idx,
                        chunk_nlls.as_deref(),
                        false,
                    );
                }
            }

            self.slot0_pos += take;
            self.total_fed += take as u64;
            offset += take;
        }
        Ok(all_nlls)
    }

    fn rehydrate_slot1(&mut self, query_text: &str) -> Result<(usize, usize), String> {
        if self.cfg.mode != OperatingMode::FieldAndOrbital || query_text.trim().is_empty() {
            return Ok((0, 0));
        }
        let prep = self
            .gf
            .begin_user_turn::<fn(&RehydratePrompt) -> io::Result<Vec<RehydratedToken>>>(
                query_text, None,
            )
            .map_err(|e| format!("begin_user_turn: {e}"))?;

        if prep.recalled_jobs.is_empty() {
            return Ok((0, 0));
        }

        let mut stmt_text = String::new();
        for job in &prep.recalled_jobs {
            stmt_text.push_str(&format!("\n[Memory {}] {}\n", job.timestamp_day, job.statement));
        }
        let stmt_ids = self
            .tok
            .encode_marked(&stmt_text)
            .map_err(|e| format!("encode recalled: {e}"))?;
        if stmt_ids.is_empty() {
            return Ok((prep.recalled_jobs.len(), 0));
        }

        let max_stmt = self.cfg.recalled_cap.min(self.frame_ctx.saturating_sub(self.anchor_tokens.len() + 8));
        let take_stmt = stmt_ids.len().min(max_stmt);
        if take_stmt == 0 {
            return Ok((prep.recalled_jobs.len(), 0));
        }

        let stmt_start = self.anchor_tokens.len();
        if let Some(ref snap) = self.slot1_prefix_snap {
            self.engine
                .restore_slot_recurrent(snap)
                .map_err(|e| format!("restore slot 1 prefix: {e}"))?;
            let rows: Vec<Row> = stmt_ids[..take_stmt]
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
            let mut full_ids = Vec::with_capacity(self.anchor_tokens.len() + take_stmt);
            full_ids.extend_from_slice(&self.anchor_tokens);
            full_ids.extend_from_slice(&stmt_ids[..take_stmt]);
            self.engine
                .reset_slot_recurrent(1)
                .map_err(|e| format!("reset slot 1 recurrent: {e}"))?;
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
                take_stmt,
                &mut self.io_scratch,
            )
            .map_err(|e| format!("read slot 1 planar: {e}"))?;
        let row_w = self.cfg.num_kv_heads * self.cfg.head_dim;
        let full_w = self.kv_pairs.len() * row_w;
        let mut k_tok = vec![0.0_f32; full_w];
        let mut v_tok = vec![0.0_f32; full_w];
        let last_true_pos = prep.recalled_jobs.last().map_or(0, |j| j.true_pos);
        for i in 0..take_stmt {
            for l in 0..self.kv_pairs.len() {
                let l_off = l * row_w;
                k_tok[l_off..l_off + row_w]
                    .copy_from_slice(&self.io_scratch.layer_k[l][i * row_w..(i + 1) * row_w]);
                v_tok[l_off..l_off + row_w]
                    .copy_from_slice(&self.io_scratch.layer_v[l][i * row_w..(i + 1) * row_w]);
            }
            self.gf.session_mut().field_mut().push_recalled_token(
                &k_tok,
                &v_tok,
                (stmt_start + i) as f32,
                last_true_pos,
            );
        }

        self.compact_slot0()?;
        Ok((prep.recalled_jobs.len(), take_stmt))
    }

    fn absorb_decoded(&mut self, batch_start: usize, tokens: &[u32]) -> Result<(), String> {
        if tokens.is_empty() {
            return Ok(());
        }
        self.engine
            .read_kept_layers_planar_f32_into(
                &self.kv_pairs,
                0,
                batch_start,
                tokens.len(),
                &mut self.io_scratch,
            )
            .map_err(|e| format!("read decoded planar: {e}"))?;
        let n_layers = self.kv_pairs.len();
        let k_refs: Vec<&[f32]> = self.io_scratch.layer_k[..n_layers]
            .iter()
            .map(Vec::as_slice)
            .collect();
        let v_refs: Vec<&[f32]> = self.io_scratch.layer_v[..n_layers]
            .iter()
            .map(Vec::as_slice)
            .collect();
        let pos_vec: Vec<f32> = (0..tokens.len())
            .map(|i| (batch_start + i) as f32)
            .collect();
        self.gf
            .push_token_batch_planar_auto(&k_refs, &v_refs, &pos_vec, tokens);
        Ok(())
    }

    fn handle_request(&mut self, mut request: Request, mut sink: Sink) -> Result<(), String> {
        let prompt_len = request.tokens.len();
        if prompt_len == 0 {
            let _ = sink(Event::Done(Reason::Context));
            return Ok(());
        }
        if request.max_tokens == 0 {
            let _ = sink(Event::Done(Reason::Length));
            return Ok(());
        }

        let t_req = Instant::now();
        request.sampling = request.sampling.seeded();
        let mut sampler = Sampler::of(&request);

        // Detect incremental multi-turn continuation:
        // (1) Exact match against `cached_tokens` (prompt + full generated output), OR
        // (2) Real-world OpenAI chat continuation where the client stripped `<think>...</think>`
        //     from the previous assistant message: match `last_prompt_tokens` prefix and resume
        //     right after the previous assistant turn's end-of-turn marker.
        let cont_start: Option<usize> = if request.visual.is_none() {
            if !self.cached_tokens.is_empty()
                && prompt_len > self.cached_tokens.len()
                && request.tokens.starts_with(&self.cached_tokens)
            {
                Some(self.cached_tokens.len())
            } else if self.last_prompt_tokens.len() >= 16 {
                let prefix_check = self.last_prompt_tokens.len().saturating_sub(4);
                if prompt_len > prefix_check
                    && request.tokens[..prefix_check] == self.last_prompt_tokens[..prefix_check]
                {
                    let mut eot_ids = Vec::new();
                    for m in ["<|im_end|>", "<end_of_turn>", "<|eot_id|>", "<|end|>"] {
                        if let Some(id) = self.tok.id(m) {
                            eot_ids.push(id);
                        }
                    }
                    let search_from = prefix_check;
                    request.tokens[search_from..]
                        .iter()
                        .position(|id| eot_ids.contains(id))
                        .map(|rel| (search_from + rel + 1).min(prompt_len))
                        .filter(|&pos| pos < prompt_len)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let is_continuation = cont_start.is_some();

        if request.visual.is_some() {
            self.engine
                .set_slot_visual_narmer(0, request.visual.clone());
        } else {
            self.engine.set_slot_visual_narmer(0, None);
        }

        let (recalled_recs, rehydrated_toks) = if let Some(kept) = cont_start {
            let _ = sink(Event::Kept(kept));
            let delta = &request.tokens[kept..];
            let query_text = clean_turn_text(&self.tok.decode(delta));
            let rec = self.rehydrate_slot1(&query_text)?;
            let turn_start_true = self.total_fed;
            let split = delta.len().saturating_sub(1);
            if split > 0 {
                let long_delta = split > self.chunk_size * 2;
                let nlls = self.feed_tokens(&delta[..split], !long_delta, long_delta)?;
                if !long_delta && !query_text.is_empty() {
                    self.turn_idx += 1;
                    let _ = self.gf.commit_user_turn_memory(
                        &query_text,
                        turn_start_true,
                        self.turn_idx,
                        Some(&nlls),
                        false,
                    );
                }
            }
            rec
        } else {
            self.reset_session()?;
            let anchor_len = find_anchor_len(&request.tokens, self.tok, self.cfg.anchor_cap);
            self.seed_anchor(&request.tokens[..anchor_len])?;

            let pre_last = prompt_len - 1;
            let is_long_prompt = prompt_len > (self.frame_ctx / 2);
            if is_long_prompt {
                let (raw_tail_start, had_turn_boundary) =
                    find_tail_start(&request.tokens, self.tok, anchor_len, 256);
                let tail_start = raw_tail_start.min(pre_last);
                if tail_start > anchor_len {
                    self.feed_tokens(&request.tokens[anchor_len..tail_start], false, true)?;
                }
                let tail_text = clean_turn_text(&self.tok.decode(&request.tokens[tail_start..]));
                let query_text = focused_recall_query(&tail_text, had_turn_boundary);
                let rec = self.rehydrate_slot1(&query_text)?;
                let turn_start_true = self.total_fed;
                if pre_last > tail_start {
                    let nlls = self.feed_tokens(&request.tokens[tail_start..pre_last], true, false)?;
                    if !tail_text.is_empty() {
                        self.turn_idx += 1;
                        let _ = self.gf.commit_user_turn_memory(
                            &tail_text,
                            turn_start_true,
                            self.turn_idx,
                            Some(&nlls),
                            false,
                        );
                    }
                }
                rec
            } else {
                let turn_start_true = self.total_fed;
                if pre_last > anchor_len {
                    let nlls = self.feed_tokens(&request.tokens[anchor_len..pre_last], true, false)?;
                    let body_text = clean_turn_text(&self.tok.decode(&request.tokens[anchor_len..]));
                    if !body_text.is_empty() {
                        self.turn_idx += 1;
                        let _ = self.gf.commit_user_turn_memory(
                            &body_text,
                            turn_start_true,
                            self.turn_idx,
                            Some(&nlls),
                            false,
                        );
                    }
                }
                (0, 0)
            }
        };

        // Ensure comfortable headroom for zero-copy GPU decode.
        let decode_room = request.max_tokens.min(512) + 8;
        if self.slot0_pos + decode_room >= self.frame_ctx {
            self.compact_slot0()?;
        }

        let mut fed_decode: Vec<u32> = Vec::with_capacity(request.max_tokens.min(1024) + 1);
        let mut generated: Vec<u32> = Vec::with_capacity(request.max_tokens.min(1024));
        let mut cur_tok = request.tokens[prompt_len - 1];
        let mut finish_reason = Reason::Length;
        let mut client_open = true;

        for step_i in 0..request.max_tokens {
            if self.slot0_pos + 3 >= self.frame_ctx {
                let batch_start = self.slot0_pos - fed_decode.len();
                self.absorb_decoded(batch_start, &fed_decode)?;
                fed_decode.clear();
                self.compact_slot0()?;
            }
            let row = Row {
                slot: 0,
                token: cur_tok,
                position: self.slot0_pos as u32,
            };
            let min_left = request.min_tokens.saturating_sub(step_i);
            let (next_id, lp) = self
                .engine
                .step_last_sample(&[row], &mut sampler, &request.stop, min_left, request.logprobs)
                .map_err(|e| format!("narmer decode step: {e}"))?;

            fed_decode.push(cur_tok);
            self.slot0_pos += 1;
            self.total_fed += 1;
            sampler.saw(&[next_id]);

            if step_i >= request.min_tokens && request.stop.contains(&next_id) {
                finish_reason = Reason::Stop;
                break;
            }
            if let Some(entry) = lp
                && !sink(Event::Logprob(entry))
            {
                client_open = false;
                break;
            }
            if !sink(Event::Token(next_id)) {
                client_open = false;
                break;
            }
            generated.push(next_id);
            cur_tok = next_id;
        }

        if client_open {
            let _ = sink(Event::Done(finish_reason));
        }
        self.engine.set_slot_visual_narmer(0, None);

        // Absorb the final prompt token + generated tokens so Slot 0 & Narmer stay synced.
        if !fed_decode.is_empty() {
            let batch_start = self.slot0_pos - fed_decode.len();
            self.absorb_decoded(batch_start, &fed_decode)?;
        }

        // Record exact cached token prefix (`request.tokens + generated`) for O(delta) next turn.
        // Note: `fed_decode` absorbed `request.tokens[last]` + `generated[..generated.len()-1]`,
        // while the very last emitted token (`generated.last()`) hasn't been fed into KV yet —
        // so our cached prefix is `request.tokens + generated[..generated.len().saturating_sub(1)]`
        // unless we stopped on a stop token (in which case all generated tokens were fed).
        let mut next_cached = Vec::with_capacity(prompt_len + generated.len());
        next_cached.extend_from_slice(&request.tokens);
        if finish_reason == Reason::Stop {
            next_cached.extend_from_slice(&generated);
        } else if generated.len() > 1 {
            next_cached.extend_from_slice(&generated[..generated.len() - 1]);
        }
        self.cached_tokens = next_cached;
        self.last_prompt_tokens = request.tokens;

        let stats = self.gf.session().stats();
        if prompt_len >= 2048 || recalled_recs > 0 {
            note!(
                self.progress,
                "narmer req: prompt={prompt_len} gen={} cont={is_continuation} rec={recalled_recs}({rehydrated_toks}t) slot0={}/{} comp={} orbital={} {:.2}s",
                generated.len(),
                self.slot0_pos,
                self.frame_ctx,
                self.compactions,
                stats.orbital_records,
                t_req.elapsed().as_secs_f64()
            );
        }
        Ok(())
    }
}

/// Runs the live `--narmer` serving loop for `generate.rs`.
pub(super) fn serve(
    o: &Options,
    engine: &mut Engine,
    tok: &Hf,
    jobs: &mut Feed<Job>,
    seat: &Seated,
) -> Result<(), String> {
    let mode_str = o.narmer.as_deref().unwrap_or("field-orbital");
    let mode = parse_mode(mode_str)?;
    let frame_ctx = o.narmer_frame_ctx();
    let topo = tessera_narmer::discover_global_layers(engine.graph());
    let head_dim = topo.global_layers.first().map_or(128, |l| l.head_dim);
    let (rotary_dim, rope_theta, rope_layout) = detect_rope_params(&o.model, head_dim);
    let cfg = build_config(&topo, mode, frame_ctx, rotary_dim, rope_theta, rope_layout)?;

    note!(
        o.progress,
        "narmer live ({mode_str}): {} global layers ({} kv_heads x {}d, rotary={rotary_dim}, theta={rope_theta:.0}), {} sliding ({} kept rings), {} recurrent | frame={frame_ctx} (anchor={}, gist={}, rec={}, win={}) | advertised_ctx={}",
        topo.global_layers.len(),
        cfg.num_kv_heads,
        cfg.head_dim,
        topo.sliding_layers,
        topo.sliding_kept.len(),
        topo.recurrent_ops,
        cfg.anchor_cap,
        cfg.gist_cap,
        cfg.recalled_cap,
        cfg.window_cap,
        o.max_model_len
    );

    let chunk = o.max_batch_rows.unwrap_or(1024).min(1024);
    let mut server = NarmerServer::new(engine, tok, cfg, frame_ctx, chunk, &o.progress)?;

    loop {
        match seat.next() {
            Turn::Step { .. } => {}
            Turn::Leave => return Ok(()),
            Turn::Load => continue,
        }
        let Some(started) = jobs.pull(false) else {
            return Ok(());
        };
        for job in started {
            let (request, sink) = job.into_parts();
            seat.stepped((true, 1), server.engine.bytes());
            if let Err(err) = server.handle_request(request, sink) {
                note!(o.progress, "narmer request error: {err}");
            }
            seat.stepped((false, 0), server.engine.bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn detect_rope_qwen4_and_inkling2_nope() {
        let qwen4 = json!({
            "text_config": {
                "model_type": "qwen4_moe_text",
                "head_dim": 256,
                "partial_rotary_factor": 0.25,
                "rope_parameters": {
                    "mrope_interleaved": true,
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000
                }
            }
        });
        assert_eq!(
            detect_rope_from_json(&qwen4, 256),
            (64, 10_000_000.0, RopeLayout::RotateHalf)
        );

        let inkling2 = json!({
            "text_config": {
                "model_type": "inkling2_loop_text",
                "head_dim": 128,
                "d_rel": 16
            }
        });
        assert_eq!(
            detect_rope_from_json(&inkling2, 128),
            (0, 1_000_000.0, RopeLayout::RotateHalf)
        );
    }

    #[test]
    fn build_config_validates_and_scales_frame() {
        let topo = GraphTopology {
            global_layers: vec![GlobalLayerBinding {
                attend_node: 0,
                k_kept: Some(0),
                v_kept: Some(1),
                num_kv_heads: 2,
                head_dim: 256,
            }],
            sliding_layers: 0,
            sliding_kept: Vec::new(),
            sliding_k_rope: Vec::new(),
            recurrent_ops: 30,
            shared_global_layers: 0,
        };
        let cfg = build_config(
            &topo,
            OperatingMode::FieldAndOrbital,
            4096,
            64,
            10_000_000.0,
            RopeLayout::RotateHalf,
        )
        .expect("valid 4096 config");
        assert_eq!(cfg.num_global_layers, 1);
        assert_eq!(cfg.rotary_dim, 64);
        assert!(cfg.max_frame_slots() <= 4096);

        let nope_cfg = build_config(
            &topo,
            OperatingMode::FieldAndOrbital,
            2048,
            0,
            1_000_000.0,
            RopeLayout::RotateHalf,
        )
        .expect("valid NOPE config");
        assert_eq!(nope_cfg.rotary_dim, 0);
    }
}
