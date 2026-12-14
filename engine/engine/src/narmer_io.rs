//! Kept-KV row I/O and scratch-slot helpers for `narmer` integration.
//!
//! Reads and writes dense linear BF16/F32 kept KV rows on GPU buffers via `Held::download`
//! and `Held::upload_at`, resets recurrent slot states for ephemeral Slot 1 rehydration,
//! and computes per-token negative log-likelihood surprisals for orbital write gating.

use crate::sample::Sampler;
use crate::{Engine, Error, Hooks, Row, TokenLogprob, VisualPrompt};
use tessera_graph::Graph;
use tessera_lower::Slot;

/// Metadata for one kept KV buffer in the active lowered plan.
#[derive(Clone, Copy, Debug)]
pub struct KeptRowMeta {
    pub slot: Slot,
    pub slots: u32,
    pub context: u32,
    pub width: u32,
    pub form: &'static str,
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
fn f32_to_bf16(val: f32) -> u16 {
    let bits = val.to_bits();
    // NaN preservation
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    // Round-to-nearest-even
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

impl Engine {
    /// Returns the loaded model's IR `Graph`.
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Returns `(slot, slots, context, width, form)` for kept tensor `kept_idx` in the active plan.
    pub fn kept_row_meta(&self, kept_idx: u32) -> Option<KeptRowMeta> {
        let plan = self.runner.plan();
        plan.kept
            .iter()
            .zip(&plan.kept_info)
            .find(|((idx, _), _)| *idx == kept_idx)
            .map(|((_, slot), info)| KeptRowMeta {
                slot: *slot,
                slots: info.slots,
                context: info.context,
                width: info.width,
                form: slot.form.name(),
            })
    }

    /// Downloads `count` consecutive KV rows `[start_pos .. start_pos + count)` from `kept_idx`
    /// on `slot_id` (linear kept layout) and converts BF16/F32 to `Vec<f32>`.
    pub fn read_kept_rows_f32(
        &mut self,
        kept_idx: u32,
        slot_id: u32,
        start_pos: usize,
        count: usize,
    ) -> Result<Vec<f32>, Error> {
        if count == 0 {
            return Ok(Vec::new());
        }
        self.runner.check_ready()?;
        let meta = self.kept_row_meta(kept_idx).ok_or(Error::RowPlace)?;
        if slot_id >= meta.slots || start_pos + count > meta.context as usize {
            return Err(Error::RowPlace);
        }
        let width = meta.width as usize;
        let row_base = (slot_id as usize) * (meta.context as usize) + start_pos;
        let byte_off = meta.slot.form.offset(row_base * width);
        let byte_len = meta.slot.form.bytes(count * width);

        let mut raw = vec![0u8; byte_len];
        self.runner.held().download(meta.slot, byte_off, &mut raw)?;

        let elems = count * width;
        let mut out = Vec::with_capacity(elems);
        match meta.form {
            "bf16" => {
                for chunk in raw.chunks_exact(2) {
                    out.push(bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
                }
            }
            "f32" => {
                for chunk in raw.chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
            }
            _ => return Err(Error::Rows),
        }
        Ok(out)
    }

    /// Encodes `data` (`count * width` floats) to BF16/F32 and uploads into `kept_idx`
    /// on `slot_id` starting at `start_pos` (linear kept layout).
    pub fn write_kept_rows_f32(
        &mut self,
        kept_idx: u32,
        slot_id: u32,
        start_pos: usize,
        data: &[f32],
    ) -> Result<(), Error> {
        if data.is_empty() {
            return Ok(());
        }
        self.runner.check_ready()?;
        let meta = self.kept_row_meta(kept_idx).ok_or(Error::RowPlace)?;
        let width = meta.width as usize;
        if width == 0 || !data.len().is_multiple_of(width) {
            return Err(Error::Rows);
        }
        let count = data.len() / width;
        if slot_id >= meta.slots || start_pos + count > meta.context as usize {
            return Err(Error::RowPlace);
        }
        let row_base = (slot_id as usize) * (meta.context as usize) + start_pos;
        let byte_off = meta.slot.form.offset(row_base * width);

        let raw: Vec<u8> = match meta.form {
            "bf16" => {
                let mut buf = Vec::with_capacity(data.len() * 2);
                for &v in data {
                    buf.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
                buf
            }
            "f32" => {
                let mut buf = Vec::with_capacity(data.len() * 4);
                for &v in data {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                buf
            }
            _ => return Err(Error::Rows),
        };
        self.runner
            .held_mut()
            .upload_at(meta.slot, byte_off, &raw)?;
        Ok(())
    }

    /// Zeros all recurrent and short-conv kept buffers (`context <= 16`: DeltaNet, Conv, SSM)
    /// for `slot_id` so an ephemeral scratch slot starts clean at pos 0.
    pub fn reset_slot_recurrent(&mut self, slot_id: u32) -> Result<(), Error> {
        self.runner.check_ready()?;
        let slices: Vec<(Slot, usize, usize)> = {
            let plan = self.runner.plan();
            plan.kept
                .iter()
                .zip(&plan.kept_info)
                .filter(|(_, info)| info.context <= 16 && slot_id < info.slots)
                .filter_map(|(&(_, s), info)| {
                    let stride = (info.context as usize).max(1) * (info.width as usize);
                    let off = s.form.offset(slot_id as usize * stride);
                    let len = s.form.bytes(stride);
                    (len > 0).then_some((s, off, len))
                })
                .collect()
        };
        let max_len = slices.iter().map(|&(_, _, len)| len).max().unwrap_or(0);
        let zeros = vec![0u8; max_len];
        for (slot, off, len) in slices {
            self.runner.held_mut().upload_at(slot, off, &zeros[..len])?;
        }
        Ok(())
    }

    /// Shifts trailing sliding-window K/V ring rows on `slot_id` when Narmer compaction
    /// rewinds the slot's logical cursor from `old_pos` to `new_pos`.
    pub fn shift_sliding_rings(
        &mut self,
        sliding_kept: &[(u32, usize)],
        slot_id: u32,
        old_pos: usize,
        new_pos: usize,
    ) -> Result<(), Error> {
        if sliding_kept.is_empty() || old_pos == new_pos || old_pos == 0 || new_pos == 0 {
            return Ok(());
        }
        self.runner.check_ready()?;
        for &(kept_idx, window_len) in sliding_kept {
            let Some(meta) = self.kept_row_meta(kept_idx) else {
                continue;
            };
            let ring = meta.context as usize;
            let width = meta.width as usize;
            if slot_id >= meta.slots || ring == 0 || width == 0 {
                continue;
            }
            let keep = window_len.min(ring).min(old_pos).min(new_pos);
            if keep == 0 {
                continue;
            }
            let old_first = (old_pos - keep) % ring;
            let new_first = (new_pos - keep) % ring;
            if old_first == new_first {
                continue;
            }
            let slot_base = (slot_id as usize) * ring;
            let row_bytes = meta.slot.form.bytes(width);
            let mut tmp = vec![0u8; keep * row_bytes];

            // Download contiguous wrapped slice(s) from [old_first .. old_first + keep) mod ring.
            let r1 = keep.min(ring - old_first);
            let off1 = meta.slot.form.offset((slot_base + old_first) * width);
            self.runner
                .held()
                .download(meta.slot, off1, &mut tmp[..r1 * row_bytes])?;
            if r1 < keep {
                let off2 = meta.slot.form.offset(slot_base * width);
                self.runner
                    .held()
                    .download(meta.slot, off2, &mut tmp[r1 * row_bytes..])?;
            }

            // Upload into [new_first .. new_first + keep) mod ring.
            let w1 = keep.min(ring - new_first);
            let woff1 = meta.slot.form.offset((slot_base + new_first) * width);
            self.runner
                .held_mut()
                .upload_at(meta.slot, woff1, &tmp[..w1 * row_bytes])?;
            if w1 < keep {
                let woff2 = meta.slot.form.offset(slot_base * width);
                self.runner
                    .held_mut()
                    .upload_at(meta.slot, woff2, &tmp[w1 * row_bytes..])?;
            }
        }
        Ok(())
    }

    /// Sets or clears visual embeddings attached to `slot_id`.
    pub fn set_slot_visual_narmer(&mut self, slot_id: u32, visual: Option<VisualPrompt>) {
        self.set_slot_visual(slot_id, visual);
    }

    /// Runs a headless prefill launch appending KV/recurrent state for `rows`.
    pub fn prefill_rows_only(&mut self, rows: &[Row]) -> Result<(), Error> {
        self.fill_local(rows)
    }

    /// Runs `rows` and returns the greedy argmax token after the final row.
    pub fn step_last_greedy(&mut self, rows: &[Row]) -> Result<u32, Error> {
        let last = [rows.len().checked_sub(1).ok_or(Error::Rows)? as u32];
        let ids = self.launch_local(rows, &last, crate::Head::Full(None), false, false)?.0;
        ids.into_iter().next().ok_or(Error::Rows)
    }

    /// Runs `rows` and draws the next token using `sampler` (zero-logit fast path when greedy).
    pub fn step_last_sample(
        &mut self,
        rows: &[Row],
        sampler: &mut Sampler,
        stop: &[u32],
        min_left: usize,
        top_n: Option<usize>,
    ) -> Result<(u32, Option<TokenLogprob>), Error> {
        if sampler.greedy() && top_n.is_none() && min_left == 0 && !sampler.bound() {
            let id = self.step_last_greedy(rows)?;
            return Ok((id, None));
        }
        let last = [rows.len().checked_sub(1).ok_or(Error::Rows)? as u32];
        let (mut logits, _, _) = self.logits_local(rows, &last, false, false)?;
        let (id, lp) = sampler.draw_lp_held(&mut logits, None, &[], (stop, min_left), top_n);
        Ok((id, lp))
    }

    /// Runs `rows`, returning `(next_greedy_token, per_token_nlls)` where `per_token_nlls[i]`
    /// is `-ln p(rows[i + 1].token | rows[..=i])` for `i < rows.len() - 1` (plus `0.0` for pos 0).
    pub fn prefill_with_surprisals(&mut self, rows: &[Row]) -> Result<(u32, Vec<f32>), Error> {
        if rows.is_empty() {
            return Err(Error::Rows);
        }
        let n = rows.len();
        // Sample at most 64 evenly spaced positions + final row to keep logits download tiny.
        let step = (n / 64).max(1);
        let mut picks: Vec<u32> = (0..n).step_by(step).map(|i| i as u32).collect();
        if *picks.last().unwrap_or(&0) != (n - 1) as u32 {
            picks.push((n - 1) as u32);
        }
        let (logits, vocab, _) = self.logits_local(rows, &picks, false, false)?;
        let mut nlls = vec![0.0_f32; n];
        let mut next_tok = 0u32;

        for (pi, &row_idx) in picks.iter().enumerate() {
            let row_logits = &logits[pi * vocab..(pi + 1) * vocab];
            let mut max_v = f32::NEG_INFINITY;
            let mut argmax = 0u32;
            for (vid, &val) in row_logits.iter().enumerate() {
                if val > max_v {
                    max_v = val;
                    argmax = vid as u32;
                }
            }
            let r = row_idx as usize;
            if r + 1 == n {
                next_tok = argmax;
            } else {
                let target = rows[r + 1].token as usize;
                let lse = max_v
                    + row_logits
                        .iter()
                        .map(|&v| (v - max_v).exp())
                        .sum::<f32>()
                        .ln();
                let nll = if target < vocab {
                    (lse - row_logits[target]).max(0.0)
                } else {
                    0.0
                };
                // Fill the stride covered by this sample.
                let end = (r + 1 + step).min(n);
                for slot in &mut nlls[(r + 1)..end] {
                    *slot = nll;
                }
            }
        }
        Ok((next_tok, nlls))
    }
}
