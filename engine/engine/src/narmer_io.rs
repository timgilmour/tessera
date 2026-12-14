//! Kept-KV row I/O and scratch-slot helpers for `narmer` integration.
//!
//! Reads and writes dense linear BF16/F32 kept KV rows on GPU buffers via `Held::download`
//! and `Held::upload_at`, resets recurrent slot states for ephemeral Slot 1 rehydration,
//! and computes per-token negative log-likelihood surprisals for orbital write gating.

use crate::sample::Sampler;
use crate::{Engine, Error, Hooks, Row, TokenLogprob, VisualPrompt};
use tessera_graph::Graph;
use tessera_lower::Slot;

/// Opaque snapshot of a slot's recurrent/short-conv kept buffers (`context <= 16`).
pub struct SlotRecurrentSnapshot(Vec<(Slot, usize, Vec<u8>)>);

/// Reusable host staging buffers for planar kept-KV downloads/uploads (eliminates repeated
/// multi-MB `mmap`/`munmap` TLB shootdowns across compactions).
#[derive(Default)]
pub struct NarmerIoScratch {
    raw_k: Vec<Vec<u8>>,
    raw_v: Vec<Vec<u8>>,
    pub layer_k: Vec<Vec<f32>>,
    pub layer_v: Vec<Vec<f32>>,
    enc_k: Vec<Vec<u8>>,
    enc_v: Vec<Vec<u8>>,
}

impl NarmerIoScratch {
    pub fn new(n_layers: usize) -> Self {
        Self {
            raw_k: vec![Vec::new(); n_layers],
            raw_v: vec![Vec::new(); n_layers],
            layer_k: vec![Vec::new(); n_layers],
            layer_v: vec![Vec::new(); n_layers],
            enc_k: vec![Vec::new(); n_layers],
            enc_v: vec![Vec::new(); n_layers],
        }
    }

    fn ensure_layers(&mut self, n: usize) {
        if self.raw_k.len() < n {
            self.raw_k.resize_with(n, Vec::new);
            self.raw_v.resize_with(n, Vec::new);
            self.layer_k.resize_with(n, Vec::new);
            self.layer_v.resize_with(n, Vec::new);
            self.enc_k.resize_with(n, Vec::new);
            self.enc_v.resize_with(n, Vec::new);
        }
    }
}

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

    /// Downloads `[start_pos .. start_pos + count)` across all `(k_kept, v_kept)` global layer pairs
    /// into reusable `scratch.layer_k` / `scratch.layer_v` buffers (zero per-compaction mmap/munmap).
    pub fn read_kept_layers_planar_f32_into(
        &mut self,
        kv_pairs: &[(u32, u32)],
        slot_id: u32,
        start_pos: usize,
        count: usize,
        scratch: &mut NarmerIoScratch,
    ) -> Result<(), Error> {
        let n_layers = kv_pairs.len();
        scratch.ensure_layers(n_layers);
        if count == 0 || n_layers == 0 {
            for l in 0..n_layers {
                scratch.layer_k[l].clear();
                scratch.layer_v[l].clear();
            }
            return Ok(());
        }
        self.runner.check_ready()?;
        let mut meta_info: Vec<(&'static str, usize)> = Vec::with_capacity(n_layers);
        for (l, &(kk, vk)) in kv_pairs.iter().enumerate() {
            let k_meta = self.kept_row_meta(kk).ok_or(Error::RowPlace)?;
            let v_meta = self.kept_row_meta(vk).ok_or(Error::RowPlace)?;
            if slot_id >= k_meta.slots
                || slot_id >= v_meta.slots
                || start_pos + count > k_meta.context as usize
                || start_pos + count > v_meta.context as usize
            {
                return Err(Error::RowPlace);
            }
            let width = k_meta.width as usize;
            let row_base = (slot_id as usize) * (k_meta.context as usize) + start_pos;
            let k_off = k_meta.slot.form.offset(row_base * width);
            let k_len = k_meta.slot.form.bytes(count * width);
            let v_off = v_meta.slot.form.offset(row_base * width);
            let v_len = v_meta.slot.form.bytes(count * width);

            if scratch.raw_k[l].len() < k_len {
                scratch.raw_k[l].resize(k_len, 0);
            }
            if scratch.raw_v[l].len() < v_len {
                scratch.raw_v[l].resize(v_len, 0);
            }
            self.runner
                .held()
                .download(k_meta.slot, k_off, &mut scratch.raw_k[l][..k_len])?;
            self.runner
                .held()
                .download(v_meta.slot, v_off, &mut scratch.raw_v[l][..v_len])?;
            meta_info.push((k_meta.form, count * width));
        }

        let decode_into = |raw: &[u8], form: &'static str, elems: usize, out: &mut Vec<f32>| -> Result<(), Error> {
            out.clear();
            out.reserve(elems);
            match form {
                "bf16" => {
                    let spare = out.spare_capacity_mut();
                    let mut i = 0usize;
                    let mut chunks = raw[..elems * 2].chunks_exact(16);
                    for c in &mut chunks {
                        for k in 0..8 {
                            let bits = u16::from_le_bytes([c[k * 2], c[k * 2 + 1]]);
                            spare[i + k].write(bf16_to_f32(bits));
                        }
                        i += 8;
                    }
                    for c in chunks.remainder().chunks_exact(2) {
                        spare[i].write(bf16_to_f32(u16::from_le_bytes([c[0], c[1]])));
                        i += 1;
                    }
                    unsafe { out.set_len(elems) };
                }
                "f32" => {
                    let spare = out.spare_capacity_mut();
                    for (dst, chunk) in spare.iter_mut().zip(raw[..elems * 4].chunks_exact(4)) {
                        dst.write(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                    }
                    unsafe { out.set_len(elems) };
                }
                _ => return Err(Error::Rows),
            }
            Ok(())
        };

        let raw_k = &scratch.raw_k[..n_layers];
        let raw_v = &scratch.raw_v[..n_layers];
        let layer_k = &mut scratch.layer_k[..n_layers];
        let layer_v = &mut scratch.layer_v[..n_layers];

        if count < 128 {
            for l in 0..n_layers {
                let (form, elems) = meta_info[l];
                decode_into(&raw_k[l], form, elems, &mut layer_k[l])?;
                decode_into(&raw_v[l], form, elems, &mut layer_v[l])?;
            }
        } else {
            let results: Vec<Result<(), Error>> = std::thread::scope(|s| {
                let handles: Vec<_> = raw_k
                    .iter()
                    .zip(raw_v.iter())
                    .zip(layer_k.iter_mut().zip(layer_v.iter_mut()))
                    .zip(meta_info.iter())
                    .map(|(((rk, rv), (lk, lv)), &(form, elems))| {
                        s.spawn(move || {
                            decode_into(rk, form, elems, lk)?;
                            decode_into(rv, form, elems, lv)?;
                            Ok(())
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for r in results {
                r?;
            }
        }
        Ok(())
    }

    /// Encodes `[start_slot .. n_slots)` into reusable `scratch` buffers and uploads to GPU.
    pub fn write_kept_layers_from_f32_scratch(
        &mut self,
        kv_pairs: &[(u32, u32)],
        slot_id: u32,
        start_slot: usize,
        n_slots: usize,
        layer_k: &[Vec<f32>],
        layer_v: &[Vec<f32>],
        scratch: &mut NarmerIoScratch,
    ) -> Result<(), Error> {
        let n_layers = kv_pairs.len();
        if n_layers == 0 || start_slot >= n_slots {
            return Ok(());
        }
        scratch.ensure_layers(n_layers);
        self.runner.check_ready()?;
        let mut metas = Vec::with_capacity(n_layers);
        for &(kk, vk) in kv_pairs {
            let km = self.kept_row_meta(kk).ok_or(Error::RowPlace)?;
            let vm = self.kept_row_meta(vk).ok_or(Error::RowPlace)?;
            if slot_id >= km.slots
                || slot_id >= vm.slots
                || n_slots > km.context as usize
                || n_slots > vm.context as usize
            {
                return Err(Error::RowPlace);
            }
            metas.push((km, vm));
        }

        let encode_into = |data: &[f32], form: &'static str, buf: &mut Vec<u8>| -> Result<usize, Error> {
            match form {
                "bf16" => {
                    let byte_len = data.len() * 2;
                    buf.clear();
                    buf.reserve(byte_len);
                    let spare = buf.spare_capacity_mut();
                    for (idx, &v) in data.iter().enumerate() {
                        let b = f32_to_bf16(v).to_le_bytes();
                        spare[idx * 2].write(b[0]);
                        spare[idx * 2 + 1].write(b[1]);
                    }
                    unsafe { buf.set_len(byte_len) };
                    Ok(byte_len)
                }
                "f32" => {
                    let byte_len = data.len() * 4;
                    buf.clear();
                    buf.reserve(byte_len);
                    let spare = buf.spare_capacity_mut();
                    for (idx, &v) in data.iter().enumerate() {
                        let b = v.to_le_bytes();
                        for k in 0..4 {
                            spare[idx * 4 + k].write(b[k]);
                        }
                    }
                    unsafe { buf.set_len(byte_len) };
                    Ok(byte_len)
                }
                _ => Err(Error::Rows),
            }
        };

        let n_rows = n_slots - start_slot;
        let enc_k = &mut scratch.enc_k[..n_layers];
        let enc_v = &mut scratch.enc_v[..n_layers];
        if n_rows < 128 {
            for l in 0..n_layers {
                let width = metas[l].0.width as usize;
                let off = start_slot * width;
                let end = n_slots * width;
                encode_into(&layer_k[l][off..end], metas[l].0.form, &mut enc_k[l])?;
                encode_into(&layer_v[l][off..end], metas[l].1.form, &mut enc_v[l])?;
            }
        } else {
            let results: Vec<Result<(), Error>> = std::thread::scope(|s| {
                let handles: Vec<_> = enc_k
                    .iter_mut()
                    .zip(enc_v.iter_mut())
                    .enumerate()
                    .map(|(l, (ek, ev))| {
                        let width = metas[l].0.width as usize;
                        let k_form = metas[l].0.form;
                        let v_form = metas[l].1.form;
                        let off = start_slot * width;
                        let end = n_slots * width;
                        let ks = &layer_k[l][off..end];
                        let vs = &layer_v[l][off..end];
                        s.spawn(move || {
                            encode_into(ks, k_form, ek)?;
                            encode_into(vs, v_form, ev)?;
                            Ok(())
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for r in results {
                r?;
            }
        }

        for l in 0..n_layers {
            let (km, vm) = metas[l];
            let width = km.width as usize;
            let row_base = (slot_id as usize) * (km.context as usize) + start_slot;
            let k_off = km.slot.form.offset(row_base * width);
            let v_off = vm.slot.form.offset(row_base * width);
            self.runner.held_mut().upload_at(km.slot, k_off, &enc_k[l])?;
            self.runner.held_mut().upload_at(vm.slot, v_off, &enc_v[l])?;
        }
        Ok(())
    }

    /// Downloads `[start_pos .. start_pos + count)` across all `(k_kept, v_kept)` global layer pairs
    /// on `slot_id` and converts BF16/F32 -> F32 in parallel across layers (zero per-token transpose).
    pub fn read_kept_layers_planar_f32(
        &mut self,
        kv_pairs: &[(u32, u32)],
        slot_id: u32,
        start_pos: usize,
        count: usize,
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>), Error> {
        let n_layers = kv_pairs.len();
        if count == 0 || n_layers == 0 {
            return Ok((vec![Vec::new(); n_layers], vec![Vec::new(); n_layers]));
        }
        self.runner.check_ready()?;
        let mut raw_pairs: Vec<(Vec<u8>, Vec<u8>, &'static str, usize)> =
            Vec::with_capacity(n_layers);
        for &(kk, vk) in kv_pairs {
            let k_meta = self.kept_row_meta(kk).ok_or(Error::RowPlace)?;
            let v_meta = self.kept_row_meta(vk).ok_or(Error::RowPlace)?;
            if slot_id >= k_meta.slots
                || slot_id >= v_meta.slots
                || start_pos + count > k_meta.context as usize
                || start_pos + count > v_meta.context as usize
            {
                return Err(Error::RowPlace);
            }
            let width = k_meta.width as usize;
            let row_base = (slot_id as usize) * (k_meta.context as usize) + start_pos;
            let k_off = k_meta.slot.form.offset(row_base * width);
            let k_len = k_meta.slot.form.bytes(count * width);
            let v_off = v_meta.slot.form.offset(row_base * width);
            let v_len = v_meta.slot.form.bytes(count * width);

            let mut k_raw = vec![0u8; k_len];
            let mut v_raw = vec![0u8; v_len];
            self.runner.held().download(k_meta.slot, k_off, &mut k_raw)?;
            self.runner.held().download(v_meta.slot, v_off, &mut v_raw)?;
            raw_pairs.push((k_raw, v_raw, k_meta.form, count * width));
        }

        let decode = |raw: &[u8], form: &'static str, elems: usize| -> Result<Vec<f32>, Error> {
            let mut out = Vec::with_capacity(elems);
            match form {
                "bf16" => {
                    let spare = out.spare_capacity_mut();
                    let mut i = 0usize;
                    let mut chunks = raw.chunks_exact(16);
                    for c in &mut chunks {
                        for k in 0..8 {
                            let bits = u16::from_le_bytes([c[k * 2], c[k * 2 + 1]]);
                            spare[i + k].write(bf16_to_f32(bits));
                        }
                        i += 8;
                    }
                    for c in chunks.remainder().chunks_exact(2) {
                        spare[i].write(bf16_to_f32(u16::from_le_bytes([c[0], c[1]])));
                        i += 1;
                    }
                    unsafe { out.set_len(elems) };
                }
                "f32" => {
                    let spare = out.spare_capacity_mut();
                    for (dst, chunk) in spare.iter_mut().zip(raw.chunks_exact(4)) {
                        dst.write(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                    }
                    unsafe { out.set_len(elems) };
                }
                _ => return Err(Error::Rows),
            }
            Ok(out)
        };

        let decoded: Vec<Result<(Vec<f32>, Vec<f32>), Error>> = if count < 128 {
            raw_pairs
                .iter()
                .map(|(kr, vr, form, elems)| Ok((decode(kr, *form, *elems)?, decode(vr, *form, *elems)?)))
                .collect()
        } else {
            std::thread::scope(|s| {
                let handles: Vec<_> = raw_pairs
                    .iter()
                    .map(|(kr, vr, form, elems)| {
                        let form = *form;
                        let elems = *elems;
                        s.spawn(move || Ok((decode(kr, form, elems)?, decode(vr, form, elems)?)))
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            })
        };

        let mut layer_k = Vec::with_capacity(n_layers);
        let mut layer_v = Vec::with_capacity(n_layers);
        for res in decoded {
            let (k, v) = res?;
            layer_k.push(k);
            layer_v.push(v);
        }
        Ok((layer_k, layer_v))
    }

    /// Encodes `[start_slot .. n_slots)` across all `(k_kept, v_kept)` global layer pairs in parallel
    /// and uploads directly into `slot_id` starting at `start_slot` (skipping immutable anchor rows).
    pub fn write_kept_layers_from_f32(
        &mut self,
        kv_pairs: &[(u32, u32)],
        slot_id: u32,
        start_slot: usize,
        n_slots: usize,
        layer_k: &[Vec<f32>],
        layer_v: &[Vec<f32>],
    ) -> Result<(), Error> {
        let n_layers = kv_pairs.len();
        if n_layers == 0 || start_slot >= n_slots {
            return Ok(());
        }
        self.runner.check_ready()?;
        let mut metas = Vec::with_capacity(n_layers);
        for &(kk, vk) in kv_pairs {
            let km = self.kept_row_meta(kk).ok_or(Error::RowPlace)?;
            let vm = self.kept_row_meta(vk).ok_or(Error::RowPlace)?;
            if slot_id >= km.slots
                || slot_id >= vm.slots
                || n_slots > km.context as usize
                || n_slots > vm.context as usize
            {
                return Err(Error::RowPlace);
            }
            metas.push((km, vm));
        }

        let encode = |data: &[f32], form: &'static str| -> Result<Vec<u8>, Error> {
            match form {
                "bf16" => {
                    let byte_len = data.len() * 2;
                    let mut buf = Vec::with_capacity(byte_len);
                    let spare = buf.spare_capacity_mut();
                    for (idx, &v) in data.iter().enumerate() {
                        let b = f32_to_bf16(v).to_le_bytes();
                        spare[idx * 2].write(b[0]);
                        spare[idx * 2 + 1].write(b[1]);
                    }
                    unsafe { buf.set_len(byte_len) };
                    Ok(buf)
                }
                "f32" => {
                    let byte_len = data.len() * 4;
                    let mut buf = Vec::with_capacity(byte_len);
                    let spare = buf.spare_capacity_mut();
                    for (idx, &v) in data.iter().enumerate() {
                        let b = v.to_le_bytes();
                        for k in 0..4 {
                            spare[idx * 4 + k].write(b[k]);
                        }
                    }
                    unsafe { buf.set_len(byte_len) };
                    Ok(buf)
                }
                _ => Err(Error::Rows),
            }
        };

        let n_rows = n_slots - start_slot;
        let encoded: Vec<Result<(Vec<u8>, Vec<u8>), Error>> = if n_rows < 128 {
            (0..n_layers)
                .map(|l| {
                    let width = metas[l].0.width as usize;
                    let k_form = metas[l].0.form;
                    let v_form = metas[l].1.form;
                    let off = start_slot * width;
                    let end = n_slots * width;
                    Ok((
                        encode(&layer_k[l][off..end], k_form)?,
                        encode(&layer_v[l][off..end], v_form)?,
                    ))
                })
                .collect()
        } else {
            std::thread::scope(|s| {
                let handles: Vec<_> = (0..n_layers)
                    .map(|l| {
                        let width = metas[l].0.width as usize;
                        let k_form = metas[l].0.form;
                        let v_form = metas[l].1.form;
                        let off = start_slot * width;
                        let end = n_slots * width;
                        let ks = &layer_k[l][off..end];
                        let vs = &layer_v[l][off..end];
                        s.spawn(move || Ok((encode(ks, k_form)?, encode(vs, v_form)?)))
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            })
        };

        for (l, res) in encoded.into_iter().enumerate() {
            let (k_bytes, v_bytes) = res?;
            let (km, vm) = metas[l];
            let width = km.width as usize;
            let row_base = (slot_id as usize) * (km.context as usize) + start_slot;
            let k_off = km.slot.form.offset(row_base * width);
            let v_off = vm.slot.form.offset(row_base * width);
            self.runner.held_mut().upload_at(km.slot, k_off, &k_bytes)?;
            self.runner.held_mut().upload_at(vm.slot, v_off, &v_bytes)?;
        }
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

    /// Captures all recurrent/short-conv kept buffers (`context <= 16`) for `slot_id`
    /// so a cached prefix (e.g. Slot-1 system prompt) can be restored without re-prefilling.
    pub fn capture_slot_recurrent(
        &mut self,
        slot_id: u32,
    ) -> Result<SlotRecurrentSnapshot, Error> {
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
        let mut out = Vec::with_capacity(slices.len());
        for (slot, off, len) in slices {
            let mut buf = vec![0u8; len];
            self.runner.held().download(slot, off, &mut buf)?;
            out.push((slot, off, buf));
        }
        Ok(SlotRecurrentSnapshot(out))
    }

    /// Restores a previously captured recurrent/short-conv snapshot onto its GPU slots.
    pub fn restore_slot_recurrent(
        &mut self,
        snapshot: &SlotRecurrentSnapshot,
    ) -> Result<(), Error> {
        self.runner.check_ready()?;
        for (slot, off, buf) in &snapshot.0 {
            self.runner.held_mut().upload_at(*slot, *off, buf)?;
        }
        Ok(())
    }

    /// Shifts trailing sliding-window K/V ring rows on `slot_id` when Narmer compaction
    /// rewinds the slot's logical cursor from `old_pos` to `new_pos`.
    /// Shifts sliding-window ring buffers so the last `keep` rows end at `new_pos`,
    /// rotating K-ring keys by `new_pos - old_pos` when `sliding_k_rope` supplies RoPE metadata.
    pub fn shift_sliding_rings(
        &mut self,
        sliding_kept: &[(u32, usize)],
        sliding_k_rope: &[(u32, f32, usize, bool)],
        slot_id: u32,
        old_pos: usize,
        new_pos: usize,
    ) -> Result<(), Error> {
        if sliding_kept.is_empty() || old_pos == new_pos || old_pos == 0 || new_pos == 0 {
            return Ok(());
        }
        self.runner.check_ready()?;
        let delta_pos = (new_pos as isize - old_pos as isize) as f32;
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
            let rope_info = sliding_k_rope
                .iter()
                .find(|&&(idx, _, _, _)| idx == kept_idx)
                .copied();
            let old_first = (old_pos - keep) % ring;
            let new_first = (new_pos - keep) % ring;
            if old_first == new_first && rope_info.is_none() {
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

            // Re-phase RoPE on sliding-window K keys by `delta = new_pos - old_pos`.
            if let Some((_, theta, head_dim, adjacent)) = rope_info
                && theta > 0.0
                && head_dim >= 2
                && width.is_multiple_of(head_dim)
            {
                let half = head_dim / 2;
                let mut sin_a = Vec::with_capacity(half);
                let mut cos_a = Vec::with_capacity(half);
                let theta64 = f64::from(theta);
                let denom = head_dim as f64;
                for k in 0..half {
                    let inv_f = (1.0 / theta64.powf((2 * k) as f64 / denom)) as f32;
                    let (s, c) = (delta_pos * inv_f).sin_cos();
                    sin_a.push(s);
                    cos_a.push(c);
                }
                let n_heads = width / head_dim;
                if meta.form == "bf16" {
                    for row in 0..keep {
                        let rbase = row * row_bytes;
                        for h in 0..n_heads {
                            let hbase = rbase + h * head_dim * 2;
                            for k in 0..half {
                                let (i0, i1) = if adjacent {
                                    (hbase + 2 * k * 2, hbase + (2 * k + 1) * 2)
                                } else {
                                    (hbase + k * 2, hbase + (k + half) * 2)
                                };
                                let lo = bf16_to_f32(u16::from_le_bytes([tmp[i0], tmp[i0 + 1]]));
                                let hi = bf16_to_f32(u16::from_le_bytes([tmp[i1], tmp[i1 + 1]]));
                                let s = sin_a[k];
                                let c = cos_a[k];
                                let r0 = f32_to_bf16(lo * c - hi * s).to_le_bytes();
                                let r1 = f32_to_bf16(hi * c + lo * s).to_le_bytes();
                                tmp[i0] = r0[0];
                                tmp[i0 + 1] = r0[1];
                                tmp[i1] = r1[0];
                                tmp[i1 + 1] = r1[1];
                            }
                        }
                    }
                } else if meta.form == "f32" {
                    for row in 0..keep {
                        let rbase = row * row_bytes;
                        for h in 0..n_heads {
                            let hbase = rbase + h * head_dim * 4;
                            for k in 0..half {
                                let (i0, i1) = if adjacent {
                                    (hbase + 2 * k * 4, hbase + (2 * k + 1) * 4)
                                } else {
                                    (hbase + k * 4, hbase + (k + half) * 4)
                                };
                                let lo = f32::from_le_bytes([
                                    tmp[i0],
                                    tmp[i0 + 1],
                                    tmp[i0 + 2],
                                    tmp[i0 + 3],
                                ]);
                                let hi = f32::from_le_bytes([
                                    tmp[i1],
                                    tmp[i1 + 1],
                                    tmp[i1 + 2],
                                    tmp[i1 + 3],
                                ]);
                                let s = sin_a[k];
                                let c = cos_a[k];
                                let r0 = (lo * c - hi * s).to_le_bytes();
                                let r1 = (hi * c + lo * s).to_le_bytes();
                                tmp[i0..i0 + 4].copy_from_slice(&r0);
                                tmp[i1..i1 + 4].copy_from_slice(&r1);
                            }
                        }
                    }
                }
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
