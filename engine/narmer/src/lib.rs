//! Tessera adapter for `narmer`: automatic global-attention layer discovery from
//! `tessera_graph::Graph` and two-tier fixed-frame KV session integration.
//!
//! Sliding-window (`Mask::Back`) and recurrent (`Op::Delta`, `Op::Ssm`, `Op::Conv`) layers
//! already hold O(1) state and are automatically bypassed.

use std::collections::BTreeSet;
use std::io;
use std::path::Path;

use narmer_core::{
    NarmerConfig, NarmerSession, MaterializedFrame, OperatingMode, RehydrateJob,
    RehydratedToken, Rehydrator, RopeLayout, SessionInitError, SessionStats, TurnPrep,
};
use tessera_graph::{Graph, Mask, Op, Pairs, Stage};

pub use narmer_core;
pub use narmer_gpu;

/// One discovered global full-attention layer in a Tessera `Graph`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlobalLayerBinding {
    /// Index of the `Op::Attend` node in `Graph::nodes`.
    pub attend_node: usize,
    /// Kept-slot index for keys (`Graph::kept`), if directly bound.
    pub k_kept: Option<u32>,
    /// Kept-slot index for values (`Graph::kept`), if directly bound.
    pub v_kept: Option<u32>,
    /// Number of KV heads for this global layer.
    pub num_kv_heads: usize,
    /// Head dimension for this global layer.
    pub head_dim: usize,
}

/// Summary of global full-attention vs O(1) layers discovered from a `Graph`.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphTopology {
    /// Global causal attention layers managed by `narmer` (deduplicated by shared KV slot).
    pub global_layers: Vec<GlobalLayerBinding>,
    /// Number of sliding-window (`Mask::Back`) layers left untouched.
    pub sliding_layers: usize,
    /// Unique `(kept_idx, window_len)` pairs for sliding-window K/V buffers (shifted on compaction).
    pub sliding_kept: Vec<(u32, usize)>,
    /// RoPE metadata `(kept_idx, theta, head_dim, adjacent_pairs)` for sliding-window K buffers.
    pub sliding_k_rope: Vec<(u32, f32, usize, bool)>,
    /// Number of recurrent (`Op::Delta` / `Op::Ssm` / `Op::Conv`) ops left untouched.
    pub recurrent_ops: usize,
    /// Number of global layers sharing KV with an earlier global layer (e.g. Gemma 4 shared KV).
    pub shared_global_layers: usize,
}

/// Inspects a Tessera `Graph` and extracts all distinct global causal attention layers.
pub fn discover_global_layers(graph: &Graph) -> GraphTopology {
    let mut global_layers = Vec::new();
    let mut seen_k_kept = BTreeSet::new();
    let mut seen_sliding_kept = BTreeSet::new();
    let mut sliding_kept = Vec::new();
    let mut sliding_k_rope = Vec::new();
    let mut sliding_layers = 0usize;
    let mut recurrent_ops = 0usize;
    let mut shared_global_layers = 0usize;

    for (idx, node) in graph.nodes.iter().enumerate() {
        match &node.op {
            Op::Delta(_) | Op::Ssm(_) | Op::Conv(_) => {
                recurrent_ops += 1;
            }
            Op::Attend(att) => match att.mask {
                Mask::Back(back) => {
                    sliding_layers += 1;
                    let win = (back as usize).saturating_add(1);
                    for arg_idx in [1usize, 2usize] {
                        if let Some(k_idx) = node
                            .args
                            .get(arg_idx)
                            .and_then(|&id| find_kept_index(graph, id.0 as usize, 6))
                            && seen_sliding_kept.insert(k_idx)
                        {
                            sliding_kept.push((k_idx, win));
                            if arg_idx == 1
                                && let Some(arg_id) = node.args.get(1)
                                && let Some((theta, adjacent)) =
                                    find_rope_stage(graph, arg_id.0 as usize, 8)
                            {
                                let (_, hdim) = kv_shape_dims(graph, arg_id.0 as usize);
                                sliding_k_rope.push((k_idx, theta, hdim.max(2), adjacent));
                            }
                        }
                    }
                }
                Mask::Within(_) => {
                    sliding_layers += 1;
                }
                Mask::Causal | Mask::Packed { causal: true } => {
                    let k_kept = node
                        .args
                        .get(1)
                        .and_then(|&id| find_kept_index(graph, id.0 as usize, 6));
                    let v_kept = node
                        .args
                        .get(2)
                        .and_then(|&id| find_kept_index(graph, id.0 as usize, 6));

                    // Gemma 4 and similar architectures share KV tensors across multiple layers;
                    // narmer only allocates field state once per unique kept KV tensor.
                    if let Some(kk) = k_kept
                        && !seen_k_kept.insert(kk)
                    {
                        shared_global_layers += 1;
                        continue;
                    }

                    let (num_kv_heads, head_dim) = node
                        .args
                        .get(1)
                        .map(|&id| kv_shape_dims(graph, id.0 as usize))
                        .unwrap_or((1, 128));

                    global_layers.push(GlobalLayerBinding {
                        attend_node: idx,
                        k_kept,
                        v_kept,
                        num_kv_heads: num_kv_heads.max(1),
                        head_dim: head_dim.max(1),
                    });
                }
                Mask::Bidirectional | Mask::Packed { causal: false } => {}
            },
            _ => {}
        }
    }

    GraphTopology {
        global_layers,
        sliding_layers,
        sliding_kept,
        sliding_k_rope,
        recurrent_ops,
        shared_global_layers,
    }
}

/// Walks a short ancestor chain from a K tensor to locate any `Stage::Rope` op.
fn find_rope_stage(graph: &Graph, node_idx: usize, depth: usize) -> Option<(f32, bool)> {
    if depth == 0 || node_idx >= graph.nodes.len() {
        return None;
    }
    let node = &graph.nodes[node_idx];
    if let Op::Row(row) = &node.op {
        for stage in &row.0 {
            if let Stage::Rope { theta, pairs, .. } = stage {
                return Some((*theta, matches!(pairs, Pairs::Adjacent)));
            }
        }
    }
    for &arg in &node.args {
        if let Some(found) = find_rope_stage(graph, arg.0 as usize, depth - 1) {
            return Some(found);
        }
    }
    None
}

/// Walks a short ancestor chain from a K/V argument to locate its `Op::Append(idx)` source.
fn find_kept_index(graph: &Graph, node_idx: usize, depth: usize) -> Option<u32> {
    if depth == 0 || node_idx >= graph.nodes.len() {
        return None;
    }
    let node = &graph.nodes[node_idx];
    if let Op::Append(k_idx) = node.op {
        return Some(k_idx);
    }
    for &arg in &node.args {
        if let Some(found) = find_kept_index(graph, arg.0 as usize, depth - 1) {
            return Some(found);
        }
    }
    None
}

/// Extracts `(num_kv_heads, head_dim)` from a key tensor's trailing two shape dimensions.
fn kv_shape_dims(graph: &Graph, node_idx: usize) -> (usize, usize) {
    let dims = &graph.nodes[node_idx].ty.shape.0;
    if dims.len() < 2 {
        return (1, 128);
    }
    let eval = |expr: &tessera_graph::DimExpr| -> Option<usize> {
        expr.value(&graph.dims, &|_| None).map(|v| v as usize)
    };
    let head_dim = eval(&dims[dims.len() - 1]).unwrap_or(128);
    let num_kv_heads = eval(&dims[dims.len() - 2]).unwrap_or(1);
    (num_kv_heads, head_dim)
}

/// Builds a default `NarmerConfig` matched to a discovered `GraphTopology`.
pub fn config_for_topology(
    topo: &GraphTopology,
    rotary_dim: usize,
    rope_theta: f32,
    mode: OperatingMode,
) -> NarmerConfig {
    let num_global_layers = topo.global_layers.len().max(1);
    let first = topo.global_layers.first();
    let num_kv_heads = first.map_or(1, |l| l.num_kv_heads);
    let head_dim = first.map_or(128, |l| l.head_dim);
    let rot = rotary_dim.min(head_dim) & !1usize;

    NarmerConfig {
        mode,
        num_global_layers,
        num_kv_heads,
        head_dim,
        rotary_dim: rot,
        rope_layout: RopeLayout::RotateHalf,
        rope_theta,
        ..NarmerConfig::default()
    }
}

/// Formatted contextual prompt for Slot 1 prefix-reused KV rehydration in Tessera.
#[derive(Clone, Debug)]
pub struct RehydratePrompt {
    pub record_id: u64,
    /// Preceding context placed immediately after the cached system prompt prefix.
    pub prefix_context: String,
    /// Exact statement whose resulting K/V slice is extracted into `[recalled pool]`.
    pub target_statement: String,
    pub true_pos: u64,
    pub timestamp_day: i32,
}

impl RehydratePrompt {
    pub fn from_job(job: &RehydrateJob) -> Self {
        Self {
            record_id: job.record_id,
            prefix_context: job.prev_span.clone(),
            target_statement: job.statement.clone(),
            true_pos: job.true_pos,
            timestamp_day: job.timestamp_day,
        }
    }
}

/// Closure-backed `Rehydrator` adapter so Tessera's runner loop can supply Slot 1 K/V slices directly.
pub struct FnRehydrator<F> {
    f: F,
}

impl<F> FnRehydrator<F>
where
    F: FnMut(&RehydratePrompt) -> io::Result<Vec<RehydratedToken>>,
{
    pub fn new(f: F) -> Self {
        Self { f }
    }
}

impl<F> Rehydrator for FnRehydrator<F>
where
    F: FnMut(&RehydratePrompt) -> io::Result<Vec<RehydratedToken>>,
{
    fn rehydrate(&mut self, job: &RehydrateJob) -> io::Result<Vec<RehydratedToken>> {
        let prompt = RehydratePrompt::from_job(job);
        (self.f)(&prompt)
    }
}

/// Tessera-bound `narmer` session holding both the discovered `GraphTopology` and active state.
pub struct TesseraNarmer {
    topology: GraphTopology,
    session: NarmerSession,
    #[cfg(feature = "cuda")]
    gpu_compactor: Option<narmer_gpu::cuda::CudaFieldCompactor>,
}

impl TesseraNarmer {
    #[cfg(feature = "cuda")]
    fn init_gpu_compactor(cfg: &NarmerConfig) -> Option<narmer_gpu::cuda::CudaFieldCompactor> {
        if cfg.mode == OperatingMode::StreamingBaseline {
            return None;
        }
        let num_heads = cfg.num_global_layers * cfg.num_kv_heads;
        let max_wells = (cfg.gist_cap + cfg.bridge_cap).clamp(cfg.gist_cap + 64, 1024);
        narmer_gpu::cuda::CudaFieldCompactor::new(num_heads, max_wells, cfg.head_dim).ok()
    }

    pub fn from_graph(
        graph: &Graph,
        rotary_dim: usize,
        rope_theta: f32,
        mode: OperatingMode,
        spill_path: Option<&Path>,
    ) -> Result<Self, SessionInitError> {
        let topology = discover_global_layers(graph);
        let cfg = config_for_topology(&topology, rotary_dim, rope_theta, mode);
        #[cfg(feature = "cuda")]
        let gpu_compactor = Self::init_gpu_compactor(&cfg);
        let session = NarmerSession::new(cfg, spill_path)?;
        Ok(Self {
            topology,
            session,
            #[cfg(feature = "cuda")]
            gpu_compactor,
        })
    }

    /// Returns true when fused batched CUDA GPU compaction (`narmer-gpu`) is active.
    pub fn gpu_compaction_active(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.gpu_compactor.is_some()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    /// Pushes a planar KV batch and compacts via fused CUDA GPU kernels when available
    /// (falling back seamlessly to CPU `narmer-core` compaction otherwise).
    pub fn push_token_batch_planar_auto(
        &mut self,
        layer_ks: &[&[f32]],
        layer_vs: &[&[f32]],
        stored_positions: &[f32],
        token_ids: &[u32],
    ) {
        #[cfg(feature = "cuda")]
        if let Some(compactor) = self.gpu_compactor.as_mut() {
            self.session.push_token_batch_planar_deferred(
                layer_ks,
                layer_vs,
                stored_positions,
                token_ids,
            );
            if compactor.compact_field(self.session.field_mut()).is_err() {
                self.session.flush_bridges();
            }
            return;
        }
        self.session
            .push_token_batch_planar(layer_ks, layer_vs, stored_positions, token_ids);
    }

    /// Flushes any pending bridge tokens via fused CUDA GPU kernels when available.
    pub fn flush_bridges_auto(&mut self) {
        #[cfg(feature = "cuda")]
        if let Some(compactor) = self.gpu_compactor.as_mut() {
            if compactor.compact_field(self.session.field_mut()).is_err() {
                self.session.flush_bridges();
            }
            return;
        }
        self.session.flush_bridges();
    }

    pub fn topology(&self) -> &GraphTopology {
        &self.topology
    }

    pub fn session(&self) -> &NarmerSession {
        &self.session
    }

    pub fn session_mut(&mut self) -> &mut NarmerSession {
        &mut self.session
    }

    /// Returns the embedded ROCm/HIP kernel sources for Tessera's `hiprtc` cache.
    pub fn rocm_kernel_sources() -> (&'static str, &'static str) {
        (
            narmer_gpu::NARMER_COMMON_H,
            narmer_gpu::NARMER_HIP_SRC,
        )
    }

    /// Returns the embedded CUDA kernel sources for Tessera's `nvrtc` cache.
    pub fn cuda_kernel_sources() -> (&'static str, &'static str) {
        (
            narmer_gpu::NARMER_COMMON_H,
            narmer_gpu::NARMER_CUDA_SRC,
        )
    }

    pub fn begin_user_turn<F>(
        &mut self,
        user_text: &str,
        rehydrate: Option<F>,
    ) -> io::Result<TurnPrep>
    where
        F: FnMut(&RehydratePrompt) -> io::Result<Vec<RehydratedToken>>,
    {
        match rehydrate {
            Some(f) => {
                let mut adapter = FnRehydrator::new(f);
                self.session.begin_user_turn(user_text, Some(&mut adapter))
            }
            None => self.session.begin_user_turn(user_text, None),
        }
    }

    pub fn commit_user_turn_memory(
        &mut self,
        turn_text: &str,
        turn_start_true_pos: u64,
        timestamp_day: i32,
        token_surprisals: Option<&[f32]>,
        emit_freq_summary: bool,
    ) -> io::Result<usize> {
        self.session.commit_user_turn_memory(
            turn_text,
            turn_start_true_pos,
            timestamp_day,
            token_surprisals,
            emit_freq_summary,
        )
    }

    pub fn from_graph_with_config(
        graph: &Graph,
        mut cfg: NarmerConfig,
        spill_path: Option<&Path>,
    ) -> Result<Self, SessionInitError> {
        let topology = discover_global_layers(graph);
        cfg.num_global_layers = topology.global_layers.len().max(1);
        if let Some(first) = topology.global_layers.first() {
            cfg.num_kv_heads = first.num_kv_heads;
            cfg.head_dim = first.head_dim;
            cfg.rotary_dim = cfg.rotary_dim.min(first.head_dim) & !1usize;
        }
        #[cfg(feature = "cuda")]
        let gpu_compactor = Self::init_gpu_compactor(&cfg);
        let session = NarmerSession::new(cfg, spill_path)?;
        Ok(Self {
            topology,
            session,
            #[cfg(feature = "cuda")]
            gpu_compactor,
        })
    }

    pub fn materialize_layer_head(&self, global_layer: usize, kv_head: usize) -> MaterializedFrame {
        self.session.materialize_head(global_layer, kv_head)
    }

    pub fn materialize_layer_head_dense(
        &self,
        global_layer: usize,
        kv_head: usize,
    ) -> MaterializedFrame {
        self.session.materialize_head_dense(global_layer, kv_head)
    }

    pub fn stats(&self) -> SessionStats {
        self.session.stats()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tessera_graph::{Attend, DType, Delta, Dim, DimExpr, Node, NodeId, Shape, TensorType};

    fn make_ty(dims: &[u64]) -> TensorType {
        TensorType::new(
            Shape(dims.iter().map(|&d| DimExpr::Const(d)).collect()),
            DType::Bf16,
        )
    }

    #[test]
    fn discovers_only_unique_global_causal_layers_in_hybrid_graph() {
        let mut g = Graph::new(Vec::<Dim>::new());
        g.kept.push(make_ty(&[1, 1024, 2, 128])); // kept 0: global K
        g.kept.push(make_ty(&[1, 1024, 2, 128])); // kept 1: global V
        g.kept.push(make_ty(&[1, 512, 2, 128])); // kept 2: sliding K
        g.kept.push(make_ty(&[1, 512, 2, 128])); // kept 3: sliding V

        // Node 0: Q
        g.nodes.push(Node {
            op: Op::Input { entry: 0, port: 0 },
            args: vec![],
            ty: make_ty(&[1, 1, 8, 128]),
            numerics: None,
        });
        // Node 1: Append(0) global K, Node 2: Append(1) global V
        g.nodes.push(Node {
            op: Op::Append(0),
            args: vec![],
            ty: make_ty(&[1, 1024, 2, 128]),
            numerics: None,
        });
        g.nodes.push(Node {
            op: Op::Append(1),
            args: vec![],
            ty: make_ty(&[1, 1024, 2, 128]),
            numerics: None,
        });
        // Node 3: Append(2) sliding K, Node 4: Append(3) sliding V
        g.nodes.push(Node {
            op: Op::Append(2),
            args: vec![],
            ty: make_ty(&[1, 512, 2, 128]),
            numerics: None,
        });
        g.nodes.push(Node {
            op: Op::Append(3),
            args: vec![],
            ty: make_ty(&[1, 512, 2, 128]),
            numerics: None,
        });
        // Node 5: Gated DeltaNet recurrent layer (should be skipped)
        g.nodes.push(Node {
            op: Op::Delta(Delta {
                scale: 1.0,
                state: None,
                tree: false,
            }),
            args: vec![NodeId(0)],
            ty: make_ty(&[1, 1, 8, 128]),
            numerics: None,
        });
        // Node 6: Sliding-window attention (should be skipped)
        g.nodes.push(Node {
            op: Op::Attend(Attend {
                mask: Mask::Back(512),
                scale: 0.088,
                picked: false,
                ragged: false,
                sinks: false,
                rel_bias: false,
                tree: false,
            }),
            args: vec![NodeId(0), NodeId(3), NodeId(4)],
            ty: make_ty(&[1, 1, 8, 128]),
            numerics: None,
        });
        // Node 7: First global causal attention (managed)
        g.nodes.push(Node {
            op: Op::Attend(Attend {
                mask: Mask::Causal,
                scale: 0.088,
                picked: false,
                ragged: false,
                sinks: false,
                rel_bias: false,
                tree: false,
            }),
            args: vec![NodeId(0), NodeId(1), NodeId(2)],
            ty: make_ty(&[1, 1, 8, 128]),
            numerics: None,
        });
        // Node 8: Shared-KV global causal attention reusing Kept(0) (deduplicated!)
        g.nodes.push(Node {
            op: Op::Attend(Attend {
                mask: Mask::Causal,
                scale: 0.088,
                picked: false,
                ragged: false,
                sinks: false,
                rel_bias: false,
                tree: false,
            }),
            args: vec![NodeId(0), NodeId(1), NodeId(2)],
            ty: make_ty(&[1, 1, 8, 128]),
            numerics: None,
        });

        let tg = TesseraNarmer::from_graph(
            &g,
            64, // Partial RoPE (64 rotary, 64 NOPE)
            1_000_000.0,
            OperatingMode::FieldAndOrbital,
            None,
        )
        .unwrap();

        assert_eq!(tg.topology().global_layers.len(), 1);
        assert_eq!(tg.topology().sliding_layers, 1);
        assert_eq!(tg.topology().recurrent_ops, 1);
        assert_eq!(tg.topology().shared_global_layers, 1);
        assert_eq!(tg.session().config().num_kv_heads, 2);
        assert_eq!(tg.session().config().head_dim, 128);
        assert_eq!(tg.session().config().rotary_dim, 64);
    }
}
