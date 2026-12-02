//! Nemotron-3.5-Parse: C-RADIOv4-SO400M vision encoder and NoPE mBART decoder.

use crate::keys::{At, Keys};
use crate::qwen3_vl::VisBlock;
use crate::shared::{
    Attend, Dense, Side, Stack, Steps, base_step_ports, join_rows, layer_norm, port, push_visual,
    with_head,
};
use serde_json::json;
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, DimName, Embed, EntryKind, Graph, Kept, Linear, Mask,
    Model, Norm, Role, Size, Tensor, TensorType, Vector, Weights, declare, mask_port, pick,
    step_ports, tokens,
};

/// Merged visual tokens per page launch.
pub const MERGED: DimName = DimName::named("Merged");

const MERGE_W: DimName = DimName::named("MergeW");
const PATCH_DIM: DimName = DimName::named("PatchDim");
const CLS: DimName = DimName::named("Cls");
const SUMMARY: DimName = DimName::named("Summary");
const SUMMARY_DIM: DimName = DimName::named("SummaryDim");
const OUT_HIDDEN: DimName = DimName::named("OutHidden");
const CONV2_IN: DimName = DimName::named("Conv2In");
const QKV_DIM: DimName = DimName::named("QkvDim");

/// C-RADIOv4-SO400M vision encoder and neck configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionConfig {
    pub depth: u64,
    pub hidden: u64,
    pub intermediate: u64,
    pub heads: u64,
    pub out_hidden: u64,
    pub patch_size: u64,
    pub in_channels: u64,
    pub cls_tokens: u64,
    pub summary_tokens: u64,
    pub merge_w: u64,
    pub eps: f32,
    pub max_merged: u64,
}

impl VisionConfig {
    /// Parses C-RADIOv4 vision settings from `config.json`.
    pub fn read(k: &mut Keys, max_merged: u64) -> Self {
        let hidden: u64 = k.read_or(&At::top(), "vision_spatial_dim", 1152);
        let sum_dim: u64 = k.read_or(&At::top(), "vision_summary_dim", 2 * hidden);
        Self {
            hidden,
            out_hidden: k.or(&["decoder.d_model", "hidden_size"], 1024),
            patch_size: k.or(&["encoder.patch_size"], 16),
            cls_tokens: k.or(&["encoder.args.register_multiple"], 10),
            summary_tokens: (sum_dim / hidden.max(1)).max(1),
            ..Config::nemotron_parse_vision(max_merged)
        }
    }

    pub fn dims(&self) -> Vec<Dim> {
        let hd = self.hidden / self.heads;
        assert!(self.hidden.is_multiple_of(self.heads) && hd.is_multiple_of(4));
        let fixed = [
            (MERGE_W, self.merge_w),
            (
                PATCH_DIM,
                self.in_channels * self.patch_size * self.patch_size,
            ),
            (CLS, self.cls_tokens),
            (SUMMARY, self.summary_tokens),
            (SUMMARY_DIM, self.summary_tokens * self.hidden),
            (Hidden, self.hidden),
            (Ffn, self.intermediate),
            (Heads, self.heads),
            (HeadDim, hd),
            (Layers, self.depth),
            (QKV_DIM, 3 * self.hidden),
            (OUT_HIDDEN, self.out_hidden),
            (CONV2_IN, self.merge_w * self.out_hidden),
        ];
        std::iter::once(Dim::bounded(MERGED, self.max_merged))
            .chain(fixed.into_iter().map(|(n, v)| Dim::fixed(n, v)))
            .collect()
    }
}

/// NoPE mBART causal decoder configuration.
#[derive(Clone, Debug)]
pub struct Config {
    pub stack: Stack,
    pub kv_heads: u64,
    pub eps: f32,
    pub scale_embedding: bool,
    pub tied: bool,
    pub multimodal: bool,
}

impl Config {
    /// Parses `RadioMBartPrefixForCausalLM` `config.json`.
    pub fn read(k: &mut Keys, max_seqs: u64, max_context: u64) -> Self {
        k.fixed("decoder.activation_function", json!("gelu"));
        let vocab: u64 = k.need(&["decoder.vocab_size", "vocab_size"]);
        let hidden: u64 = k.need(&["decoder.d_model", "decoder.hidden_size", "hidden_size"]);
        let layers: u64 = k.need(&[
            "decoder.decoder_layers",
            "decoder.num_hidden_layers",
            "decoder_layers",
            "num_hidden_layers",
        ]);
        let heads: u64 = k.need(&["decoder.decoder_attention_heads", "num_attention_heads"]);
        let kv_heads: u64 = k.or(
            &[
                "decoder.self_attention_kv_heads",
                "self_attention_kv_heads",
                "num_key_value_heads",
            ],
            heads,
        );
        let ffn: u64 = k.need(&["decoder.decoder_ffn_dim", "intermediate_size"]);
        let sizes = [vocab, hidden, layers, heads, hidden / heads.max(1), ffn];
        Self {
            stack: Stack::sized(sizes, max_seqs, max_context),
            kv_heads,
            eps: 1e-5,
            scale_embedding: k.or(&["decoder.scale_embedding"], true),
            tied: k.or(
                &["decoder.tie_word_embeddings", "tie_word_embeddings"],
                true,
            ),
            multimodal: false,
        }
    }

    pub fn nemotron_parse(max_seqs: u64, max_context: u64) -> Self {
        Self {
            stack: Stack::sized([72_512, 1024, 10, 16, 64, 4096], max_seqs, max_context),
            kv_heads: 8,
            eps: 1e-5,
            scale_embedding: true,
            tied: true,
            multimodal: false,
        }
    }

    pub fn nemotron_parse_vision(max_merged: u64) -> VisionConfig {
        VisionConfig {
            depth: 27,
            hidden: 1152,
            intermediate: 4304,
            heads: 16,
            out_hidden: 1024,
            patch_size: 16,
            in_channels: 3,
            cls_tokens: 10,
            summary_tokens: 2,
            merge_w: 4,
            eps: 1e-6,
            max_merged,
        }
    }

    pub fn small() -> Self {
        Self {
            stack: Stack::sized([64, 32, 2, 4, 8, 64], 2, 16),
            kv_heads: 2,
            ..Self::nemotron_parse(2, 16)
        }
    }

    pub fn small_vision() -> VisionConfig {
        VisionConfig {
            depth: 2,
            hidden: 32,
            intermediate: 64,
            heads: 4,
            out_hidden: 32,
            patch_size: 4,
            cls_tokens: 4,
            max_merged: 8,
            ..Self::nemotron_parse_vision(8)
        }
    }

    pub fn dims(&self) -> Vec<Dim> {
        self.stack.dims(&[(KvHeads, self.kv_heads)])
    }
}

fn aff<D: Dense>(x: &Tensor, w: &D, b: &Vector) -> Tensor {
    w.apply(x).add_vector(b)
}

#[derive(Weights)]
struct Vision<D: Dense> {
    #[shape(CLS, Hidden)]
    cls_token: Embed,
    #[shape(PATCH_DIM, Hidden)]
    embedder: Linear,
    #[shape(Layers)]
    blocks: Vec<VisBlock<D>>,
    #[shape(Hidden, OUT_HIDDEN)]
    conv1: Linear,
    #[shape(OUT_HIDDEN)]
    conv1_bias: Vector,
    #[shape(OUT_HIDDEN)]
    ln1: Norm,
    #[shape(OUT_HIDDEN)]
    ln1_bias: Vector,
    #[shape(CONV2_IN, OUT_HIDDEN)]
    conv2: Linear,
    #[shape(OUT_HIDDEN)]
    ln2: Norm,
    #[shape(OUT_HIDDEN)]
    ln2_bias: Vector,
    #[shape(SUMMARY_DIM, OUT_HIDDEN)]
    sum_proj: D,
    #[shape(OUT_HIDDEN)]
    sum_proj_bias: Vector,
    #[shape(OUT_HIDDEN)]
    ln3: Norm,
    #[shape(OUT_HIDDEN)]
    ln3_bias: Vector,
}

/// Builds the C-RADIOv4 + neck graph returning `[features, summary]`.
pub fn vision_program<D: Dense>(c: &VisionConfig) -> Graph {
    let m = Model::new(c.dims());
    let w: Vision<D> = declare(&m);
    let np: DimExpr = DimExpr::Dim(MERGED) * DimExpr::Dim(MERGE_W);
    let total: DimExpr = DimExpr::Dim(CLS) + np.clone();
    let [patches, pos, cls_ids, bounds] = m.entry(
        EntryKind::Forward,
        [
            port(Role::Tokens, [MERGED, MERGE_W, PATCH_DIM], DType::F32),
            port(Role::Tokens, [MERGED, MERGE_W, Hidden], DType::F32),
            port(Role::Positions, [CLS], DType::U32),
            port(
                Role::Positions,
                vec![total.clone(), 2u64.into()],
                DType::U32,
            ),
        ],
    );
    let pat = patches
        .reshape(vec![np.clone(), PATCH_DIM.into()])
        .matmul(&w.embedder)
        .add(&pos.reshape(vec![np.clone(), Hidden.into()]));
    let mut x = join_rows(&m.embed(&cls_ids, &w.cls_token), &pat);
    let scale = ((c.hidden / c.heads) as f32).powf(-0.5);
    let hs = vec![total.clone(), Heads.into(), HeadDim.into()];
    let fs = vec![total, Hidden.into()];
    for b in &w.blocks {
        let [attn] = m.composite(Composite::Attention, || {
            let qkv = aff(
                &layer_norm(&x, &b.norm1, &b.norm1_bias, c.eps),
                &b.qkv,
                &b.qkv_bias,
            );
            let q = qkv.slice(1, 0u64, Hidden).reshape(hs.clone());
            let k = qkv.slice(1, Hidden, Hidden).reshape(hs.clone());
            let v = qkv
                .slice(1, DimExpr::Const(2) * DimExpr::Dim(Hidden), Hidden)
                .reshape(hs.clone());
            let o = m
                .attend_packed(false, scale, [&q, &k, &v], &bounds)
                .reshape(fs.clone());
            [aff(&o, &b.proj, &b.proj_bias)]
        });
        x = x.add(&attn);
        let [mlp] = m.composite(Composite::Mlp, || {
            let h = layer_norm(&x, &b.norm2, &b.norm2_bias, c.eps);
            [aff(
                &aff(&h, &b.fc1, &b.fc1_bias).act(Act::Gelu),
                &b.fc2,
                &b.fc2_bias,
            )]
        });
        x = x.add(&mlp);
    }
    let s_in = x
        .slice(0, 0u64, SUMMARY)
        .reshape(vec![1u64.into(), SUMMARY_DIM.into()]);
    let summary = layer_norm(
        &aff(&s_in, &w.sum_proj, &w.sum_proj_bias),
        &w.ln3,
        &w.ln3_bias,
        c.eps,
    );
    let feat = layer_norm(
        &aff(&x.slice(0, CLS, np), &w.conv1, &w.conv1_bias),
        &w.ln1,
        &w.ln1_bias,
        c.eps,
    )
    .reshape(vec![MERGED.into(), MERGE_W.into(), OUT_HIDDEN.into()])
    .permute(&[0, 2, 1])
    .reshape(vec![MERGED.into(), CONV2_IN.into()]);
    let feat = layer_norm(&feat.matmul(&w.conv2), &w.ln2, &w.ln2_bias, c.eps);
    m.finish([(Role::Logits, &feat), (Role::Logits, &summary)])
}

#[derive(Weights)]
struct DecLayer {
    #[shape(Hidden)]
    attn_ln: Norm,
    #[shape(Hidden)]
    attn_ln_bias: Vector,
    #[shape(Hidden)]
    ffn_ln: Norm,
    #[shape(Hidden)]
    ffn_ln_bias: Vector,
    #[shape(Hidden, Heads * HeadDim)]
    q: Linear,
    #[shape(Hidden, KvHeads * HeadDim)]
    k: Linear,
    #[shape(Hidden, KvHeads * HeadDim)]
    v: Linear,
    #[shape(Heads * HeadDim, Hidden)]
    o: Linear,
    #[shape(Heads * HeadDim)]
    q_bias: Vector,
    #[shape(KvHeads * HeadDim)]
    k_bias: Vector,
    #[shape(KvHeads * HeadDim)]
    v_bias: Vector,
    #[shape(Hidden)]
    o_bias: Vector,
    #[shape(Hidden, Ffn)]
    fc1: Linear,
    #[shape(Ffn)]
    fc1_bias: Vector,
    #[shape(Ffn, Hidden)]
    fc2: Linear,
    #[shape(Hidden)]
    fc2_bias: Vector,
}

#[derive(Weights)]
struct Decoder {
    #[shape(Vocab, Hidden)]
    embed: Embed,
    #[shape(Hidden)]
    embed_ln: Norm,
    #[shape(Hidden)]
    embed_ln_bias: Vector,
    #[shape(Layers)]
    layers: Vec<DecLayer>,
    #[shape(Hidden)]
    norm: Norm,
    #[shape(Hidden)]
    norm_bias: Vector,
}

type Cache = [Kept; 2];

fn run_decoder(
    m: &Model,
    c: &Config,
    w: &Decoder,
    mut x: Tensor,
    step: Option<(&Tensor, &Tensor, &[Cache])>,
) -> Tensor {
    x = layer_norm(&x, &w.embed_ln, &w.embed_ln_bias, c.eps);
    let scale = (c.stack.head_dim as f32).powf(-0.5);
    let lead: Vec<DimExpr> = match step {
        Some(_) => vec![Rows.into()],
        None => vec![Seqs.into(), Context.into()],
    };
    let shape = [Heads.into(), KvHeads.into(), HeadDim.into()];
    for (i, l) in w.layers.iter().enumerate() {
        let [out] = m.composite(Composite::Layer, || {
            let h = layer_norm(&x, &l.attn_ln, &l.attn_ln_bias, c.eps);
            let [attn] = m.composite(Composite::Attention, || {
                let heads = Attend::new(&l.o, lead.clone(), shape.clone());
                let proj = |w: &Linear, b: &Vector, s: Side| {
                    let cnt = if s == Side::Query { Heads } else { KvHeads };
                    heads.split(aff(&h, w, b), cnt, HeadDim)
                };
                let (q, k, v) = (
                    proj(&l.q, &l.q_bias, Side::Query),
                    proj(&l.k, &l.k_bias, Side::Key),
                    proj(&l.v, &l.v_bias, Side::Value),
                );
                let o = match step {
                    Some((pos, slots, kept)) => {
                        let ([kk, vk], by) = (&kept[i], [slots, pos]);
                        let (k, v) = (k.append(kk, by), v.append(vk, by));
                        m.attend_rows(Mask::Causal, scale, [&q, &k, &v], by, None)
                    }
                    None => m.attend(Mask::Causal, scale, [&q, &k, &v], None),
                };
                [heads.merge(o).add_vector(&l.o_bias)]
            });
            let x = x.add(&attn);
            let h = layer_norm(&x, &l.ffn_ln, &l.ffn_ln_bias, c.eps);
            let [mlp] = m.composite(Composite::Mlp, || {
                [aff(
                    &aff(&h, &l.fc1, &l.fc1_bias).act(Act::Gelu),
                    &l.fc2,
                    &l.fc2_bias,
                )]
            });
            [x.add(&mlp)]
        });
        x = out;
    }
    layer_norm(&x, &w.norm, &w.norm_bias, c.eps)
}

fn emb(m: &Model, c: &Config, w: &Decoder, tok: &Tensor) -> Tensor {
    let x = m.embed(tok, &w.embed);
    if c.scale_embedding {
        x.scale((c.stack.hidden as f32).sqrt())
    } else {
        x
    }
}

/// Forward graph: tokens in, logits out.
pub fn program(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let (w, head) = with_head::<Decoder>(&m, c.tied);
    let [tok, _] = tokens(&m);
    let head = head.as_ref().unwrap_or(&w.embed);
    let [logits] = m.composite(Composite::Model, || {
        [run_decoder(&m, c, &w, emb(&m, c, &w, &tok), None).unembed(head)]
    });
    m.finish([(Role::Logits, &logits)])
}

/// Step graph with KV cache and visual prefix.
pub fn stepper(c: &Config) -> Graph {
    let mut dims = c.dims();
    dims.push(Dim {
        name: Rows,
        size: Size::Bounded(c.stack.max_context),
    });
    let m = Model::new(dims);
    let (w, head) = with_head::<Decoder>(&m, c.tied);
    let masked = c.stack.steps == Steps::Masked;
    let ([tok, pos, slots], vis, allowed) = if c.multimodal {
        let mut ports = base_step_ports();
        push_visual(&mut ports, &[Rows.into()], false);
        if masked {
            ports.push(mask_port());
        }
        let mut ins = m.entry_many(EntryKind::Step, &ports).into_iter();
        let mut next = || ins.next().unwrap();
        ([next(), next(), next()], Some((next(), next())), ins.next())
    } else {
        let (base, allowed) = step_ports(&m, masked);
        (base, None, allowed)
    };
    let ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let kept: Vec<Cache> = w
        .layers
        .iter()
        .map(|_| [m.kept(ty.clone()), m.kept(ty.clone())])
        .collect();
    let head = head.as_ref().unwrap_or(&w.embed);
    let mut x = emb(&m, c, &w, &tok);
    if let Some((e, mk)) = &vis {
        x = x.mul(&mk.expand(1, Hidden)).add(e);
    }
    let [logits] = m.composite(Composite::Model, || {
        [run_decoder(&m, c, &w, x, Some((&pos, &slots, &kept))).unembed(head)]
    });
    pick(&m, &logits, allowed.as_ref(), None)
}

crate::preset::preset!(
    "nemotron_parse",
    small: || stepper(&Config::small()),
    step: |n| stepper(&Config::nemotron_parse(1, n)),
    forward: |n| program(&Config::nemotron_parse(1, n)),
);
crate::preset::preset!(
    "nemotron_parse_vision",
    small: || vision_program::<Linear>(&Config::small_vision()),
    forward: |n| vision_program::<Linear>(&Config::nemotron_parse_vision(n)),
);
