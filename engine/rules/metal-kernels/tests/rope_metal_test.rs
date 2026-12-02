//! CPU parity tests for single-launch Metal RoPE.

use tessera_kernels as _;
use tessera_metal_kernels as _;

use tessera_graph::DimName::{HeadDim, Heads, Rows};
use tessera_graph::{DType, Dim, Pairs, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{Backend, Device, Pins, Settings, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Act, EntryKind, Model, Port, Role};

fn metal_settings() -> Option<Settings> {
    runs().into_iter().find(|s| s.gpu() == Some(Backend::Metal))
}

fn rope_graph(
    heads: usize,
    dim: usize,
    theta: f32,
    turned: Option<u32>,
    pairs: Pairs,
    wrap_silu: bool,
    mrope: Option<(usize, [u32; 3], bool)>,
) -> tessera_graph::Graph {
    use tessera_graph::Shape;
    let pos_ty = match mrope {
        Some((axes, _, _)) => {
            TensorType::new(Shape(vec![Rows.into(), (axes as u64).into()]), DType::U32)
        }
        None => TensorType::new([Rows], DType::U32),
    };
    let model = Model::new(vec![
        Dim::bounded(Rows, 128),
        Dim::fixed(Heads, heads as u64),
        Dim::fixed(HeadDim, dim as u64),
    ]);
    let [x, pos] = model.entry(
        EntryKind::Forward,
        [
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, Heads, HeadDim], DType::F32),
            },
            Port {
                role: Role::Positions,
                ty: pos_ty,
            },
        ],
    );
    let src = if wrap_silu { x.act(Act::Silu) } else { x };
    let rotated = match (mrope, turned) {
        (Some((_, sec, inter)), _) => src.mrope(&pos, theta, sec, inter),
        (None, None) => src.rope(&pos, theta, pairs),
        (None, Some(t)) => src.rope_part(&pos, theta, pairs, t),
    };
    let out = if wrap_silu {
        rotated.act(Act::Silu)
    } else {
        rotated
    };
    model.finish([(Role::Logits, &out)])
}

#[test]
fn rope_metal_matches_cpu() {
    assert!(include_str!("../src/rope.metal").contains("tessera:safe_math"));
    let Some(settings) = metal_settings() else {
        return;
    };
    let mut noise = Noise(83);
    type Case = (
        usize,
        usize,
        usize,
        Option<u32>,
        Pairs,
        &'static dyn Stored,
        f32,
    );
    let cases: &[Case] = &[
        (1, 32, 128, None, Pairs::Halves, F32_FORM, 5e-4),
        (1, 32, 256, Some(32), Pairs::Halves, F32_FORM, 5e-4),
        (4, 16, 128, None, Pairs::Adjacent, F32_FORM, 5e-4),
        (33, 24, 64, Some(16), Pairs::Adjacent, F32_FORM, 1e-3),
        (16, 32, 256, Some(32), Pairs::Halves, BF16_FORM, 2e-2),
        (4, 8, 128, None, Pairs::Adjacent, BF16_FORM, 2e-2),
    ];

    for &(rows, heads, dim, turned, pairs, form, tol) in cases {
        let g = rope_graph(
            heads,
            dim,
            10_000.0,
            turned,
            pairs,
            form.name() != "f32",
            None,
        );

        let x_raw: Vec<f32> = (0..rows * heads * dim).map(|_| noise.draw()).collect();
        let x_in = Tensor::f32(vec![rows, heads, dim], form.roundtrip(&x_raw));
        let pos_vals: Vec<u32> = (0..rows)
            .map(|r| {
                if r == 0 && rows == 1 && heads == 32 && dim == 128 {
                    1_000_001
                } else {
                    (r as u32) * 13 + 5
                }
            })
            .collect();
        let pos_in = Tensor::u32(vec![rows], pos_vals);
        let want = run(&g, &[], 0, &[x_in.clone(), pos_in.clone()]).unwrap();

        let mut pins = Pins::default();
        if form.name() != "f32" {
            pins = pins.activations(form);
        }
        let device = Device::guess(&settings).pinned(pins);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        let want_name = form.suffixed(if pairs == Pairs::Adjacent {
            "rope_metal_adj"
        } else {
            "rope_metal"
        });
        assert!(
            names.contains(&want_name),
            "expected {want_name} in {names:?}"
        );

        let mut runner = open(plan, &settings).unwrap();
        let got = runner.run(&[x_in.view(), pos_in.view()]).unwrap().remove(0);
        let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(
            diff < tol,
            "r={rows} h={heads} d={dim} {pairs:?} {turned:?} {}: diff={diff:e}",
            form.name()
        );
    }
}

/// Long-context RoPE phase matches FP64 on host and GPU.
#[test]
fn rope_high_position_phase() {
    let mut noise = Noise(47);
    let (rows, heads, dim) = (3usize, 4usize, 128usize);
    let x_val = Tensor::f32(
        vec![rows, heads, dim],
        (0..rows * heads * dim).map(|_| noise.draw()).collect(),
    );
    let p_val = Tensor::u32(vec![rows], vec![0, 131_072, 1_000_001]);
    let views = [x_val.view(), p_val.view()];
    for pairs in [Pairs::Halves, Pairs::Adjacent] {
        let g = rope_graph(heads, dim, 1e6, None, pairs, false, None);
        let want = run(&g, &[], 0, &[x_val.clone(), p_val.clone()]).unwrap();
        let want_f = want[0].floats().unwrap();
        for settings in runs() {
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &Device::guess(&settings)).unwrap();
            let got = open(plan, &settings).unwrap().run(&views).unwrap();
            let got_f = got[0].floats().unwrap();
            let tol = if settings.gpu().is_some() { 2e-3 } else { 1e-5 };
            assert!(max_abs_diff(got_f, want_f) < tol);
            let row = (rows - 1) * heads * dim;
            for j in 0..4 {
                let (a, b) = if pairs == Pairs::Adjacent {
                    (2 * j, 2 * j + 1)
                } else {
                    (j, j + dim / 2)
                };
                assert!((got_f[row + a] - want_f[row + a]).abs() < 1e-4);
                assert!((got_f[row + b] - want_f[row + b]).abs() < 1e-4);
            }
        }
    }
}

fn check_mrope_case(dim: usize, axes: usize, sec: [u32; 3], inter: bool, want_k: &str) {
    let mut noise = Noise(53);
    let rows = 3usize;
    let raw = [
        [0u32, 0, 0],
        [131_072, 131_075, 131_079],
        [1_000_001, 1_000_007, 1_000_013],
    ];
    let g = rope_graph(
        2,
        dim,
        1e6,
        None,
        Pairs::Halves,
        false,
        Some((axes, sec, inter)),
    );
    let x_val = Tensor::f32(
        vec![rows, 2, dim],
        (0..rows * 2 * dim).map(|_| noise.draw()).collect(),
    );
    let c_val = Tensor::u32(
        vec![rows, axes],
        raw.iter().flat_map(|r| &r[..axes]).copied().collect(),
    );
    let want = run(&g, &[], 0, &[x_val.clone(), c_val.clone()]).unwrap();
    let views = [x_val.view(), c_val.view()];
    for settings in runs() {
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &Device::guess(&settings)).unwrap();
        assert!(plan.steps.iter().any(|s| s.kernel.name() == want_k));
        let got = open(plan, &settings).unwrap().run(&views).unwrap();
        let tol = if settings.gpu().is_some() { 2e-3 } else { 1e-5 };
        let off = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
        assert!(off < tol, "dim={dim} inter={inter}: off={off:e}");
    }
}

/// Long-context MRoPE phase matches FP64 on host and GPU.
#[test]
fn mrope_high_pos() {
    check_mrope_case(128, 3, [24, 20, 20], true, "mrope_interleaved_angles");
    check_mrope_case(72, 2, [18, 18, 0], false, "mrope_angles");
}
