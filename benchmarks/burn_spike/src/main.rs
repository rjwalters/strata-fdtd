//! Burn Yee-step spike harness.
//!
//! ```text
//! cargo run --release -- bench   --sizes 50,100,200 --steps 30 [--variants mirror,minimal,padded]
//! cargo run --release -- selftest [--sizes 13x7x9] [--checksum]
//! cargo run --release -- ir      [--sizes 100]
//! ```
//!
//! Modes run on the backend selected with `--backend` (`ndarray` always; `wgpu` and `cuda` need
//! the same-named cargo feature). Results are printed as markdown rows and, with `--json`, also
//! written as JSON lines for `baseline.py` to merge with the C++/PyTorch numbers.

mod yee;

use std::fmt::Write as _;
use std::time::Instant;

use burn::backend::ndarray::NdArrayDevice;
use burn::prelude::*;
use yee::{Coeffs, OpSummary, Shape3, Variant, YeeState};

const C_AIR: f32 = 343.0;
const RHO_AIR: f32 = 1.2;
const DX: f32 = 1e-3;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Bench,
    Selftest,
    Ir,
    Fusion,
}

struct Args {
    mode: Mode,
    backend: String,
    device: String,
    sizes: Vec<Shape3>,
    steps: usize,
    warmup: usize,
    variants: Vec<Variant>,
    json: Option<String>,
    checksum: bool,
    dump_ops: bool,
    repeat: usize,
}

fn usage() -> ! {
    eprintln!(
        "usage: burn-spike <bench|selftest|ir|fusion> [--backend ndarray|wgpu|cuda] [--device NAME]
       [--sizes 50,100,200 | 13x7x9] [--steps N] [--warmup N]
       [--variants mirror,minimal,padded] [--repeat N] [--json out.jsonl] [--checksum] [--dump-ops]"
    );
    std::process::exit(2);
}

fn parse_args() -> Args {
    let mut args = Args {
        mode: Mode::Bench,
        backend: "ndarray".into(),
        device: String::new(),
        sizes: vec![[50, 50, 50], [100, 100, 100], [200, 200, 200]],
        steps: 30,
        warmup: 3,
        variants: Variant::ALL.to_vec(),
        json: None,
        checksum: false,
        dump_ops: false,
        repeat: 1,
    };
    let mut it = std::env::args().skip(1);
    let mut first = true;
    while let Some(a) = it.next() {
        match a.as_str() {
            "bench" if first => args.mode = Mode::Bench,
            "selftest" if first => args.mode = Mode::Selftest,
            "ir" if first => args.mode = Mode::Ir,
            "fusion" if first => args.mode = Mode::Fusion,
            "--backend" => args.backend = it.next().unwrap_or_else(|| usage()),
            "--device" => args.device = it.next().unwrap_or_else(|| usage()),
            "--sizes" => {
                args.sizes = it
                    .next()
                    .unwrap_or_else(|| usage())
                    .split(',')
                    .map(|s| {
                        let parts: Vec<usize> =
                            s.split('x').filter_map(|v| v.parse().ok()).collect();
                        match parts.as_slice() {
                            [x, y, z] => [*x, *y, *z],
                            [n] => [*n, *n, *n],
                            _ => usage(),
                        }
                    })
                    .collect();
            }
            "--steps" => {
                args.steps = it
                    .next()
                    .unwrap_or_else(|| usage())
                    .parse()
                    .unwrap_or_else(|_| usage())
            }
            "--warmup" => {
                args.warmup = it
                    .next()
                    .unwrap_or_else(|| usage())
                    .parse()
                    .unwrap_or_else(|_| usage())
            }
            "--variants" => {
                args.variants = it
                    .next()
                    .unwrap_or_else(|| usage())
                    .split(',')
                    .map(|v| Variant::parse(v).unwrap_or_else(|| usage()))
                    .collect();
            }
            "--json" => args.json = Some(it.next().unwrap_or_else(|| usage())),
            "--checksum" => args.checksum = true,
            "--dump-ops" => args.dump_ops = true,
            "--repeat" => {
                args.repeat = it
                    .next()
                    .unwrap_or_else(|| usage())
                    .parse()
                    .unwrap_or_else(|_| usage())
            }
            _ => usage(),
        }
        first = false;
    }
    args
}

fn main() {
    let args = parse_args();
    let backend = args.backend.as_str();
    let result = match backend {
        "ndarray" => run::<burn::backend::NdArray>(&args, NdArrayDevice::Cpu, "Cpu"),
        #[cfg(feature = "wgpu")]
        "wgpu" => {
            let dev = match args.device.as_str() {
                "" => burn::backend::wgpu::WgpuDevice::DefaultDevice,
                "DefaultDevice" => burn::backend::wgpu::WgpuDevice::DefaultDevice,
                "Cpu" => burn::backend::wgpu::WgpuDevice::Cpu,
                d if d.starts_with("DiscreteGpu(") => {
                    burn::backend::wgpu::WgpuDevice::DiscreteGpu(idx(d))
                }
                d if d.starts_with("IntegratedGpu(") => {
                    burn::backend::wgpu::WgpuDevice::IntegratedGpu(idx(d))
                }
                d if d.starts_with("VirtualGpu(") => {
                    burn::backend::wgpu::WgpuDevice::VirtualGpu(idx(d))
                }
                _ => usage(),
            };
            use burn::backend::wgpu::{graphics::AutoGraphicsApi, init_setup};
            let setup = init_setup::<AutoGraphicsApi>(&dev, Default::default());
            let adapter_type = format!("{:?}", setup.adapter.get_info().device_type);
            run::<burn::backend::Wgpu>(&args, dev, &adapter_type)
        }
        #[cfg(feature = "cuda")]
        "cuda" => run::<burn::backend::Cuda>(
            &args,
            burn::backend::cuda::CudaDevice::new(match args.device.as_str() {
                "" => 0,
                d if d.starts_with("Cuda(") => idx(d),
                ordinal => ordinal.parse().unwrap_or_else(|_| usage()),
            }),
            "Cuda",
        ),
        other => {
            eprintln!(
                "backend '{other}' is not compiled in (enable the cargo feature of the same name)"
            );
            std::process::exit(2);
        }
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

#[cfg(any(feature = "wgpu", feature = "cuda"))]
fn idx(s: &str) -> usize {
    s.split_once('(')
        .and_then(|(_, i)| i.strip_suffix(')'))
        .and_then(|i| i.parse().ok())
        .unwrap_or_else(|| usage())
}

fn tensor<B: Backend>(v: Vec<f32>, shape: Shape3, device: &Device<B>) -> Tensor<B, 3> {
    Tensor::<B, 3>::from_data(burn::tensor::TensorData::new(v, shape), device)
}

fn full_tensor<B: Backend>(value: f32, shape: Shape3, device: &Device<B>) -> Tensor<B, 3> {
    Tensor::<B, 3>::full(shape, value, device)
}

fn state_from_fields<B: Backend>(
    device: &Device<B>,
    shape: Shape3,
    p: Vec<f32>,
    vx: Vec<f32>,
    vy: Vec<f32>,
    vz: Vec<f32>,
) -> YeeState<Tensor<B, 3>> {
    let [nx, ny, nz] = shape;
    YeeState {
        p: tensor(p, shape, device),
        vx: tensor(vx, shape, device),
        vy: tensor(vy, shape, device),
        vz: tensor(vz, shape, device),
        rigid_x: full_tensor(1.0, [nx - 1, ny, nz], device),
        rigid_y: full_tensor(1.0, [nx, ny - 1, nz], device),
        rigid_z: full_tensor(1.0, [nx, ny, nz - 1], device),
        geometry: full_tensor(1.0, shape, device),
    }
}

fn zeros<B: Backend>(shape: Shape3, device: &Device<B>) -> YeeState<Tensor<B, 3>> {
    let n: usize = shape.iter().product();
    state_from_fields(
        device,
        shape,
        vec![0.0; n],
        vec![0.0; n],
        vec![0.0; n],
        vec![0.0; n],
    )
}

fn grid_label(shape: Shape3) -> String {
    if shape[0] == shape[1] && shape[1] == shape[2] {
        shape[0].to_string()
    } else {
        format!("{}x{}x{}", shape[0], shape[1], shape[2])
    }
}

fn cells(shape: Shape3) -> f64 {
    shape.iter().product::<usize>() as f64
}

fn run<B: Backend>(args: &Args, device: Device<B>, adapter_type: &str) -> Result<(), String> {
    B::sync(&device).map_err(|e| format!("sync failed: {e:?}"))?;
    eprintln!(
        "backend: {} | device: {:?} | adapter type: {adapter_type}",
        B::name(&device),
        device
    );
    match args.mode {
        Mode::Bench => bench::<B>(args, &device, adapter_type),
        Mode::Selftest => selftest::<B>(args, &device),
        Mode::Ir => ir::<B>(args, &device),
        Mode::Fusion => fusion::<B>(args, &device),
    }
}

/// Report the blocks and operations the fusion middleware planned for this step.
#[cfg(any(feature = "wgpu", feature = "cuda"))]
fn fusion<B: Backend>(args: &Args, device: &Device<B>) -> Result<(), String> {
    let coeffs = Coeffs::acoustic(C_AIR, RHO_AIR, DX);
    for &shape in &args.sizes {
        for &variant in &args.variants {
            let reports =
                inspect_steps::<B>(device, shape, variant, &coeffs, args.warmup, args.steps)?;

            let blocks: Vec<_> = reports
                .iter()
                .flat_map(|r| r.blocks.iter())
                // Exclude standalone cleanup. Mixed blocks retain their Drop operations.
                .filter(|b| !b.operations.iter().all(is_drop))
                .collect();
            let steps = args.steps.max(1) as f64;
            let fused = blocks.iter().filter(|b| b.fuser_name().is_some()).count();
            let unfused_ops: usize = blocks
                .iter()
                .filter(|b| b.fuser_name().is_none())
                .map(|b| b.operations.len())
                .sum();
            let ops: usize = blocks.iter().map(|b| b.operations.len()).sum();
            let max_fused = blocks
                .iter()
                .filter(|b| b.fuser_name().is_some())
                .map(|b| b.operations.len())
                .max()
                .unwrap_or(0);
            let views = blocks
                .iter()
                .flat_map(|b| b.operations.iter())
                .filter(|o| op_name(o) == "Slice")
                .count();
            let fusers: Vec<String> = blocks
                .iter()
                .filter_map(|b| b.fuser_name())
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .map(String::from)
                .collect();
            println!(
                "\n## {} — fusion on {} (grid {}, {} steps)\n",
                variant.name(),
                B::name(device),
                grid_label(shape),
                args.steps
            );
            if blocks.is_empty() {
                println!(
                    "- no fusion reports: {} is not wrapped in a fusion backend",
                    B::name(device)
                );
                continue;
            }
            println!(
                "- execution plans per step: {:.1}",
                reports.len() as f64 / steps
            );
            println!(
                "- fused blocks + individual unfused ops per step: {:.1} for {:.1} plan ops ({:.1} Slice)",
                (fused + unfused_ops) as f64 / steps,
                ops as f64 / steps,
                views as f64 / steps
            );
            println!(
                "- fused blocks per step: {:.1} (largest: {} plan ops); unfused ops per step: {:.1}",
                fused as f64 / steps,
                max_fused,
                unfused_ops as f64 / steps
            );
            println!("- fusers used: {}", fusers.join(", "));
            if args.dump_ops {
                let sample_len = blocks.len().div_ceil(args.steps.max(1));
                println!("- sample of the last {sample_len} plan blocks:");
                for (i, b) in blocks[blocks.len() - sample_len..].iter().enumerate() {
                    let names: Vec<String> = b.operations.iter().map(op_name).collect();
                    println!(
                        "  block {:>3}: {:<12} {:>2} ops  [{}]",
                        i + 1,
                        b.fuser_name().unwrap_or("unfused"),
                        b.operations.len(),
                        names.join(", ")
                    );
                }
            }
        }
    }
    Ok(())
}

/// Run `steps` steps on a dedicated stream and return the fusion reports for that stream.
#[cfg(any(feature = "wgpu", feature = "cuda"))]
fn inspect_steps<B: Backend>(
    device: &Device<B>,
    shape: Shape3,
    variant: Variant,
    coeffs: &Coeffs,
    warmup: usize,
    steps: usize,
) -> Result<Vec<burn_fusion::inspect::FusionReport>, String> {
    use burn::tensor::StreamId;
    use burn_fusion::inspect::FusionInspector;

    let mut st = zeros::<B>(shape, device);
    for _ in 0..warmup {
        st.step(variant, coeffs);
    }
    B::sync(device).map_err(|e| format!("sync failed: {e:?}"))?;

    let stream = StreamId {
        value: 0x5750_0000 + shape[0] as u64 * 10 + variant as u64,
    };
    let inspector = FusionInspector::install(stream);
    // `sync` drains only the current stream, so it has to run inside `executes`;
    // otherwise the tail of the last step is never planned or reported.
    stream
        .executes(|| {
            for _ in 0..steps {
                st.step(variant, coeffs);
            }
            B::sync(device)
        })
        .map_err(|e| format!("sync failed: {e:?}"))?;
    let reports = inspector.drain();
    let sink = st.p.clone().slice([0..1, 0..1, 0..1]).into_scalar();
    std::hint::black_box(sink);
    Ok(reports)
}

#[cfg(not(any(feature = "wgpu", feature = "cuda")))]
fn fusion<B: Backend>(_args: &Args, _device: &Device<B>) -> Result<(), String> {
    Err("fusion mode needs the `wgpu` or `cuda` cargo feature".into())
}

struct Row {
    backend: String,
    device: String,
    adapter_type: String,
    grid: String,
    variant: &'static str,
    ms_per_step: f64,
    mcells_per_s: f64,
}

fn bench<B: Backend>(args: &Args, device: &Device<B>, adapter_type: &str) -> Result<(), String> {
    let coeffs = Coeffs::acoustic(C_AIR, RHO_AIR, DX);
    let mut rows = Vec::new();
    println!("| backend | grid | variant | ms/step | Mcells/s |");
    println!("|---|---|---|---:|---:|");
    for &shape in &args.sizes {
        for &variant in &args.variants {
            let mut st = zeros::<B>(shape, device);
            for _ in 0..args.warmup {
                st.step(variant, &coeffs);
            }
            // Best of `repeat`: the minimum is the least noise-contaminated estimate.
            let mut elapsed = f64::MAX;
            for _ in 0..args.repeat.max(1) {
                B::sync(device).map_err(|e| format!("sync failed: {e:?}"))?;
                let start = Instant::now();
                for _ in 0..args.steps {
                    st.step(variant, &coeffs);
                }
                B::sync(device).map_err(|e| format!("sync failed: {e:?}"))?;
                elapsed = elapsed.min(start.elapsed().as_secs_f64());
            }
            // Keep the result alive so no backend can elide the work.
            let sink = st.p.clone().slice([0..1, 0..1, 0..1]).into_scalar();
            std::hint::black_box(sink);
            let ms = elapsed * 1e3 / args.steps as f64;
            let mcells = cells(shape) * args.steps as f64 / elapsed / 1e6;
            println!(
                "| {} | {} | {} | {:.3} | {:.1} |",
                B::name(device),
                grid_label(shape),
                variant.name(),
                ms,
                mcells
            );
            rows.push(Row {
                backend: format!("burn-{}", args.backend),
                device: format!("{:?}", device),
                adapter_type: adapter_type.to_owned(),
                grid: grid_label(shape),
                variant: variant.name(),
                ms_per_step: ms,
                mcells_per_s: mcells,
            });
        }
    }
    write_json(args, &rows)
}

fn write_json(args: &Args, rows: &[Row]) -> Result<(), String> {
    let Some(path) = &args.json else {
        return Ok(());
    };
    let mut out = String::new();
    for r in rows {
        let _ = writeln!(
            out,
            "{{\"impl\":\"{}\",\"device\":\"{}\",\"adapter_type\":\"{}\",\"grid\":\"{}\",\"variant\":\"{}\",\"ms_per_step\":{:.6},\"mcells_per_s\":{:.3}}}",
            r.backend, r.device, r.adapter_type, r.grid, r.variant, r.ms_per_step, r.mcells_per_s
        );
    }
    std::fs::write(path, out).map_err(|e| format!("write {path}: {e}"))
}

fn max_abs(v: &[f32]) -> f32 {
    v.iter().fold(0.0f32, |m, x| m.max(x.abs()))
}

fn checksum(v: &[f32]) -> f64 {
    v.iter().map(|x| *x as f64).sum()
}

/// Maximum relative error, normalized by the peak of each reference field.
fn field_error(got: &[Vec<f32>; 4], reference: &[Vec<f32>; 4]) -> Result<(f64, f64), String> {
    let mut worst = 0.0_f64;
    let mut scale = 0.0_f64;
    for ((g, r), field) in got.iter().zip(reference).zip(["p", "vx", "vy", "vz"]) {
        if g.len() != r.len() {
            return Err(format!(
                "{field}: field length {} differs from reference {}",
                g.len(),
                r.len()
            ));
        }
        let mut peak_error = 0.0_f64;
        let mut peak_ref = 1e-30_f64;
        for (i, (&value, &expected)) in g.iter().zip(r).enumerate() {
            if !value.is_finite() || !expected.is_finite() {
                return Err(format!(
                    "{field}[{i}]: non-finite value (got {value}, reference {expected})"
                ));
            }
            peak_error = peak_error.max((f64::from(value) - f64::from(expected)).abs());
            peak_ref = peak_ref.max(f64::from(expected).abs());
        }
        worst = worst.max(peak_error / peak_ref);
        scale = scale.max(peak_ref);
    }
    Ok((worst, scale))
}

fn selftest<B: Backend>(args: &Args, device: &Device<B>) -> Result<(), String> {
    let coeffs = Coeffs::acoustic(C_AIR, RHO_AIR, DX);
    let mut all_ok = true;
    for &shape in &args.sizes {
        let n: usize = shape.iter().product();
        let p0 = yee::test_field(shape);
        let zeros_v = vec![0.0f32; n];
        let mut ref_state = [
            p0.clone(),
            zeros_v.clone(),
            zeros_v.clone(),
            zeros_v.clone(),
        ];
        let [nx, ny, nz] = shape;
        let masks = [
            vec![1.0; (nx - 1) * ny * nz],
            vec![1.0; nx * (ny - 1) * nz],
            vec![1.0; nx * ny * (nz - 1)],
            vec![1.0; n],
        ];
        for _ in 0..args.steps {
            yee::step_reference(shape, &coeffs, &mut ref_state, &masks);
        }
        if args.checksum {
            println!(
                "reference | {} | steps {} | sum(p)={:.9e} | max|p|={:.9e} | max|vx|={:.9e}",
                grid_label(shape),
                args.steps,
                checksum(&ref_state[0]),
                max_abs(&ref_state[0]) as f64,
                max_abs(&ref_state[1]) as f64
            );
        }
        for &variant in &args.variants {
            let mut st = state_from_fields::<B>(
                device,
                shape,
                p0.clone(),
                zeros_v.clone(),
                zeros_v.clone(),
                zeros_v.clone(),
            );
            for _ in 0..args.steps {
                st.step(variant, &coeffs);
            }
            let got = [
                st.p.clone()
                    .into_data()
                    .to_vec::<f32>()
                    .map_err(|e| e.to_string())?,
                st.vx
                    .clone()
                    .into_data()
                    .to_vec::<f32>()
                    .map_err(|e| e.to_string())?,
                st.vy
                    .clone()
                    .into_data()
                    .to_vec::<f32>()
                    .map_err(|e| e.to_string())?,
                st.vz
                    .clone()
                    .into_data()
                    .to_vec::<f32>()
                    .map_err(|e| e.to_string())?,
            ];
            let (worst, scale) = field_error(&got, &ref_state)
                .map_err(|e| format!("{} | {} | {e}", grid_label(shape), variant.name()))?;
            if args.checksum {
                println!(
                    "burn {} | {} | steps {} | sum(p)={:.9e} | max|p|={:.9e} | max|vx|={:.9e}",
                    variant.name(),
                    grid_label(shape),
                    args.steps,
                    checksum(&got[0]),
                    max_abs(&got[0]) as f64,
                    max_abs(&got[1]) as f64
                );
            }
            let ok = worst < 1e-4;
            all_ok &= ok;
            println!(
                "{} | {} | {:>6} | steps {} | max rel err {:.3e} (field scale {:.3e})",
                if ok { "PASS" } else { "FAIL" },
                grid_label(shape),
                variant.name(),
                args.steps,
                worst,
                scale
            );
        }
    }
    if all_ok {
        Ok(())
    } else {
        Err("selftest failed".into())
    }
}

fn ir<B: Backend>(args: &Args, _device: &Device<B>) -> Result<(), String> {
    for &shape in &args.sizes {
        for &variant in &args.variants {
            let n: usize = shape.iter().product();
            let [nx, ny, nz] = shape;
            let log = yee::OpLog::new(shape);
            let field = || log.clone();
            let mut st: YeeState<yee::OpLog> = YeeState {
                p: field(),
                vx: field(),
                vy: field(),
                vz: field(),
                rigid_x: yee::OpLog::new([nx - 1, ny, nz]),
                rigid_y: yee::OpLog::new([nx, ny - 1, nz]),
                rigid_z: yee::OpLog::new([nx, ny, nz - 1]),
                geometry: field(),
            };
            st.step(variant, &Coeffs::acoustic(C_AIR, RHO_AIR, DX));
            let ops = log.take();
            let summary = OpSummary::of(&ops);
            let two_pass = yee::TWO_PASS_BYTES_PER_CELL * n;
            println!(
                "\n## {} — tensor-IR ops per step (grid {})\n",
                variant.name(),
                grid_label(shape)
            );
            println!(
                "- backend ops: {} of which modeled as views: {}",
                summary.ops, summary.views
            );
            println!(
                "- modeled unfused traffic per step (f32): {:.1} MiB",
                summary.bytes as f64 / 1048576.0
            );
            println!(
                "- two-pass field traffic ({} B/cell): {:.1} MiB → amplification {:.1}x",
                yee::TWO_PASS_BYTES_PER_CELL,
                two_pass as f64 / 1048576.0,
                summary.bytes as f64 / two_pass as f64
            );
            if args.dump_ops {
                println!("\n| # | op | out shape | elems | MiB read | MiB written |");
                println!("|---:|---|---|---:|---:|---:|");
                for (i, op) in ops.iter().enumerate() {
                    let e: usize = op.out.iter().product();
                    println!(
                        "| {} | {} | {:?} | {} | {:.2} | {:.2} |",
                        i + 1,
                        op.op,
                        op.out,
                        e,
                        op.bytes_read as f64 / 1048576.0,
                        op.bytes_written as f64 / 1048576.0
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(any(feature = "wgpu", feature = "cuda"))]
fn is_drop(op: &burn::backend::ir::OperationIr) -> bool {
    matches!(op, burn::backend::ir::OperationIr::Drop(_))
}

/// Short human-readable name of an IR op, e.g. `Slice`, `SliceAssign`, `Add`, `Mul`.
#[cfg(any(feature = "wgpu", feature = "cuda"))]
fn op_name(op: &burn::backend::ir::OperationIr) -> String {
    let s = format!("{op:?}");
    let ids: Vec<&str> = s
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|t| t.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
        .collect();
    const WRAPPERS: [&str; 6] = [
        "BaseFloat",
        "BaseInt",
        "BaseBool",
        "NumericFloat",
        "NumericInt",
        "Bool",
    ];
    const DTYPES: [&str; 8] = ["F32", "F64", "F16", "BF16", "I32", "I64", "U32", "Bool"];
    ids.iter()
        .find(|t| !(WRAPPERS.contains(t) || DTYPES.contains(t)))
        .map(|t| t.trim_start_matches("Base").to_string())
        .unwrap_or_else(|| ids.first().copied().unwrap_or("?").to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn selftest_args(shape: Shape3, steps: usize) -> Args {
        Args {
            mode: Mode::Selftest,
            backend: "ndarray".into(),
            device: String::new(),
            sizes: vec![shape],
            steps,
            warmup: 0,
            variants: Variant::ALL.to_vec(),
            json: None,
            checksum: false,
            dump_ops: false,
            repeat: 1,
        }
    }

    #[test]
    fn every_variant_matches_the_scalar_reference_on_ndarray() {
        let device = NdArrayDevice::Cpu;
        selftest::<burn::backend::NdArray>(&selftest_args([13, 7, 9], 10), &device)
            .expect("Burn step must match the scalar reference");
        selftest::<burn::backend::NdArray>(&selftest_args([4, 4, 4], 3), &device)
            .expect("minimum-size grid (one interior plane per axis)");
    }

    #[test]
    fn non_finite_outputs_and_references_fail_the_selftest_comparison() {
        let reference = std::array::from_fn(|_| vec![1.0, 2.0]);
        assert_eq!(field_error(&reference, &reference).unwrap(), (0.0, 2.0));
        for field in 0..4 {
            for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut invalid = reference.clone();
                invalid[field][1] = value;
                assert!(field_error(&invalid, &reference).is_err());
                assert!(field_error(&reference, &invalid).is_err());
            }
        }
    }

    #[test]
    fn reference_uses_each_face_grids_strides() {
        let shape = [4, 3, 2];
        let mut fields = [
            (0..24).map(|i| i as f32).collect(),
            vec![0.; 24],
            vec![0.; 24],
            vec![0.; 24],
        ];
        let mut masks = [vec![1.; 18], vec![1.; 16], vec![1.; 12], vec![1.; 24]];
        // The three faces at (2, 1, 0) have different offsets in their compact masks.
        masks[0][14] = 0.;
        masks[1][10] = 0.;
        masks[2][7] = 0.;
        yee::step_reference(
            shape,
            &Coeffs {
                coeff_v: 1.,
                coeff_p: 0.,
            },
            &mut fields,
            &masks,
        );
        for (v, slope) in fields[1..].iter().zip([6., 2., 1.]) {
            assert_eq!(v[14], 0., "blocked face");
            assert_eq!(v[8], slope, "open face at (1, 1, 0)");
        }
    }

    /// One step leaves the final divergence and pressure ops queued until the stream is synced.
    #[cfg(feature = "wgpu")]
    #[test]
    #[ignore = "needs a Vulkan or Metal adapter (on GPU-less Linux: source ./lavapipe.sh)"]
    fn fusion_reports_cover_a_single_step() {
        use burn::backend::wgpu::WgpuDevice;

        let coeffs = Coeffs::acoustic(C_AIR, RHO_AIR, DX);
        for (variant, expected) in Variant::ALL.into_iter().zip([67, 61, 41]) {
            let reports = inspect_steps::<burn::backend::Wgpu>(
                &WgpuDevice::DefaultDevice,
                [32, 32, 32],
                variant,
                &coeffs,
                3,
                1,
            )
            .unwrap();
            let ops = reports
                .iter()
                .flat_map(|r| r.blocks.iter())
                .flat_map(|b| b.operations.iter())
                .filter(|o| !is_drop(o))
                .count();
            assert_eq!(ops, expected, "{variant:?}");
        }
    }

    #[test]
    fn ir_listing_matches_hand_counted_ops_and_traffic() {
        let shape = [8, 8, 8];
        let expected = [
            (Variant::Mirror, 67),
            (Variant::Minimal, 61),
            (Variant::Padded, 41),
        ];
        assert_eq!(yee::TWO_PASS_BYTES_PER_CELL, 44);
        for (variant, count) in expected {
            let log = yee::OpLog::new(shape);
            let mut st: YeeState<yee::OpLog> = YeeState {
                p: log.clone(),
                vx: log.clone(),
                vy: log.clone(),
                vz: log.clone(),
                rigid_x: yee::OpLog::new([7, 8, 8]),
                rigid_y: yee::OpLog::new([8, 7, 8]),
                rigid_z: yee::OpLog::new([8, 8, 7]),
                geometry: log.clone(),
            };
            st.step(variant, &Coeffs::acoustic(C_AIR, RHO_AIR, DX));
            let ops = log.take();
            assert_eq!(ops.len(), count, "{variant:?}");
            let traffic: usize = ops.iter().map(|o| o.bytes_read + o.bytes_written).sum();
            // Each constant pad is a fill of the padded tensor and a copy of the input into it.
            let pads: Vec<_> = ops.windows(2).filter(|w| w[0].op == "full").collect();
            assert_eq!(pads.len(), if variant == Variant::Padded { 3 } else { 0 });
            for pad in pads {
                assert_eq!(pad[0].bytes_read, 0);
                assert_eq!(pad[0].bytes_written, 9 * 8 * 8 * size_of::<f32>());
                assert_eq!(pad[1].op, "slice_assign");
                assert_eq!(pad[1].bytes_written, 8 * 8 * 8 * size_of::<f32>());
            }
            assert!(
                traffic > yee::TWO_PASS_BYTES_PER_CELL * 512,
                "{variant:?} traffic {traffic}"
            );
        }
    }
}
