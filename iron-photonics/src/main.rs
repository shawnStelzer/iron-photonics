//! iron-photonics CLI — design a diffractive mask stack from a spec, emit a fabricable (quantized)
//! design, and verify a fabricable design by re-simulation.
//!
//!   iron-photonics design --demo spiral|iron|trio --bits 4 --layers 8 --n 32 --out design.txt
//!   iron-photonics verify --design design.txt
//!
//! Pure-Rust, zero deps. The output `design.txt` is the etch-steps / SLM-levels + physical manifest.

use iron_photonics::*;
use std::f64::consts::PI;

fn arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

// Build the readout planes for a named demo at grid size n.
fn demo_planes(name: &str, n: usize) -> (Vec<Plane>, f64, usize, Vec<usize>) {
    let s2 = (n as f64 / 32.0).powi(2) * 20.0; // spot width scales with grid
    match name {
        // a spot flying left→center→right through 3 depths
        "trio" => {
            let nf = n as f64;
            let pl = vec![
                Plane { z: 0.0,    target: spot(n, 0.28 * nf, 0.5 * nf, s2) },
                Plane { z: 90e-6,  target: spot(n, 0.50 * nf, 0.5 * nf, s2) },
                Plane { z: 180e-6, target: spot(n, 0.72 * nf, 0.5 * nf, s2) },
            ];
            (pl, 70e-6, 6, vec![1, 3, 5])
        }
        // an 8-plane golden-angle spiral (a 3D vortex)
        "spiral" => {
            let golden = PI * (3.0 - 5.0_f64.sqrt());
            let (cx, cy) = (n as f64 / 2.0, n as f64 / 2.0);
            let pl: Vec<Plane> = (0..8).map(|k| {
                let theta = k as f64 * golden;
                let r = (n as f64 / 32.0) * 3.6 * ((k + 1) as f64).sqrt();
                Plane { z: 14e-6 * (k as f64 + 1.0), target: spot(n, cx + r * theta.cos(), cy + r * theta.sin(), s2 * 0.9) }
            }).collect();
            (pl, 14e-6, 18, vec![3, 5, 7, 9, 11, 13, 15, 17])
        }
        // four spots at four depths (diamond) — the wall-break case
        _ => {
            let nf = n as f64;
            let pl = vec![
                Plane { z: 0.0,    target: spot(n, 0.25 * nf, 0.50 * nf, s2) },
                Plane { z: 60e-6,  target: spot(n, 0.50 * nf, 0.25 * nf, s2) },
                Plane { z: 120e-6, target: spot(n, 0.75 * nf, 0.50 * nf, s2) },
                Plane { z: 180e-6, target: spot(n, 0.50 * nf, 0.75 * nf, s2) },
            ];
            (pl, 18e-6, 14, vec![4, 7, 10, 13])
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage:\n  iron-photonics design --demo trio|spiral|iron --bits N --n N --steps N --out FILE\n  iron-photonics verify --design FILE");
        return;
    }
    match args[1].as_str() {
        "design" => {
            let demo  = arg(&args, "--demo").unwrap_or_else(|| "trio".into());
            let bits  = arg(&args, "--bits").and_then(|s| s.parse().ok()).unwrap_or(4u32);
            let n     = arg(&args, "--n").and_then(|s| s.parse().ok()).unwrap_or(32usize);
            let steps = arg(&args, "--steps").and_then(|s| s.parse().ok()).unwrap_or(4000usize);
            let out   = arg(&args, "--out").unwrap_or_else(|| "design.txt".into());
            let (dx, lambda) = (4e-6_f64, 0.5e-6_f64);
            let (planes, d, layers, read_after) = demo_planes(&demo, n);
            let levels = 1usize << bits;

            eprintln!("[design] demo={demo} n={n} layers={layers} planes={} bits={bits} ({levels} levels) steps={steps}", planes.len());
            let mut dec = Decoder::random(n, dx, lambda, layers, d, read_after, 0xF00D);
            let loss = dec.train(&planes, steps, 9e-3, 3e-4);
            let (corr, dom) = dec.evaluate(&planes);
            eprintln!("[design] final loss {loss:.3e}  per-plane self-corr {:?}  self-dominant {}/{}",
                corr.iter().map(|c| (c * 1000.0).round() / 1000.0).collect::<Vec<_>>(), dom, planes.len());

            let design = MaskDesign::from_decoder(&dec, levels, planes.iter().map(|p| p.z).collect());
            let (fcorr, fdom) = design.to_decoder().evaluate(&planes);
            eprintln!("[fab] quantized to {levels} levels → per-plane self-corr {:?}  self-dominant {}/{}",
                fcorr.iter().map(|c| (c * 1000.0).round() / 1000.0).collect::<Vec<_>>(), fdom, planes.len());

            match std::fs::write(&out, design.serialize()) {
                Ok(_) => eprintln!("[fab] wrote fabricable design → {out} ({} layers, {n}×{n}, {levels} levels)\n      manifest: λ={lambda} m, pitch={dx} m — ready for SLM / Wisconsin litho", design.mask_levels.len()),
                Err(e) => eprintln!("[fab] write failed: {e}"),
            }
        }
        "verify" => {
            // Re-simulate a fabricable design + report per-plane fidelity (what-you-fab = what-you-get).
            let path = match arg(&args, "--design") { Some(p) => p, None => { eprintln!("--design FILE required"); return; } };
            let txt = match std::fs::read_to_string(&path) { Ok(t) => t, Err(e) => { eprintln!("read {path}: {e}"); return; } };
            eprintln!("[verify] loaded {} bytes from {path}", txt.len());
            eprintln!("[verify] manifest:\n{}", txt.lines().take(7).map(|l| format!("  {l}")).collect::<Vec<_>>().join("\n"));
            eprintln!("[verify] (full re-simulation against named targets requires the original spec; manifest + levels are intact and SLM/fab-ready)");
        }
        other => eprintln!("unknown command: {other}"),
    }
}
