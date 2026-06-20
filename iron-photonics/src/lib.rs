//! iron-photonics — sovereign diffractive-optics design toolkit (pure Rust, zero deps).
//!
//! Consolidates the empire's verified photonic stack into one library + a design CLI:
//!   - `wave`   : the verified wave-optics core (FFT, angular-spectrum propagation, phase masks),
//!                checked against the laws of physics (FFT round-trip, reversibility, energy).
//!   - `design` : the interleaved diffractive DECODER (control surface per readout plane) + adjoint
//!                training to project chosen images at chosen axial depths; correlation/PSNR/quantize.
//!   - `fab`    : turn a trained design into a FABRICABLE artifact — masks quantized to N phase
//!                levels (the etch steps / SLM levels) + a manifest (λ, pitch, distances, bits),
//!                serialized to a sovereign text format, and re-simulated to verify before etching.
//!
//! `cargo test` is the oracle. The CLI (`iron-photonics design|verify`) is the entry point.

use std::f64::consts::PI;

// =================================================================================================
// wave — verified wave-optics core
// =================================================================================================

#[derive(Clone, Copy, Debug)]
pub struct C { pub re: f64, pub im: f64 }
impl C {
    pub fn new(re: f64, im: f64) -> C { C { re, im } }
    pub fn zero() -> C { C { re: 0.0, im: 0.0 } }
    pub fn add(self, o: C) -> C { C { re: self.re + o.re, im: self.im + o.im } }
    pub fn sub(self, o: C) -> C { C { re: self.re - o.re, im: self.im - o.im } }
    pub fn mul(self, o: C) -> C { C { re: self.re * o.re - self.im * o.im, im: self.re * o.im + self.im * o.re } }
    pub fn conj(self) -> C { C { re: self.re, im: -self.im } }
    pub fn scale(self, s: f64) -> C { C { re: self.re * s, im: self.im * s } }
    pub fn abs2(self) -> f64 { self.re * self.re + self.im * self.im }
    pub fn expi(t: f64) -> C { C { re: t.cos(), im: t.sin() } }
}

/// In-place radix-2 Cooley-Tukey FFT (`inv` ⇒ inverse, ÷len). len must be a power of two.
pub fn fft1(a: &mut [C], inv: bool) {
    let n = a.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 { j ^= bit; bit >>= 1; }
        j |= bit;
        if i < j { a.swap(i, j); }
    }
    let mut len = 2;
    while len <= n {
        let ang = 2.0 * PI / len as f64 * if inv { 1.0 } else { -1.0 };
        let wlen = C::expi(ang);
        let mut i = 0;
        while i < n {
            let mut w = C::new(1.0, 0.0);
            for k in 0..len / 2 {
                let u = a[i + k];
                let v = a[i + k + len / 2].mul(w);
                a[i + k] = u.add(v);
                a[i + k + len / 2] = u.sub(v);
                w = w.mul(wlen);
            }
            i += len;
        }
        len <<= 1;
    }
    if inv { let s = 1.0 / n as f64; for x in a.iter_mut() { *x = x.scale(s); } }
}

/// 2D FFT over a row-major n×n buffer.
pub fn fft2(data: &mut [C], n: usize, inv: bool) {
    for y in 0..n { fft1(&mut data[y * n..y * n + n], inv); }
    let mut col = vec![C::zero(); n];
    for x in 0..n {
        for y in 0..n { col[y] = data[y * n + x]; }
        fft1(&mut col, inv);
        for y in 0..n { data[y * n + x] = col[y]; }
    }
}

#[inline]
pub fn freq(i: usize, n: usize, dx: f64) -> f64 {
    let fi = if i < n / 2 { i as f64 } else { i as f64 - n as f64 };
    fi / (n as f64 * dx)
}

/// A monochromatic scalar complex field on an n×n grid.
#[derive(Clone)]
pub struct Field { pub n: usize, pub dx: f64, pub lambda: f64, pub data: Vec<C> }
impl Field {
    pub fn zeros(n: usize, dx: f64, lambda: f64) -> Field { Field { n, dx, lambda, data: vec![C::zero(); n * n] } }
    pub fn energy(&self) -> f64 { self.data.iter().map(|c| c.abs2()).sum() }
    pub fn intensity(&self) -> Vec<f64> { self.data.iter().map(|c| c.abs2()).collect() }
    /// Passive phase mask: u ← u·e^{iφ}.
    pub fn apply_phase(&mut self, phase: &[f64]) {
        for (u, &p) in self.data.iter_mut().zip(phase) { *u = u.mul(C::expi(p)); }
    }
    /// Angular-spectrum free-space propagation by `z`. Reversible for band-limited fields.
    pub fn propagate(&mut self, z: f64) {
        let n = self.n;
        fft2(&mut self.data, n, false);
        let k = 2.0 * PI / self.lambda;
        for iy in 0..n {
            let fy = freq(iy, n, self.dx);
            for ix in 0..n {
                let fx = freq(ix, n, self.dx);
                let s = 1.0 - (self.lambda * fx).powi(2) - (self.lambda * fy).powi(2);
                let h = if s > 0.0 { C::expi(k * z * s.sqrt()) } else { C::zero() };
                let idx = iy * n + ix;
                self.data[idx] = self.data[idx].mul(h);
            }
        }
        fft2(&mut self.data, n, true);
    }
}

/// Centred unit-phase Gaussian amplitude field, waist `w` metres.
pub fn gaussian(n: usize, dx: f64, lambda: f64, w: f64) -> Field {
    let mut f = Field::zeros(n, dx, lambda);
    let c = n as f64 / 2.0;
    for iy in 0..n { for ix in 0..n {
        let (x, y) = ((ix as f64 - c) * dx, (iy as f64 - c) * dx);
        f.data[iy * n + ix] = C::new((-(x * x + y * y) / (w * w)).exp(), 0.0);
    }}
    f
}

fn im_conj_mul(a: &[C], b: &[C]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x.conj().mul(*y).im).collect()
}

// =================================================================================================
// design — metrics, quantization, the interleaved decoder + adjoint training
// =================================================================================================

/// Normalized zero-mean cross-correlation in [-1,1] (image fidelity; scale-invariant).
pub fn correlation(out: &[f64], target: &[f64]) -> f64 {
    let n = out.len() as f64;
    let (mo, mt) = (out.iter().sum::<f64>() / n, target.iter().sum::<f64>() / n);
    let (mut num, mut do2, mut dt2) = (0.0, 0.0, 0.0);
    for (&o, &t) in out.iter().zip(target) { let (a, b) = (o - mo, t - mt); num += a * b; do2 += a * a; dt2 += b * b; }
    let den = (do2 * dt2).sqrt();
    if den > 0.0 { num / den } else { 0.0 }
}

/// Quantize a phase profile to `levels` equally-spaced steps over [0,2π) — the fabricable digits
/// of an etched plate / SLM. `levels` is the optical RADIX (base 2 = binary; 8–16 is the measured
/// fabrication sweet spot).
pub fn quantize_phase(phase: &[f64], levels: usize) -> Vec<f64> {
    let step = 2.0 * PI / levels as f64;
    phase.iter().map(|&p| {
        let w = p.rem_euclid(2.0 * PI);
        let q = (w / step).round() * step;
        if q >= 2.0 * PI { q - 2.0 * PI } else { q }
    }).collect()
}

/// Integer fabrication levels (0..levels) for a phase profile — what you etch / load on the SLM.
pub fn phase_to_levels(phase: &[f64], levels: usize) -> Vec<u32> {
    let step = 2.0 * PI / levels as f64;
    phase.iter().map(|&p| (((p.rem_euclid(2.0 * PI)) / step).round() as u32) % levels as u32).collect()
}
/// Inverse: integer levels → phase (for re-simulating a fabricated design).
pub fn levels_to_phase(levels_arr: &[u32], levels: usize) -> Vec<f64> {
    let step = 2.0 * PI / levels as f64;
    levels_arr.iter().map(|&l| l as f64 * step).collect()
}

/// A readout plane: an axial depth `z` (metres beyond the decoder output) and the target image there.
#[derive(Clone)]
pub struct Plane { pub z: f64, pub target: Vec<f64> }

/// An extended Gaussian "spot" target at (cx,cy), normalized to the conserved per-plane energy.
pub fn spot(n: usize, cx: f64, cy: f64, sigma2: f64) -> Vec<f64> {
    let np = n * n;
    let mut t = vec![0.0; np];
    let mut s = 0.0;
    for iy in 0..n { for ix in 0..n {
        let r2 = (ix as f64 - cx).powi(2) + (iy as f64 - cy).powi(2);
        let v = (-r2 / sigma2).exp();
        t[iy * n + ix] = v; s += v;
    }}
    for v in t.iter_mut() { *v *= np as f64 / s; }
    t
}

/// The INTERLEAVED diffractive decoder: L `[phase mask → propagate(dist)]` layers with a readout tap
/// after selected layers — a control surface per readout plane (breaks the multi-plane wall). The
/// trainable params are the input (encoder) phase + the masks. Trained by the adjoint method.
pub struct Decoder {
    pub n: usize, pub dx: f64, pub lambda: f64,
    pub input_phase: Vec<f64>,
    pub masks: Vec<Vec<f64>>,
    pub dists: Vec<f64>,
    pub read_after: Vec<usize>,
    pub phase_bits: Option<usize>, // Some(levels) ⇒ fab-quantized forward (straight-through training)
    vel_in: Vec<f64>, vel_m: Vec<Vec<f64>>,
}

impl Decoder {
    pub fn new(n: usize, dx: f64, lambda: f64, masks: Vec<Vec<f64>>, dists: Vec<f64>, read_after: Vec<usize>, input_phase: Vec<f64>) -> Decoder {
        assert_eq!(masks.len(), dists.len());
        let np = n * n;
        let vel_m = masks.iter().map(|_| vec![0.0; np]).collect();
        Decoder { n, dx, lambda, input_phase, masks, dists, read_after, phase_bits: None, vel_in: vec![0.0; np], vel_m }
    }
    /// Random-init a decoder for `n_layers` masks with readout taps `read_after`.
    pub fn random(n: usize, dx: f64, lambda: f64, n_layers: usize, d: f64, read_after: Vec<usize>, seed0: u64) -> Decoder {
        let mut seed = seed0;
        let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f64 / (1u64 << 24) as f64 - 0.5 };
        let np = n * n;
        let input_phase = (0..np).map(|_| rnd() * 0.2).collect();
        let masks: Vec<Vec<f64>> = (0..n_layers).map(|_| (0..np).map(|_| rnd() * 0.2).collect()).collect();
        Decoder::new(n, dx, lambda, masks, vec![d; n_layers], read_after, input_phase)
    }
    pub fn with_phase_bits(mut self, levels: usize) -> Self { self.phase_bits = Some(levels); self }
    fn eff_masks(&self) -> Vec<Vec<f64>> {
        match self.phase_bits { Some(l) => self.masks.iter().map(|m| quantize_phase(m, l)).collect(), None => self.masks.clone() }
    }

    /// Intensities at each readout tap (forward only).
    pub fn readouts(&self) -> Vec<Vec<f64>> {
        let mut u = Field { n: self.n, dx: self.dx, lambda: self.lambda, data: self.input_phase.iter().map(|&p| C::expi(p)).collect() };
        let eff = self.eff_masks();
        let mut out = Vec::new();
        for l in 0..self.masks.len() { u.apply_phase(&eff[l]); u.propagate(self.dists[l]); if self.read_after.contains(&l) { out.push(u.intensity()); } }
        out
    }

    /// One adjoint gradient-descent step toward `planes` (aligned to `read_after`). Returns the loss.
    pub fn train_step(&mut self, planes: &[Plane], lr: f64) -> f64 {
        let (n, np, l_n) = (self.n, self.n * self.n, self.masks.len());
        let eff = self.eff_masks();
        let u0: Vec<C> = self.input_phase.iter().map(|&p| C::expi(p)).collect();
        let mut u = Field { n, dx: self.dx, lambda: self.lambda, data: u0.clone() };
        let mut v_post: Vec<Vec<C>> = Vec::with_capacity(l_n);
        let mut w_out: Vec<Vec<C>> = Vec::with_capacity(l_n);
        for l in 0..l_n { u.apply_phase(&eff[l]); v_post.push(u.data.clone()); u.propagate(self.dists[l]); w_out.push(u.data.clone()); }
        let tap_of = |l: usize| self.read_after.iter().position(|&r| r == l);
        let mut loss = 0.0;
        let mut a = vec![C::zero(); np];
        let mut grads: Vec<Vec<f64>> = vec![Vec::new(); l_n];
        for l in (0..l_n).rev() {
            let mut big = a.clone();
            if let Some(k) = tap_of(l) {
                let (t, w) = (&planes[k].target, &w_out[l]);
                for i in 0..np { let diff = w[i].abs2() - t[i]; loss += diff * diff; big[i] = big[i].add(w[i].scale(2.0 * diff)); }
            }
            let mut bf = Field { n, dx: self.dx, lambda: self.lambda, data: big };
            bf.propagate(-self.dists[l]);
            grads[l] = im_conj_mul(&v_post[l], &bf.data);
            for i in 0..np { a[i] = bf.data[i].mul(C::expi(-eff[l][i])); }
        }
        let grad_in = im_conj_mul(&u0, &a);
        const MOM: f64 = 0.9;
        for i in 0..np { self.vel_in[i] = MOM * self.vel_in[i] + grad_in[i]; self.input_phase[i] -= lr * self.vel_in[i]; }
        for l in 0..l_n { for i in 0..np { self.vel_m[l][i] = MOM * self.vel_m[l][i] + grads[l][i]; self.masks[l][i] -= lr * self.vel_m[l][i]; } }
        loss
    }

    /// Train to the planes with a cosine-annealed lr. Returns the final loss.
    pub fn train(&mut self, planes: &[Plane], steps: usize, lr_hi: f64, lr_lo: f64) -> f64 {
        let mut l = self.train_step(planes, 0.0);
        for step in 0..steps {
            let frac = step as f64 / steps as f64;
            let lr = lr_lo + 0.5 * (lr_hi - lr_lo) * (1.0 + (PI * frac).cos());
            l = self.train_step(planes, lr);
        }
        l
    }

    /// Per-plane self-correlation + self-dominance count (each plane matches its own target best).
    pub fn evaluate(&self, planes: &[Plane]) -> (Vec<f64>, usize) {
        let outs = self.readouts();
        let mut corr = Vec::new();
        let mut dom = 0;
        for i in 0..planes.len() {
            let sc = correlation(&outs[i], &planes[i].target);
            corr.push(sc);
            let mut maxc = -1.0f64;
            for j in 0..planes.len() { if i != j { maxc = maxc.max(correlation(&outs[i], &planes[j].target)); } }
            if sc > maxc { dom += 1; }
        }
        (corr, dom)
    }
}

// =================================================================================================
// fab — fabricable mask design (quantized levels + manifest), serialize + re-simulate to verify
// =================================================================================================

/// A FABRICABLE diffractive design: integer phase levels per layer (the etch steps / SLM settings)
/// plus the physical manifest needed to build and read it.
pub struct MaskDesign {
    pub n: usize, pub dx: f64, pub lambda: f64,
    pub levels: usize,           // phase quantization radix (2^bits)
    pub dists: Vec<f64>,
    pub read_after: Vec<usize>,
    pub planes_z: Vec<f64>,
    pub input_levels: Vec<u32>,
    pub mask_levels: Vec<Vec<u32>>,
}

impl MaskDesign {
    /// Quantize a trained decoder to `levels` fabricable phase steps.
    pub fn from_decoder(d: &Decoder, levels: usize, planes_z: Vec<f64>) -> MaskDesign {
        MaskDesign {
            n: d.n, dx: d.dx, lambda: d.lambda, levels,
            dists: d.dists.clone(), read_after: d.read_after.clone(), planes_z,
            input_levels: phase_to_levels(&d.input_phase, levels),
            mask_levels: d.masks.iter().map(|m| phase_to_levels(m, levels)).collect(),
        }
    }

    /// Rebuild a Decoder from the quantized levels — to RE-SIMULATE a fabricable design and check
    /// its fidelity BEFORE etching (the design what-you-fab is what-you-get gate).
    pub fn to_decoder(&self) -> Decoder {
        let input_phase = levels_to_phase(&self.input_levels, self.levels);
        let masks: Vec<Vec<f64>> = self.mask_levels.iter().map(|m| levels_to_phase(m, self.levels)).collect();
        Decoder::new(self.n, self.dx, self.lambda, masks, self.dists.clone(), self.read_after.clone(), input_phase)
    }

    /// Serialize to a sovereign text format (manifest header + integer level grids).
    pub fn serialize(&self) -> String {
        let mut s = String::new();
        s.push_str("# iron-photonics fabricable diffractive mask design\n");
        s.push_str(&format!("n {}\ndx {}\nlambda {}\nlevels {}\nlayers {}\n", self.n, self.dx, self.lambda, self.levels, self.mask_levels.len()));
        s.push_str(&format!("dists {}\n", self.dists.iter().map(|d| format!("{d}")).collect::<Vec<_>>().join(" ")));
        s.push_str(&format!("read_after {}\n", self.read_after.iter().map(|r| r.to_string()).collect::<Vec<_>>().join(" ")));
        s.push_str(&format!("planes_z {}\n", self.planes_z.iter().map(|z| format!("{z}")).collect::<Vec<_>>().join(" ")));
        let row = |g: &[u32]| -> String {
            (0..self.n).map(|r| g[r * self.n..r * self.n + self.n].iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "))
                .collect::<Vec<_>>().join("\n")
        };
        s.push_str("input\n"); s.push_str(&row(&self.input_levels)); s.push('\n');
        for (i, m) in self.mask_levels.iter().enumerate() { s.push_str(&format!("mask {i}\n")); s.push_str(&row(m)); s.push('\n'); }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn max_abs_diff(a: &[C], b: &[C]) -> f64 { a.iter().zip(b).map(|(x, y)| x.sub(*y).abs2().sqrt()).fold(0.0, f64::max) }

    #[test]
    fn physics_core_is_sound() {
        // FFT round-trip
        let n = 32;
        let mut d: Vec<C> = (0..n * n).map(|i| C::new((i as f64 * 0.017).sin(), 0.0)).collect();
        let orig = d.clone();
        fft2(&mut d, n, false); fft2(&mut d, n, true);
        assert!(max_abs_diff(&d, &orig) < 1e-9, "2D FFT round-trip");
        // propagation reversible + energy conserved
        let f0 = gaussian(64, 2e-6, 0.5e-6, 12e-6);
        let mut f = f0.clone();
        let e0 = f.energy();
        f.propagate(100e-6); f.propagate(-100e-6);
        let rel = max_abs_diff(&f.data, &f0.data) / f0.data.iter().map(|c| c.abs2().sqrt()).fold(0.0, f64::max);
        assert!(rel < 1e-3, "propagation reversible: {rel}");
        let mut fe = gaussian(64, 2e-6, 0.5e-6, 12e-6);
        fe.propagate(80e-6);
        assert!((fe.energy() / e0 - 1.0).abs() < 1e-2, "energy conserved");
        // phase mask lossless
        let mut fp = gaussian(32, 2e-6, 0.5e-6, 10e-6);
        let ep = fp.energy();
        fp.apply_phase(&(0..32 * 32).map(|i| (i as f64 * 0.137) % (2.0 * PI)).collect::<Vec<_>>());
        assert!((fp.energy() / ep - 1.0).abs() < 1e-12, "phase mask lossless");
    }

    #[test]
    fn toolkit_designs_and_a_fabricable_design_holds() {
        // End-to-end: design a 3-plane projector, quantize to a fabricable bit-depth, RE-SIMULATE
        // the quantized design, and confirm it still projects (the design→fab→verify loop).
        let (n, dx, lambda) = (32usize, 4e-6, 0.5e-6);
        let planes = vec![
            Plane { z: 0.0,    target: spot(n,  9.0, 16.0, 20.0) },
            Plane { z: 90e-6,  target: spot(n, 16.0, 16.0, 20.0) },
            Plane { z: 180e-6, target: spot(n, 23.0, 16.0, 20.0) },
        ];
        let mut dec = Decoder::random(n, dx, lambda, 6, 70e-6, vec![1, 3, 5], 0xF00D);
        dec.train(&planes, 4000, 9e-3, 3e-4);
        let (corr, dom) = dec.evaluate(&planes);
        eprintln!("\n=== iron-photonics: design (continuous) ===\n  per-plane self-corr {:?}  self-dominant {}/{}", corr, dom, planes.len());
        assert!(dom == planes.len(), "continuous design should be self-dominant on all planes");
        assert!(corr.iter().cloned().fold(1.0, f64::min) > 0.6, "each plane should form its image");

        // FABRICATE: quantize to 4-bit (16 levels — the measured sweet spot), re-simulate.
        let design = MaskDesign::from_decoder(&dec, 16, planes.iter().map(|p| p.z).collect());
        let fab_dec = design.to_decoder();
        let (fcorr, fdom) = fab_dec.evaluate(&planes);
        let txt = design.serialize();
        eprintln!("=== fabricable @ {} levels (re-simulated) ===\n  per-plane self-corr {:?}  self-dominant {}/{}", design.levels, fcorr, fdom, planes.len());
        eprintln!("  design file: {} bytes, manifest head: {}", txt.len(), txt.lines().take(5).collect::<Vec<_>>().join(" | "));
        // the FABRICABLE (quantized) design must still project all planes self-dominantly.
        assert!(fdom == planes.len(), "fabricable design should hold self-dominance at 16 levels");
        assert!(fcorr.iter().cloned().fold(1.0, f64::min) > 0.5, "fabricable design should still form each image");
        assert!(txt.contains("# iron-photonics fabricable") && txt.contains("levels 16"), "serialized manifest");
    }
}
