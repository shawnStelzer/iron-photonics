//! iron-optics — sovereign differentiable wave-optics simulator.
//!
//! Goal: reproduce-then-invent the diffractive decoder (Ozcan/UCLA, Light: Science &
//! Applications 2026, arXiv 2512.20464) — a digital encoder + passive multi-layer
//! diffractive decoder that projects multiple images onto distinct axial planes in one shot.
//!
//! This module is the PHYSICS CORE: complex fields, FFT, and angular-spectrum free-space
//! propagation — the differentiable forward model everything else is trained through.
//! It is verified against the laws of physics (FFT round-trips, propagation is reversible,
//! energy is conserved) BEFORE any training is built on top — a wrong propagator would make
//! all downstream optimization garbage.

use std::f64::consts::PI;

// GPU angular-spectrum propagation (Blackwell sm_121, hand-PTX via iron-cuda).
// Opt-in (`--features gpu`); the default build stays pure-std and the CPU
// `Field::propagate` oracle below is unchanged.
#[cfg(feature = "gpu")]
pub mod gpu;

/// Minimal complex number (pure-std, no deps).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct C {
    pub re: f64,
    pub im: f64,
}

impl C {
    pub fn new(re: f64, im: f64) -> C { C { re, im } }
    pub fn zero() -> C { C { re: 0.0, im: 0.0 } }
    pub fn one() -> C { C { re: 1.0, im: 0.0 } }
    pub fn add(self, o: C) -> C { C { re: self.re + o.re, im: self.im + o.im } }
    pub fn sub(self, o: C) -> C { C { re: self.re - o.re, im: self.im - o.im } }
    pub fn mul(self, o: C) -> C {
        C { re: self.re * o.re - self.im * o.im, im: self.re * o.im + self.im * o.re }
    }
    pub fn conj(self) -> C { C { re: self.re, im: -self.im } }
    pub fn scale(self, s: f64) -> C { C { re: self.re * s, im: self.im * s } }
    pub fn abs2(self) -> f64 { self.re * self.re + self.im * self.im }
    pub fn abs(self) -> f64 { self.abs2().sqrt() }
    /// e^{i*theta}
    pub fn expi(theta: f64) -> C { C { re: theta.cos(), im: theta.sin() } }
}

/// In-place iterative radix-2 Cooley-Tukey FFT. `len` must be a power of two.
/// `inv=false` = forward (unnormalized); `inv=true` = inverse (÷ len).
pub fn fft1(a: &mut [C], inv: bool) {
    let n = a.len();
    debug_assert!(n.is_power_of_two(), "fft1 length must be a power of two");
    // bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            a.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = 2.0 * PI / (len as f64) * if inv { 1.0 } else { -1.0 };
        let wlen = C::expi(ang);
        let mut i = 0;
        while i < n {
            let mut w = C::one();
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
    if inv {
        let s = 1.0 / n as f64;
        for x in a.iter_mut() {
            *x = x.scale(s);
        }
    }
}

/// 2D FFT over an n×n row-major buffer. `inv` selects forward/inverse.
pub fn fft2(data: &mut [C], n: usize, inv: bool) {
    debug_assert_eq!(data.len(), n * n);
    // rows
    for y in 0..n {
        fft1(&mut data[y * n..y * n + n], inv);
    }
    // columns
    let mut col = vec![C::zero(); n];
    for x in 0..n {
        for y in 0..n {
            col[y] = data[y * n + x];
        }
        fft1(&mut col, inv);
        for y in 0..n {
            data[y * n + x] = col[y];
        }
    }
}

/// Spatial frequency (cycles/metre) of FFT bin `i` for an n-point axis at pitch `dx`.
/// Handles the standard wrap-around bin ordering (no fftshift needed).
#[inline]
pub fn freq(i: usize, n: usize, dx: f64) -> f64 {
    let fi = if i < n / 2 { i as f64 } else { i as f64 - n as f64 };
    fi / (n as f64 * dx)
}

/// A monochromatic scalar complex field on an n×n grid.
#[derive(Clone, Debug)]
pub struct Field {
    pub n: usize,
    pub dx: f64,     // pixel pitch (metres)
    pub lambda: f64, // wavelength (metres)
    pub data: Vec<C>,
}

impl Field {
    pub fn zeros(n: usize, dx: f64, lambda: f64) -> Field {
        Field { n, dx, lambda, data: vec![C::zero(); n * n] }
    }

    /// Total optical energy ∑|u|².
    pub fn energy(&self) -> f64 {
        self.data.iter().map(|c| c.abs2()).sum()
    }

    /// Per-pixel intensity |u|².
    pub fn intensity(&self) -> Vec<f64> {
        self.data.iter().map(|c| c.abs2()).collect()
    }

    /// Apply a phase mask in place: u <- u · e^{iφ}. (A passive diffractive layer.)
    pub fn apply_phase(&mut self, phase: &[f64]) {
        debug_assert_eq!(phase.len(), self.data.len());
        for (u, &p) in self.data.iter_mut().zip(phase.iter()) {
            *u = u.mul(C::expi(p));
        }
    }

    /// Angular-spectrum free-space propagation by distance `z` (metres). Evanescent
    /// components (beyond the propagating band) are dropped. Reversible for band-limited
    /// fields: propagate(z) then propagate(-z) ≈ identity.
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

/// Build a centred Gaussian amplitude field (unit phase), waist `w` metres.
pub fn gaussian(n: usize, dx: f64, lambda: f64, w: f64) -> Field {
    let mut f = Field::zeros(n, dx, lambda);
    let c = n as f64 / 2.0;
    for iy in 0..n {
        let y = (iy as f64 - c) * dx;
        for ix in 0..n {
            let x = (ix as f64 - c) * dx;
            let r2 = x * x + y * y;
            f.data[iy * n + ix] = C::new((-r2 / (w * w)).exp(), 0.0);
        }
    }
    f
}

/// A multi-layer diffractive decoder: a stack of phase masks separated by free-space
/// propagation. The optical core of the snapshot 3D projector — one input field passes
/// through L phase masks (each propagating `d` to the next) and forms different images at
/// different axial readout planes. Masks are the trainable parameters.
pub struct Diffractive {
    pub n: usize,
    pub dx: f64,
    pub lambda: f64,
    pub d: f64,                // inter-layer distance (metres)
    pub masks: Vec<Vec<f64>>,  // L phase masks, each n*n
}

impl Diffractive {
    pub fn new(n: usize, dx: f64, lambda: f64, d: f64, masks: Vec<Vec<f64>>) -> Diffractive {
        Diffractive { n, dx, lambda, d, masks }
    }

    /// Push the input field through all L [phase mask -> propagate(d)] stages.
    pub fn forward(&self, input: &Field) -> Field {
        let mut f = input.clone();
        for m in &self.masks {
            f.apply_phase(m);
            f.propagate(self.d);
        }
        f
    }

    /// Intensity at an axial plane `extra_z` beyond the decoder output (a readout depth).
    pub fn intensity_at(&self, input: &Field, extra_z: f64) -> Vec<f64> {
        let mut f = self.forward(input);
        if extra_z != 0.0 {
            f.propagate(extra_z);
        }
        f.intensity()
    }
}

/// Im(conj(a) ⊙ b) elementwise — the phase-gradient kernel for the adjoint method.
fn im_conj_mul(a: &[C], b: &[C]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x.conj().mul(*y).im).collect()
}

/// Normalized zero-mean cross-correlation between a readout intensity and a target image,
/// in [-1, 1]. 1.0 = the plane shows exactly the target's pattern. This is the honest
/// per-plane figure of merit (image fidelity), independent of the raw squared-error loss.
pub fn correlation(out: &[f64], target: &[f64]) -> f64 {
    let n = out.len() as f64;
    let mo = out.iter().sum::<f64>() / n;
    let mt = target.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut do2 = 0.0;
    let mut dt2 = 0.0;
    for (&o, &t) in out.iter().zip(target) {
        let a = o - mo;
        let b = t - mt;
        num += a * b;
        do2 += a * a;
        dt2 += b * b;
    }
    let den = (do2 * dt2).sqrt();
    if den > 0.0 { num / den } else { 0.0 }
}

/// The full snapshot decoder: a trainable input phase (the "encoder" snapshot) + a stack of
/// trainable diffractive phase masks. Trained by the ADJOINT method to project ONE input
/// into a DIFFERENT target image at each axial readout plane — the diffractive 3D decoder.
pub struct Decoder {
    pub n: usize,
    pub dx: f64,
    pub lambda: f64,
    pub d: f64,                 // inter-layer distance (metres)
    pub input_phase: Vec<f64>,  // (n*n) trainable encoder snapshot
    pub masks: Vec<Vec<f64>>,   // L trainable diffractive layers
    pub vel_input: Vec<f64>,    // momentum buffers
    pub vel_masks: Vec<Vec<f64>>,
}

impl Decoder {
    /// Build a decoder, zero-initializing the momentum buffers.
    pub fn new(n: usize, dx: f64, lambda: f64, d: f64, input_phase: Vec<f64>, masks: Vec<Vec<f64>>) -> Decoder {
        let np = n * n;
        let vel_masks = masks.iter().map(|_| vec![0.0; np]).collect();
        Decoder { n, dx, lambda, d, input_phase, masks, vel_input: vec![0.0; np], vel_masks }
    }

    /// One adjoint gradient-descent step. `planes` = list of (axial distance z beyond the
    /// decoder output, target intensity image). Returns the scalar loss BEFORE the update.
    pub fn train_step(&mut self, planes: &[(f64, Vec<f64>)], lr: f64) -> f64 {
        let n = self.n;
        let np = n * n;
        // ---- forward, storing the post-mask field at each layer ----
        let mut u = Field {
            n, dx: self.dx, lambda: self.lambda,
            data: self.input_phase.iter().map(|&p| C::expi(p)).collect(),
        };
        let u0 = u.data.clone();
        let mut postmask: Vec<Vec<C>> = Vec::with_capacity(self.masks.len());
        for m in &self.masks {
            u.apply_phase(m);
            postmask.push(u.data.clone());
            u.propagate(self.d);
        }
        let u_l = u; // decoder output field

        // ---- readout planes: loss + adjoint field at u_L ----
        let mut e_l = vec![C::zero(); np];
        let mut loss = 0.0;
        for (z, t) in planes {
            let mut uz = u_l.clone();
            uz.propagate(*z);
            let mut ez = vec![C::zero(); np];
            for i in 0..np {
                let inten = uz.data[i].abs2();
                let diff = inten - t[i];
                loss += diff * diff;
                ez[i] = uz.data[i].scale(2.0 * diff); // dL/du_z* for the |u|² loss
            }
            let mut ezf = Field { n, dx: self.dx, lambda: self.lambda, data: ez };
            ezf.propagate(-z); // adjoint of propagate(z) is propagate(-z)
            for i in 0..np { e_l[i] = e_l[i].add(ezf.data[i]); }
        }

        // ---- backward through the diffractive layers ----
        let mut e = Field { n, dx: self.dx, lambda: self.lambda, data: e_l };
        let l_n = self.masks.len();
        let mut grads: Vec<Vec<f64>> = vec![Vec::new(); l_n];
        for l in (0..l_n).rev() {
            e.propagate(-self.d); // adjoint at the post-mask field u_l'
            grads[l] = im_conj_mul(&postmask[l], &e.data); // ∝ dL/dφ_l
            for i in 0..np { e.data[i] = e.data[i].mul(C::expi(-self.masks[l][i])); } // back through mask
        }
        let grad_in = im_conj_mul(&u0, &e.data); // input-phase gradient (e now at u_0)

        // ---- gradient descent with momentum (β=0.9) ----
        const MOM: f64 = 0.9;
        for i in 0..np {
            self.vel_input[i] = MOM * self.vel_input[i] + grad_in[i];
            self.input_phase[i] -= lr * self.vel_input[i];
        }
        for l in 0..l_n {
            for i in 0..np {
                self.vel_masks[l][i] = MOM * self.vel_masks[l][i] + grads[l][i];
                self.masks[l][i] -= lr * self.vel_masks[l][i];
            }
        }
        loss
    }
}

/// Quantize a phase mask to `bits` bits = 2^bits equally-spaced levels over [0, 2π). Phase is
/// periodic, so values wrap naturally. This is the fabrication constraint: an etched/printed
/// passive phase plate has a finite number of height steps, not continuous phase.
pub fn quantize_phase(phase: &[f64], bits: u32) -> Vec<f64> {
    let levels = (1u32 << bits) as f64; // 2^bits
    let step = 2.0 * PI / levels;
    phase.iter().map(|&p| {
        let w = p.rem_euclid(2.0 * PI);
        let q = (w / step).round() * step;
        if q >= 2.0 * PI { q - 2.0 * PI } else { q }
    }).collect()
}

/// Laterally shift a phase mask by (sx, sy) pixels with wrap-around — a fabrication / assembly
/// misalignment model (each etched layer is placed with positioning error). `out[i+s] = mask[i]`.
pub fn shift_phase(mask: &[f64], n: usize, sx: i32, sy: i32) -> Vec<f64> {
    if sx == 0 && sy == 0 { return mask.to_vec(); }
    let mut out = vec![0.0; n * n];
    for iy in 0..n {
        for ix in 0..n {
            let jx = (ix as i32 + sx).rem_euclid(n as i32) as usize;
            let jy = (iy as i32 + sy).rem_euclid(n as i32) as usize;
            out[jy * n + jx] = mask[iy * n + ix];
        }
    }
    out
}

/// Peak-signal-to-noise ratio (dB) between a readout intensity and a target image, AFTER the
/// optimal non-negative scale (the energy-conserving field has a free overall scale; correlation
/// is scale-free but PSNR is not, so we fit s = argmin‖s·out − t‖² first). Standard projection
/// figure of merit. Returns +inf for a perfect match.
pub fn psnr(out: &[f64], target: &[f64]) -> f64 {
    let dot: f64 = out.iter().zip(target).map(|(&o, &t)| o * t).sum();
    let oo: f64 = out.iter().map(|&o| o * o).sum();
    let s = if oo > 0.0 { (dot / oo).max(0.0) } else { 0.0 };
    let mse: f64 = out.iter().zip(target)
        .map(|(&o, &t)| { let d = s * o - t; d * d }).sum::<f64>() / out.len() as f64;
    let peak = target.iter().cloned().fold(0.0, f64::max);
    if mse > 0.0 { 10.0 * (peak * peak / mse).log10() } else { f64::INFINITY }
}

/// Cyclic Jacobi eigenvalue solver for a real symmetric n×n matrix (row-major, modified in
/// place). Returns the eigenvalues (the converged diagonal). Pure-std, no deps — used to count
/// optical communication modes via the prolate spectrum.
pub fn jacobi_eigenvalues(a: &mut [f64], n: usize) -> Vec<f64> {
    for _sweep in 0..120 {
        let mut off = 0.0;
        for p in 0..n { for q in (p + 1)..n { off += a[p * n + q] * a[p * n + q]; } }
        if off < 1e-22 { break; }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-300 { continue; }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let theta = (aqq - app) / (2.0 * apq);
                let t = if theta == 0.0 { 1.0 } else { theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt()) };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let akp = a[k * n + p];
                    let akq = a[k * n + q];
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = a[p * n + k];
                    let aqk = a[q * n + k];
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
            }
        }
    }
    (0..n).map(|i| a[i * n + i]).collect()
}

/// Eigenvalue spectrum (sorted descending) of the finite prolate / communication-modes operator
/// on [-1,1] with space-bandwidth parameter `c`: kernel sin(c·(t−s))/(π·(t−s)), quadrature-
/// discretized on `n` points. The eigenvalues are ≈1 for the in-band modes and drop sharply to 0
/// past the Shannon number; #{λ_k > 1/2} ≈ 2c/π is the number of independent optical degrees of
/// freedom (Slepian–Pollak). This IS the per-aperture-pair channel-capacity ceiling.
pub fn prolate_spectrum(n: usize, c: f64) -> Vec<f64> {
    let h = 2.0 / n as f64;
    let t = |i: usize| -1.0 + (i as f64 + 0.5) * h;
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let d = t(i) - t(j);
            let k = if d.abs() < 1e-12 { c / PI } else { (c * d).sin() / (PI * d) };
            a[i * n + j] = h * k;
        }
    }
    let mut ev = jacobi_eigenvalues(&mut a, n);
    ev.sort_by(|x, y| y.partial_cmp(x).unwrap());
    ev
}

/// INTERLEAVED diffractive decoder — the architecture that breaks the multi-plane wall.
///
/// The plain `Decoder` puts every phase mask BEFORE the readout volume, so the field then
/// free-propagates and the in-transit middle depths are uncontrollable (measured: 4 single-spot
/// planes never resolve, and 4× the grid DOF doesn't help — it's architectural, not capacity).
///
/// Here the masks are INTERLEAVED with the readout segments: the field passes through a stack of
/// `[phase mask → propagate(dist)]` layers, and a readout plane is tapped after selected layers.
/// Each plane therefore has its OWN control surface immediately upstream — the field is
/// re-commanded at every depth instead of coasting. Trained by the adjoint method with momentum.
pub struct InterleavedDecoder {
    pub n: usize,
    pub dx: f64,
    pub lambda: f64,
    pub input_phase: Vec<f64>,   // trainable encoder snapshot (n*n)
    pub masks: Vec<Vec<f64>>,    // L trainable phase masks
    pub dists: Vec<f64>,         // L propagation distances (one after each mask)
    pub read_after: Vec<usize>,  // layer indices after which a readout plane is tapped (K of them)
    pub phase_bits: Option<u32>, // None = continuous phase; Some(b) = fabricable 2^b-level masks
    pub vel_input: Vec<f64>,
    pub vel_masks: Vec<Vec<f64>>,
}

impl InterleavedDecoder {
    pub fn new(n: usize, dx: f64, lambda: f64, input_phase: Vec<f64>, masks: Vec<Vec<f64>>,
               dists: Vec<f64>, read_after: Vec<usize>) -> InterleavedDecoder {
        assert_eq!(masks.len(), dists.len(), "one distance per mask layer");
        let np = n * n;
        let vel_masks = masks.iter().map(|_| vec![0.0; np]).collect();
        InterleavedDecoder { n, dx, lambda, input_phase, masks, dists, read_after,
            phase_bits: None, vel_input: vec![0.0; np], vel_masks }
    }

    /// Constrain the decoder masks to `bits`-bit fabricable phase (straight-through during
    /// training: the forward field uses the quantized masks, the gradient updates the underlying
    /// continuous masks). The digital encoder `input_phase` stays continuous (it is computed, not
    /// etched).
    pub fn with_phase_bits(mut self, bits: u32) -> Self { self.phase_bits = Some(bits); self }

    /// Effective (possibly quantized) decoder masks used in the forward field.
    fn eff_masks(&self) -> Vec<Vec<f64>> {
        match self.phase_bits {
            Some(b) => self.masks.iter().map(|m| quantize_phase(m, b)).collect(),
            None => self.masks.clone(),
        }
    }

    /// Intensity at each readout tap, in `read_after` order (forward only — for evaluation).
    pub fn readouts(&self) -> Vec<Vec<f64>> {
        self.readouts_with_shifts(&[])
    }

    /// Forward readout with each decoder mask laterally displaced by `shifts[l] = (sx, sy)` pixels
    /// — models a FABRICATED/ASSEMBLED device whose etched layers are misplaced. Empty/short
    /// `shifts` ⇒ no displacement on the missing layers (perfect alignment).
    pub fn readouts_with_shifts(&self, shifts: &[(i32, i32)]) -> Vec<Vec<f64>> {
        let mut u = Field {
            n: self.n, dx: self.dx, lambda: self.lambda,
            data: self.input_phase.iter().map(|&p| C::expi(p)).collect(),
        };
        let eff = self.eff_masks();
        let mut out = Vec::new();
        for l in 0..self.masks.len() {
            let (sx, sy) = shifts.get(l).copied().unwrap_or((0, 0));
            let m = if sx == 0 && sy == 0 { eff[l].clone() } else { shift_phase(&eff[l], self.n, sx, sy) };
            u.apply_phase(&m);
            u.propagate(self.dists[l]);
            if self.read_after.contains(&l) { out.push(u.intensity()); }
        }
        out
    }

    /// One adjoint gradient-descent step. `targets` are aligned to `read_after` order. Returns
    /// the scalar squared-error loss BEFORE the update.
    pub fn train_step(&mut self, targets: &[Vec<f64>], lr: f64) -> f64 {
        self.train_step_with_shifts(targets, lr, &[])
    }

    /// Adjoint step where the forward field sees each mask displaced by `shifts[l]` ("vaccination":
    /// training under random misalignment so the learned masks become robust to placement error).
    /// The mask gradient is computed at the SHIFTED positions and un-shifted back to the canonical
    /// mask (the adjoint of a shift-by-s is a shift-by-(−s)), so the persistent masks stay aligned.
    pub fn train_step_with_shifts(&mut self, targets: &[Vec<f64>], lr: f64, shifts: &[(i32, i32)]) -> f64 {
        let n = self.n;
        let np = n * n;
        let l_n = self.masks.len();
        let sh = |l: usize| shifts.get(l).copied().unwrap_or((0, 0));

        // ---- forward with displaced masks, storing post-mask field v_l and readout fields w ----
        let eff_base = self.eff_masks(); // fabricable (quantized) masks; STE in bwd
        let eff: Vec<Vec<f64>> = (0..l_n).map(|l| {
            let (sx, sy) = sh(l);
            if sx == 0 && sy == 0 { eff_base[l].clone() } else { shift_phase(&eff_base[l], n, sx, sy) }
        }).collect();
        let u0: Vec<C> = self.input_phase.iter().map(|&p| C::expi(p)).collect();
        let mut u = Field { n, dx: self.dx, lambda: self.lambda, data: u0.clone() };
        let mut v_post: Vec<Vec<C>> = Vec::with_capacity(l_n); // field after each mask
        let mut w_out: Vec<Vec<C>> = Vec::with_capacity(l_n);  // field after each propagate
        for l in 0..l_n {
            u.apply_phase(&eff[l]);
            v_post.push(u.data.clone());
            u.propagate(self.dists[l]);
            w_out.push(u.data.clone());
        }

        // map layer index -> which readout tap (and its target), for error injection
        let tap_of = |l: usize| self.read_after.iter().position(|&r| r == l);

        // ---- backward: adjoint flows from the deepest layer up, errors injected at each tap ----
        let mut loss = 0.0;
        let mut a = vec![C::zero(); np]; // downstream adjoint arriving at w_l
        let mut grads: Vec<Vec<f64>> = vec![Vec::new(); l_n];
        for l in (0..l_n).rev() {
            let mut big_a = a.clone(); // dL/dw_l* from downstream
            if let Some(k) = tap_of(l) {
                let t = &targets[k];
                let w = &w_out[l];
                for i in 0..np {
                    let inten = w[i].abs2();
                    let diff = inten - t[i];
                    loss += diff * diff;
                    big_a[i] = big_a[i].add(w[i].scale(2.0 * diff)); // local readout error
                }
            }
            // backprop through propagate(dist_l): adjoint of propagate(z) is propagate(-z)
            let mut bf = Field { n, dx: self.dx, lambda: self.lambda, data: big_a };
            bf.propagate(-self.dists[l]);
            // mask gradient at the SHIFTED v_l, then un-shift it back to canonical mask coordinates
            let g_shifted = im_conj_mul(&v_post[l], &bf.data);
            let (sx, sy) = sh(l);
            grads[l] = if sx == 0 && sy == 0 { g_shifted } else { shift_phase(&g_shifted, n, -sx, -sy) };
            for i in 0..np { a[i] = bf.data[i].mul(C::expi(-eff[l][i])); } // STE: continuous mask updated below
        }
        let grad_in = im_conj_mul(&u0, &a); // a is now the adjoint at the input field

        // ---- momentum SGD (β=0.9) ----
        const MOM: f64 = 0.9;
        for i in 0..np {
            self.vel_input[i] = MOM * self.vel_input[i] + grad_in[i];
            self.input_phase[i] -= lr * self.vel_input[i];
        }
        for l in 0..l_n {
            for i in 0..np {
                self.vel_masks[l][i] = MOM * self.vel_masks[l][i] + grads[l][i];
                self.masks[l][i] -= lr * self.vel_masks[l][i];
            }
        }
        loss
    }
}

/// CHROMATIC interleaved decoder — ONE passive height-profile mask stack that, illuminated at
/// several wavelengths at once, projects INDEPENDENT images at each (color, depth). The single
/// physical mask imparts a wavelength-dependent phase φ_λ = φ₀·(λ₀/λ) (thin-element approximation:
/// phase ∝ height/λ, non-dispersive index), and each color propagates with its own angular-spectrum
/// transfer function. That chromatic diversity is what lets one passive element route different
/// images to different colors — color × depth multiplexing, unpublished as of the 2026 literature
/// (mono-multiplane and color-single-plane exist separately). Trained by the adjoint method with
/// gradients summed across colors (∂φ_λ/∂φ₀ = λ₀/λ).
pub struct ChromaticDecoder {
    pub n: usize,
    pub dx: f64,
    pub lambda0: f64,          // reference wavelength for the height→phase calibration
    pub lambdas: Vec<f64>,     // illumination wavelengths (colors)
    pub input_phase: Vec<f64>, // encoder height-phase, defined at λ₀
    pub masks: Vec<Vec<f64>>,  // decoder layer height-phases, defined at λ₀
    pub dists: Vec<f64>,
    pub read_after: Vec<usize>,
    pub vel_input: Vec<f64>,
    pub vel_masks: Vec<Vec<f64>>,
}

impl ChromaticDecoder {
    pub fn new(n: usize, dx: f64, lambda0: f64, lambdas: Vec<f64>, input_phase: Vec<f64>,
               masks: Vec<Vec<f64>>, dists: Vec<f64>, read_after: Vec<usize>) -> ChromaticDecoder {
        assert_eq!(masks.len(), dists.len(), "one distance per mask layer");
        let np = n * n;
        let vel_masks = masks.iter().map(|_| vec![0.0; np]).collect();
        ChromaticDecoder { n, dx, lambda0, lambdas, input_phase, masks, dists, read_after,
            vel_input: vec![0.0; np], vel_masks }
    }

    /// Readout intensities indexed [color][depth] (forward only).
    pub fn readouts(&self) -> Vec<Vec<Vec<f64>>> {
        self.lambdas.iter().map(|&lam| {
            let g = self.lambda0 / lam;
            let eff_in: Vec<f64> = self.input_phase.iter().map(|&p| p * g).collect();
            let mut u = Field { n: self.n, dx: self.dx, lambda: lam,
                data: eff_in.iter().map(|&p| C::expi(p)).collect() };
            let mut outs = Vec::new();
            for l in 0..self.masks.len() {
                let eff: Vec<f64> = self.masks[l].iter().map(|&p| p * g).collect();
                u.apply_phase(&eff);
                u.propagate(self.dists[l]);
                if self.read_after.contains(&l) { outs.push(u.intensity()); }
            }
            outs
        }).collect()
    }

    /// One adjoint step over ALL colors. `targets` indexed [color][depth]. Returns total loss.
    pub fn train_step(&mut self, targets: &[Vec<Vec<f64>>], lr: f64) -> f64 {
        let n = self.n;
        let np = n * n;
        let l_n = self.masks.len();
        let mut grad_in_tot = vec![0.0; np];
        let mut grad_m_tot: Vec<Vec<f64>> = (0..l_n).map(|_| vec![0.0; np]).collect();
        let mut loss = 0.0;

        for (ci, &lam) in self.lambdas.iter().enumerate() {
            let g = self.lambda0 / lam;
            // wavelength-scaled phases (one physical height profile → λ-dependent phase)
            let eff_in: Vec<f64> = self.input_phase.iter().map(|&p| p * g).collect();
            let eff: Vec<Vec<f64>> = self.masks.iter()
                .map(|m| m.iter().map(|&p| p * g).collect()).collect();
            // forward for this color, storing post-mask + post-propagate fields
            let u0: Vec<C> = eff_in.iter().map(|&p| C::expi(p)).collect();
            let mut u = Field { n, dx: self.dx, lambda: lam, data: u0.clone() };
            let mut v_post: Vec<Vec<C>> = Vec::with_capacity(l_n);
            let mut w_out: Vec<Vec<C>> = Vec::with_capacity(l_n);
            for l in 0..l_n {
                u.apply_phase(&eff[l]);
                v_post.push(u.data.clone());
                u.propagate(self.dists[l]);
                w_out.push(u.data.clone());
            }
            // backward: errors injected at each depth tap for THIS color's targets
            let tap_of = |l: usize| self.read_after.iter().position(|&r| r == l);
            let mut a = vec![C::zero(); np];
            for l in (0..l_n).rev() {
                let mut big = a.clone();
                if let Some(k) = tap_of(l) {
                    let t = &targets[ci][k];
                    let w = &w_out[l];
                    for i in 0..np {
                        let inten = w[i].abs2();
                        let diff = inten - t[i];
                        loss += diff * diff;
                        big[i] = big[i].add(w[i].scale(2.0 * diff));
                    }
                }
                let mut bf = Field { n, dx: self.dx, lambda: lam, data: big };
                bf.propagate(-self.dists[l]);
                let gl = im_conj_mul(&v_post[l], &bf.data);
                for i in 0..np { grad_m_tot[l][i] += g * gl[i]; } // chain ∂φ_λ/∂φ₀ = g
                for i in 0..np { a[i] = bf.data[i].mul(C::expi(-eff[l][i])); }
            }
            let gin = im_conj_mul(&u0, &a);
            for i in 0..np { grad_in_tot[i] += g * gin[i]; }
        }

        const MOM: f64 = 0.9;
        for i in 0..np {
            self.vel_input[i] = MOM * self.vel_input[i] + grad_in_tot[i];
            self.input_phase[i] -= lr * self.vel_input[i];
        }
        for l in 0..l_n {
            for i in 0..np {
                self.vel_masks[l][i] = MOM * self.vel_masks[l][i] + grad_m_tot[l][i];
                self.masks[l][i] -= lr * self.vel_masks[l][i];
            }
        }
        loss
    }
}

/// TILTED-MANIFOLD decoder — projects an image onto a readout surface that is NOT a parallel
/// axis-normal plane. All published diffractive projection reads on flat planes perpendicular to
/// the optical axis; here the readout is a plane TILTED about the y-axis, so each column ix sits
/// at its own propagation distance z(ix) = z_center + tilt·(ix − cx). Implemented by splitting the
/// aperture into `bands` column-strips, propagating the decoder output to each strip's center
/// distance, and reading that strip there (band-discretized tilt). Trained by the adjoint method:
/// each strip's error back-propagates by its own −z to a shared adjoint at the decoder output.
/// This addresses an unaddressed case (tilted/curved manifolds with a trained diffractive decoder).
pub struct TiltedDecoder {
    pub n: usize,
    pub dx: f64,
    pub lambda: f64,
    pub d: f64,                 // inter-mask propagation distance
    pub z_center: f64,          // readout distance at the aperture center column
    pub tilt: f64,              // dz per column (meters); 0 = flat plane
    pub bands: usize,           // column-strip discretization of the tilt
    pub input_phase: Vec<f64>,
    pub masks: Vec<Vec<f64>>,
    pub vel_input: Vec<f64>,
    pub vel_masks: Vec<Vec<f64>>,
}

impl TiltedDecoder {
    pub fn new(n: usize, dx: f64, lambda: f64, d: f64, z_center: f64, tilt: f64, bands: usize,
               input_phase: Vec<f64>, masks: Vec<Vec<f64>>) -> TiltedDecoder {
        let np = n * n;
        let vel_masks = masks.iter().map(|_| vec![0.0; np]).collect();
        TiltedDecoder { n, dx, lambda, d, z_center, tilt, bands, input_phase, masks,
            vel_input: vec![0.0; np], vel_masks }
    }

    // column band [c0, c1) and its center-column propagation distance for band b
    fn band(&self, b: usize) -> (usize, usize, f64) {
        let n = self.n;
        let cpb = n / self.bands;
        let c0 = b * cpb;
        let c1 = if b == self.bands - 1 { n } else { (b + 1) * cpb };
        let col_center = (c0 + c1) as f64 / 2.0;
        let z = self.z_center + self.tilt * (col_center - n as f64 / 2.0);
        (c0, c1, z)
    }

    // push input through the mask stack → decoder output field
    fn output_field(&self) -> Field {
        let mut u = Field { n: self.n, dx: self.dx, lambda: self.lambda,
            data: self.input_phase.iter().map(|&p| C::expi(p)).collect() };
        for m in &self.masks { u.apply_phase(m); u.propagate(self.d); }
        u
    }

    /// Intensity on the tilted readout surface (full n×n image, assembled from the column strips).
    pub fn tilted_readout(&self) -> Vec<f64> {
        let n = self.n;
        let u_out = self.output_field();
        let mut img = vec![0.0; n * n];
        for b in 0..self.bands {
            let (c0, c1, z) = self.band(b);
            let mut f = u_out.clone();
            f.propagate(z);
            for iy in 0..n { for ix in c0..c1 { img[iy * n + ix] = f.data[iy * n + ix].abs2(); } }
        }
        img
    }

    /// Intensity on a FLAT plane at `z` (to show the image lives on the tilt, not a flat plane).
    pub fn flat_readout(&self, z: f64) -> Vec<f64> {
        let mut f = self.output_field();
        f.propagate(z);
        f.intensity()
    }

    /// One adjoint step toward `target` defined on the tilted surface. Returns pre-update loss.
    pub fn train_step(&mut self, target: &[f64], lr: f64) -> f64 {
        let n = self.n;
        let np = n * n;
        // forward, storing post-mask fields for the mask backprop
        let u0: Vec<C> = self.input_phase.iter().map(|&p| C::expi(p)).collect();
        let mut u = Field { n, dx: self.dx, lambda: self.lambda, data: u0.clone() };
        let mut postmask: Vec<Vec<C>> = Vec::with_capacity(self.masks.len());
        for m in &self.masks { u.apply_phase(m); postmask.push(u.data.clone()); u.propagate(self.d); }
        let u_out = u; // decoder output field

        // tilted readout: per band propagate to z_b, take its columns, accumulate adjoint at u_out
        let mut e_out = vec![C::zero(); np];
        let mut loss = 0.0;
        for b in 0..self.bands {
            let (c0, c1, z) = self.band(b);
            let mut f = u_out.clone();
            f.propagate(z);
            let mut eb = vec![C::zero(); np]; // error only in this band's columns
            for iy in 0..n {
                for ix in c0..c1 {
                    let idx = iy * n + ix;
                    let inten = f.data[idx].abs2();
                    let diff = inten - target[idx];
                    loss += diff * diff;
                    eb[idx] = f.data[idx].scale(2.0 * diff);
                }
            }
            let mut ebf = Field { n, dx: self.dx, lambda: self.lambda, data: eb };
            ebf.propagate(-z); // adjoint of propagate(z)
            for i in 0..np { e_out[i] = e_out[i].add(ebf.data[i]); }
        }

        // backprop through the diffractive masks (same structure as Decoder)
        let mut e = Field { n, dx: self.dx, lambda: self.lambda, data: e_out };
        let l_n = self.masks.len();
        let mut grads: Vec<Vec<f64>> = vec![Vec::new(); l_n];
        for l in (0..l_n).rev() {
            e.propagate(-self.d);
            grads[l] = im_conj_mul(&postmask[l], &e.data);
            for i in 0..np { e.data[i] = e.data[i].mul(C::expi(-self.masks[l][i])); }
        }
        let grad_in = im_conj_mul(&u0, &e.data);

        const MOM: f64 = 0.9;
        for i in 0..np {
            self.vel_input[i] = MOM * self.vel_input[i] + grad_in[i];
            self.input_phase[i] -= lr * self.vel_input[i];
        }
        for l in 0..l_n {
            for i in 0..np {
                self.vel_masks[l][i] = MOM * self.vel_masks[l][i] + grads[l][i];
                self.masks[l][i] -= lr * self.vel_masks[l][i];
            }
        }
        loss
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn max_abs_diff(a: &[C], b: &[C]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x.sub(*y).abs()).fold(0.0, f64::max)
    }

    #[test]
    fn fft_roundtrip_1d() {
        let n = 64;
        let mut a: Vec<C> = (0..n).map(|i| C::new((i as f64 * 0.3).sin(), (i as f64 * 0.1).cos())).collect();
        let orig = a.clone();
        fft1(&mut a, false);
        fft1(&mut a, true);
        assert!(max_abs_diff(&a, &orig) < 1e-10, "1D FFT round-trip failed");
    }

    #[test]
    fn fft_roundtrip_2d() {
        let n = 32;
        let mut d: Vec<C> = (0..n * n).map(|i| C::new((i as f64 * 0.017).sin(), 0.0)).collect();
        let orig = d.clone();
        fft2(&mut d, n, false);
        fft2(&mut d, n, true);
        assert!(max_abs_diff(&d, &orig) < 1e-9, "2D FFT round-trip failed");
    }

    #[test]
    fn propagation_is_reversible() {
        // Propagate forward then back; a band-limited (smooth) field must return.
        let n = 64;
        let dx = 2e-6;
        let lambda = 0.5e-6;
        let z = 100e-6;
        let f0 = gaussian(n, dx, lambda, 12e-6);
        let mut f = f0.clone();
        f.propagate(z);
        f.propagate(-z);
        let rel = max_abs_diff(&f.data, &f0.data) / f0.data.iter().map(|c| c.abs()).fold(0.0, f64::max);
        assert!(rel < 1e-3, "propagation not reversible: rel err {rel}");
    }

    #[test]
    fn propagation_conserves_energy() {
        // Angular-spectrum propagation of a band-limited field conserves energy.
        let n = 64;
        let dx = 2e-6;
        let lambda = 0.5e-6;
        let f0 = gaussian(n, dx, lambda, 12e-6);
        let e0 = f0.energy();
        let mut f = f0.clone();
        f.propagate(80e-6);
        let e1 = f.energy();
        let ratio = e1 / e0;
        assert!((ratio - 1.0).abs() < 1e-2, "energy not conserved: ratio {ratio}");
    }

    #[test]
    fn phase_mask_is_lossless() {
        // A pure phase mask must not change energy.
        let n = 32;
        let mut f = gaussian(n, 2e-6, 0.5e-6, 10e-6);
        let e0 = f.energy();
        let phase: Vec<f64> = (0..n * n).map(|i| (i as f64 * 0.137) % (2.0 * PI)).collect();
        f.apply_phase(&phase);
        assert!((f.energy() / e0 - 1.0).abs() < 1e-12, "phase mask changed energy");
    }

    #[test]
    fn diffractive_decoder_runs_and_reads_two_planes() {
        // 2-layer diffractive decoder with arbitrary phase masks: verify the whole stack
        // is energy-preserving (masks + propagation are lossless) and that we can read a
        // nonzero intensity at two distinct axial planes — the snapshot multi-plane readout.
        let n = 64;
        let dx = 2e-6;
        let lambda = 0.5e-6;
        let masks: Vec<Vec<f64>> = (0..2)
            .map(|l| (0..n * n).map(|i| ((i + l * 7) as f64 * 0.13).sin() * 3.0).collect())
            .collect();
        let d2nn = Diffractive::new(n, dx, lambda, 60e-6, masks);
        let input = gaussian(n, dx, lambda, 14e-6);
        let e0 = input.energy();
        let out = d2nn.forward(&input);
        assert!((out.energy() / e0 - 1.0).abs() < 1e-2, "decoder not energy-preserving");
        let plane_a: f64 = d2nn.intensity_at(&input, 0.0).iter().sum();
        let plane_b: f64 = d2nn.intensity_at(&input, 40e-6).iter().sum();
        assert!(plane_a > 0.0 && plane_b > 0.0, "readout planes empty");
    }

    #[test]
    fn decoder_learns_two_plane_projection() {
        // THE reproduction: train one input snapshot + diffractive masks so the SAME field
        // shows target A (left spot) at plane A and target B (right spot) at plane B.
        // If the adjoint is correct, the loss falls sharply — that's the 2-plane baseline.
        let n = 32;
        let dx = 4e-6;
        let lambda = 0.5e-6;
        let np = n * n;
        // two distinct targets, each normalized to the field energy (a unit-amplitude input
        // conserves total intensity = n*n at every plane, so targets must sum to ~n*n).
        let blob = |cx: f64, cy: f64| -> Vec<f64> {
            let mut t = vec![0.0; np];
            let mut s = 0.0;
            for iy in 0..n {
                for ix in 0..n {
                    let r2 = (ix as f64 - cx).powi(2) + (iy as f64 - cy).powi(2);
                    let v = (-r2 / 16.0).exp();
                    t[iy * n + ix] = v;
                    s += v;
                }
            }
            for v in t.iter_mut() { *v *= np as f64 / s; }
            t
        };
        let planes = vec![(0.0, blob(10.0, 16.0)), (60e-6, blob(22.0, 16.0))];
        // deterministic small random init (no rand dep)
        let mut seed: u64 = 0x1234_5678_9abc_def0;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f64 / (1u64 << 24) as f64 - 0.5
        };
        let input_phase: Vec<f64> = (0..np).map(|_| rnd() * 0.2).collect();
        let masks: Vec<Vec<f64>> = (0..3).map(|_| (0..np).map(|_| rnd() * 0.2).collect()).collect();
        let mut dec = Decoder::new(n, dx, lambda, 80e-6, input_phase, masks);

        let l0 = dec.train_step(&planes, 0.0); // initial loss (lr=0 → no update)
        let mut l = l0;
        for step in 0..800 {
            l = dec.train_step(&planes, 8e-3);
            if step % 100 == 0 {
                eprintln!("[decoder] step {step:4}: loss={l:.4e}  ({:.1}% of start)", 100.0 * l / l0);
            }
        }
        eprintln!("[decoder] 2-plane FINAL  {l0:.4e} -> {l:.4e}  ({:.1}% of start)", 100.0 * l / l0);
        assert!(l < 0.5 * l0, "adjoint did not reduce loss enough: {l0:.4e} -> {l:.4e}");
    }

    #[test]
    fn decoder_learns_three_plane_volume() {
        // NEXT LEVEL over the 2-plane baseline: a true 3D volume. ONE input snapshot is
        // projected into THREE distinct images at three axial depths — a single bright spot
        // that flies through 3D space (left -> center -> right) as you scan focus. The honest
        // test is both the squared-error loss falling hard AND each plane's image correlating
        // with ITS OWN target far more than with the others (low inter-plane crosstalk = real
        // 3D addressing, not one blurry average).
        //
        // FRONTIER NOTE (measured, not assumed): four single-spot planes do NOT cleanly resolve
        // in this architecture, and — surprisingly — going 32×32 -> 64×64 (4× the diffractive
        // DOF) did NOT help (inner self-corr stuck ~0.37, crosstalk ~0.53). The bottleneck is
        // NOT capacity: all masks sit BEFORE the readout volume, so the in-transit middle depths
        // are fully determined by the boundary field with zero independent control. Three planes
        // = one controllable middle, which works; beating four needs a DIFFERENT architecture
        // (diffractive layers INTERLEAVED through the readout volume, one control surface per
        // plane), which is the next invention — not a bigger grid.
        let n = 32;
        let dx = 4e-6;
        let lambda = 0.5e-6;
        let np = n * n;
        // diffraction-limited spot: a Gaussian whose width respects what this NA system can
        // actually form (sharper-than-diffraction targets are physically unachievable, so
        // demanding them just frustrates the optimizer — broader spots are the honest target).
        let blob = |cx: f64, cy: f64| -> Vec<f64> {
            let mut t = vec![0.0; np];
            let mut s = 0.0;
            for iy in 0..n {
                for ix in 0..n {
                    let r2 = (ix as f64 - cx).powi(2) + (iy as f64 - cy).powi(2);
                    let v = (-r2 / 20.0).exp();
                    t[iy * n + ix] = v;
                    s += v;
                }
            }
            for v in t.iter_mut() { *v *= np as f64 / s; }
            t
        };
        // three well-separated depths, spot flying left -> center -> right through the volume
        let planes = vec![
            (0.0,    blob( 9.0, 16.0)), // near plane: left
            (90e-6,  blob(16.0, 16.0)), // mid plane:  center (the controllable middle)
            (180e-6, blob(23.0, 16.0)), // far plane:  right
        ];
        let mut seed: u64 = 0xC0FFEE_1234_5678;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f64 / (1u64 << 24) as f64 - 0.5
        };
        let input_phase: Vec<f64> = (0..np).map(|_| rnd() * 0.2).collect();
        // deeper stack (6 diffractive layers) for the volumetric capacity
        let masks: Vec<Vec<f64>> = (0..6).map(|_| (0..np).map(|_| rnd() * 0.2).collect()).collect();
        let mut dec = Decoder::new(n, dx, lambda, 70e-6, input_phase, masks);

        // cosine-annealed lr: hot enough to explore early, cooled to settle into a deep basin
        // (a fixed hot lr just oscillates on the multi-plane gradient; annealing lets all three
        // planes resolve at once).
        let l0 = dec.train_step(&planes, 0.0);
        let mut l = l0;
        let steps = 4000;
        let (lr_hi, lr_lo) = (9e-3_f64, 3e-4_f64);
        for step in 0..steps {
            let frac = step as f64 / steps as f64;
            let lr = lr_lo + 0.5 * (lr_hi - lr_lo) * (1.0 + (PI * frac).cos());
            l = dec.train_step(&planes, lr);
            if step % 500 == 0 {
                eprintln!("[volume] step {step:4}: loss={l:.4e}  ({:.1}% of start)  lr={lr:.1e}", 100.0 * l / l0);
            }
        }

        // ---- honest per-plane fidelity + crosstalk report ----
        let snapshot = Field {
            n, dx, lambda,
            data: dec.input_phase.iter().map(|&p| C::expi(p)).collect(),
        };
        // propagate the trained snapshot through the trained masks, then to each depth
        let mut base = snapshot.clone();
        for m in &dec.masks { base.apply_phase(m); base.propagate(dec.d); }
        let outs: Vec<Vec<f64>> = planes.iter().map(|(z, _)| {
            let mut f = base.clone();
            if *z != 0.0 { f.propagate(*z); }
            f.intensity()
        }).collect();

        let mut diag_sum = 0.0;
        let mut worst_diag = 1.0_f64;
        let mut worst_crosstalk = -1.0_f64;
        for (i, (_, ti)) in planes.iter().enumerate() {
            let self_c = correlation(&outs[i], ti);
            diag_sum += self_c;
            worst_diag = worst_diag.min(self_c);
            // crosstalk: this plane's image vs every OTHER plane's target
            let mut cross = String::new();
            for (j, (_, tj)) in planes.iter().enumerate() {
                if i == j { continue; }
                let c = correlation(&outs[i], tj);
                worst_crosstalk = worst_crosstalk.max(c);
                cross.push_str(&format!(" x{j}={c:+.2}"));
            }
            eprintln!("[volume] plane {i}: self-corr={self_c:+.3}  crosstalk[{cross} ]");
        }
        let mean_diag = diag_sum / planes.len() as f64;
        eprintln!("[volume] 3-plane FINAL loss {l0:.4e} -> {l:.4e} ({:.1}%)  mean self-corr={mean_diag:.3}  worst self={worst_diag:.3}  worst crosstalk={worst_crosstalk:.3}",
            100.0 * l / l0);

        // (1) the optimizer actually drove the volumetric loss down hard
        assert!(l < 0.5 * l0, "3-plane loss did not fall enough: {l0:.4e} -> {l:.4e}");
        // (2) EVERY plane shows its own target strongly (real image formation at all three depths)
        assert!(worst_diag > 0.5, "a plane failed to form its image: worst self-corr {worst_diag:.3}");
        // (3) real 3D addressing: each plane matches ITS target better than any other plane's
        assert!(worst_diag > worst_crosstalk + 0.1,
            "crosstalk too high — not distinct planes: worst self {worst_diag:.3} vs worst cross {worst_crosstalk:.3}");
    }

    #[test]
    fn interleaved_decoder_breaks_four_plane_wall() {
        // THE WALL: the plain Decoder (all masks before the readout volume) cannot resolve four
        // single-spot planes — inner self-corr ~0.37, crosstalk ~0.59, and 4× the grid DOF did
        // NOT help (architectural limit, not capacity). Here the SAME 4-plane diamond is given to
        // the INTERLEAVED decoder: a mask immediately before every plane, so each in-transit depth
        // is independently commanded. If the architecture is the fix, all four planes now resolve.
        let n = 32;
        let dx = 4e-6;
        let lambda = 0.5e-6;
        let np = n * n;
        let blob = |cx: f64, cy: f64| -> Vec<f64> {
            let mut t = vec![0.0; np];
            let mut s = 0.0;
            for iy in 0..n {
                for ix in 0..n {
                    let r2 = (ix as f64 - cx).powi(2) + (iy as f64 - cy).powi(2);
                    let v = (-r2 / 20.0).exp();
                    t[iy * n + ix] = v;
                    s += v;
                }
            }
            for v in t.iter_mut() { *v *= np as f64 / s; }
            t
        };
        // the exact diamond that defeated the plain decoder: left -> top -> right -> bottom
        let targets = vec![
            blob( 8.0, 16.0), // near:  left
            blob(16.0,  8.0), //        top
            blob(24.0, 16.0), //        right
            blob(16.0, 24.0), // far:   bottom
        ];
        let mut seed: u64 = 0xC0FFEE_1234_5678;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f64 / (1u64 << 24) as f64 - 0.5
        };
        // 14 layers. The first readout is tapped deeper (after 5 masks, not 2) so the shallowest
        // plane isn't starved of upstream shaping — then a tap every 3rd layer. Each plane gets a
        // dedicated stack of control masks immediately before it (planes at 5d, 8d, 11d, 14d).
        let l_layers = 14;
        let d = 18e-6;
        let input_phase: Vec<f64> = (0..np).map(|_| rnd() * 0.2).collect();
        let masks: Vec<Vec<f64>> = (0..l_layers).map(|_| (0..np).map(|_| rnd() * 0.2).collect()).collect();
        let dists = vec![d; l_layers];
        let read_after = vec![4usize, 7, 10, 13];
        let mut dec = InterleavedDecoder::new(n, dx, lambda, input_phase, masks, dists, read_after);

        let l0 = dec.train_step(&targets, 0.0);
        let mut l = l0;
        let steps = 6000;
        let (lr_hi, lr_lo) = (9e-3_f64, 3e-4_f64);
        for step in 0..steps {
            let frac = step as f64 / steps as f64;
            let lr = lr_lo + 0.5 * (lr_hi - lr_lo) * (1.0 + (PI * frac).cos());
            l = dec.train_step(&targets, lr);
            if step % 500 == 0 {
                eprintln!("[interleaved] step {step:4}: loss={l:.4e}  ({:.1}% of start)  lr={lr:.1e}", 100.0 * l / l0);
            }
        }

        // ---- per-plane fidelity + crosstalk ----
        let outs = dec.readouts();
        let mut diag_sum = 0.0;
        let mut worst_diag = 1.0_f64;
        let mut worst_crosstalk = -1.0_f64;
        for i in 0..targets.len() {
            let self_c = correlation(&outs[i], &targets[i]);
            diag_sum += self_c;
            worst_diag = worst_diag.min(self_c);
            let mut cross = String::new();
            for j in 0..targets.len() {
                if i == j { continue; }
                let c = correlation(&outs[i], &targets[j]);
                worst_crosstalk = worst_crosstalk.max(c);
                cross.push_str(&format!(" x{j}={c:+.2}"));
            }
            eprintln!("[interleaved] plane {i}: self-corr={self_c:+.3}  crosstalk[{cross} ]");
        }
        let mean_diag = diag_sum / targets.len() as f64;
        eprintln!("[interleaved] 4-plane FINAL loss {l0:.4e} -> {l:.4e} ({:.1}%)  mean self-corr={mean_diag:.3}  worst self={worst_diag:.3}  worst crosstalk={worst_crosstalk:.3}",
            100.0 * l / l0);

        // The wall-break criteria. The plain Decoder FAILS these at four planes: its inner planes
        // sit at self-corr ~0.35 with crosstalk ~0.59 — i.e. an inner plane's image looks MORE
        // like a neighbour's target than its own (crosstalk > self = no 3D addressing). The fix is
        // architectural, so the bar is the addressing metric, not the raw squared-error loss —
        // which has a hard physical floor (~0.69): an energy-conserving field cannot pack all of
        // its conserved energy into four tiny spots at once, so a scattered-light pedestal always
        // remains. Correlation (scale-invariant) is the honest image-fidelity measure.
        assert!(l < 0.85 * l0, "loss did not improve: {l0:.4e} -> {l:.4e}");
        // (1) every one of the four planes forms its own image:
        assert!(worst_diag > 0.5, "a plane failed to form its image: worst self-corr {worst_diag:.3}");
        // (2) real 3D addressing — EVERY plane matches its own target better than ANY other plane's
        //     (this is the exact thing the plain decoder cannot do at four planes):
        assert!(worst_diag > worst_crosstalk,
            "not self-dominant — crosstalk wins somewhere: worst self {worst_diag:.3} vs worst cross {worst_crosstalk:.3}");
    }

    #[test]
    fn interleaved_decoder_eight_plane_helix() {
        // SCALE UP + a real 3D trajectory: EIGHT planes where the spot traces a HELIX through the
        // volume — a circle in (x,y) against depth in z, a corkscrew you'd watch the point spiral
        // along as you scan focus. 2× the planes of the wall-break test; the interleaved control-
        // surface-per-plane architecture is what makes it scale. Honest metric is per-plane
        // correlation + self-dominance (squared-error has the same energy-conservation floor).
        let n = 32;
        let dx = 4e-6;
        let lambda = 0.5e-6;
        let np = n * n;
        let blob = |cx: f64, cy: f64| -> Vec<f64> {
            let mut t = vec![0.0; np];
            let mut s = 0.0;
            for iy in 0..n {
                for ix in 0..n {
                    let r2 = (ix as f64 - cx).powi(2) + (iy as f64 - cy).powi(2);
                    let v = (-r2 / 20.0).exp();
                    t[iy * n + ix] = v;
                    s += v;
                }
            }
            for v in t.iter_mut() { *v *= np as f64 / s; }
            t
        };
        // 3D trajectory: a GOLDEN-ANGLE SPIRAL winding outward through depth (the sunflower-seed
        // pattern — 137.5° per step + radius ∝ √k maximizes the separation between ALL spots, so
        // every one of the 8 depths is a distinct, well-separated position; a vortex through the
        // volume). A naive constant-angle helix would retrace itself (90°×8 = 2 turns → plane 0
        // and plane 4 share an XY spot, indistinguishable by image).
        let k_planes = 8usize;
        let (cx0, cy0) = (16.0_f64, 16.0_f64);
        let golden = PI * (3.0 - 5.0_f64.sqrt()); // ≈137.5° in radians
        let targets: Vec<Vec<f64>> = (0..k_planes).map(|k| {
            let theta = k as f64 * golden;
            let r = 3.6 * ((k + 1) as f64).sqrt();
            blob(cx0 + r * theta.cos(), cy0 + r * theta.sin())
        }).collect();

        let mut seed: u64 = 0x5151_C0DE_F00D_1111;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f64 / (1u64 << 24) as f64 - 0.5
        };
        // one dedicated control mask per plane, with a deeper first tap so the shallowest plane
        // isn't starved: taps at [3,5,7,9,11,13,15,17] over 18 layers (plane 0 gets 4 masks, the
        // rest 2 each), planes interleaved at 4d,6d,...,18d.
        let l_layers = 18;
        let d = 14e-6;
        let input_phase: Vec<f64> = (0..np).map(|_| rnd() * 0.2).collect();
        let masks: Vec<Vec<f64>> = (0..l_layers).map(|_| (0..np).map(|_| rnd() * 0.2).collect()).collect();
        let dists = vec![d; l_layers];
        let read_after = vec![3usize, 5, 7, 9, 11, 13, 15, 17];
        assert_eq!(read_after.len(), k_planes);
        let mut dec = InterleavedDecoder::new(n, dx, lambda, input_phase, masks, dists, read_after);

        let l0 = dec.train_step(&targets, 0.0);
        let mut l = l0;
        let steps = 8000;
        let (lr_hi, lr_lo) = (9e-3_f64, 2e-4_f64);
        for step in 0..steps {
            let frac = step as f64 / steps as f64;
            let lr = lr_lo + 0.5 * (lr_hi - lr_lo) * (1.0 + (PI * frac).cos());
            l = dec.train_step(&targets, lr);
            if step % 1000 == 0 {
                eprintln!("[helix] step {step:5}: loss={l:.4e}  ({:.1}% of start)  lr={lr:.1e}", 100.0 * l / l0);
            }
        }

        let outs = dec.readouts();
        let mut diag_sum = 0.0;
        let mut worst_diag = 1.0_f64;
        let mut worst_crosstalk = -1.0_f64;
        let mut n_self_dominant = 0;
        for i in 0..k_planes {
            let self_c = correlation(&outs[i], &targets[i]);
            diag_sum += self_c;
            worst_diag = worst_diag.min(self_c);
            let mut max_cross = -1.0_f64;
            for j in 0..k_planes {
                if i == j { continue; }
                let c = correlation(&outs[i], &targets[j]);
                max_cross = max_cross.max(c);
            }
            worst_crosstalk = worst_crosstalk.max(max_cross);
            if self_c > max_cross { n_self_dominant += 1; }
            eprintln!("[helix] plane {i}: self-corr={self_c:+.3}  max-crosstalk={max_cross:+.3}  {}",
                if self_c > max_cross { "self-dominant ✔" } else { "LEAKS ✘" });
        }
        let mean_diag = diag_sum / k_planes as f64;
        eprintln!("[helix] 8-plane FINAL loss {l0:.4e} -> {l:.4e} ({:.1}%)  mean self-corr={mean_diag:.3}  worst self={worst_diag:.3}  worst crosstalk={worst_crosstalk:.3}  self-dominant {n_self_dominant}/{k_planes}",
            100.0 * l / l0);

        assert!(l < 0.9 * l0, "loss did not improve: {l0:.4e} -> {l:.4e}");
        // every plane forms a real image (lower bar than 4-plane: 8 spots crowd the same volume)
        assert!(worst_diag > 0.4, "a plane failed to form its image: worst self-corr {worst_diag:.3}");
        // the architecture scales: all 8 planes remain self-dominant (each matches its own target best)
        assert!(n_self_dominant == k_planes,
            "only {n_self_dominant}/{k_planes} planes self-dominant — trajectory not cleanly resolved");
    }

    #[test]
    fn interleaved_decoder_projects_extended_images() {
        // EXTENDED IMAGES, not points — what the Ozcan snapshot-3D decoder actually does. One
        // snapshot is decoded into four DIFFERENT letters at four depths: it spells "IRON" as you
        // scan focus through the volume. Extended images are EASIER than spots (a point demands all
        // the conserved energy in a few pixels = the MSE pedestal; an image spreads it), so we
        // expect both higher per-plane fidelity AND a far lower squared-error floor.
        let n = 32;
        let dx = 4e-6;
        let lambda = 0.5e-6;
        let np = n * n;
        // 5×7 block font rasterized onto the grid (scale 4 → 20×28, centred), normalized to the
        // conserved per-plane energy (sum = np).
        let letter = |rows: [&str; 7]| -> Vec<f64> {
            let (scale, x0, y0) = (4usize, 6usize, 2usize);
            let mut t = vec![0.0; np];
            for (fr, row) in rows.iter().enumerate() {
                for (fc, ch) in row.chars().enumerate() {
                    if ch == '1' {
                        for dy in 0..scale {
                            for dxp in 0..scale {
                                let ix = x0 + fc * scale + dxp;
                                let iy = y0 + fr * scale + dy;
                                t[iy * n + ix] = 1.0;
                            }
                        }
                    }
                }
            }
            let s: f64 = t.iter().sum();
            for v in t.iter_mut() { *v *= np as f64 / s; }
            t
        };
        let targets = vec![
            letter(["11111", "00100", "00100", "00100", "00100", "00100", "11111"]), // I
            letter(["11110", "10001", "10001", "11110", "10100", "10010", "10001"]), // R
            letter(["01110", "10001", "10001", "10001", "10001", "10001", "01110"]), // O
            letter(["10001", "11001", "10101", "10011", "10001", "10001", "10001"]), // N
        ];

        let mut seed: u64 = 0x1209_BEEF_0000_0001; // distinct seed
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f64 / (1u64 << 24) as f64 - 0.5
        };
        // same interleaved config that broke the 4-plane wall (control mask per plane, deeper first tap)
        let l_layers = 14;
        let d = 18e-6;
        let input_phase: Vec<f64> = (0..np).map(|_| rnd() * 0.2).collect();
        let masks: Vec<Vec<f64>> = (0..l_layers).map(|_| (0..np).map(|_| rnd() * 0.2).collect()).collect();
        let dists = vec![d; l_layers];
        let read_after = vec![4usize, 7, 10, 13];
        let mut dec = InterleavedDecoder::new(n, dx, lambda, input_phase, masks, dists, read_after);

        let l0 = dec.train_step(&targets, 0.0);
        let mut l = l0;
        let steps = 6000;
        let (lr_hi, lr_lo) = (8e-3_f64, 2e-4_f64);
        for step in 0..steps {
            let frac = step as f64 / steps as f64;
            let lr = lr_lo + 0.5 * (lr_hi - lr_lo) * (1.0 + (PI * frac).cos());
            l = dec.train_step(&targets, lr);
            if step % 1000 == 0 {
                eprintln!("[IRON] step {step:5}: loss={l:.4e}  ({:.1}% of start)  lr={lr:.1e}", 100.0 * l / l0);
            }
        }

        let names = ["I", "R", "O", "N"];
        let outs = dec.readouts();
        let mut diag_sum = 0.0;
        let mut worst_diag = 1.0_f64;
        let mut all_dominant = true;
        for i in 0..targets.len() {
            let self_c = correlation(&outs[i], &targets[i]);
            diag_sum += self_c;
            worst_diag = worst_diag.min(self_c);
            let mut max_cross = -1.0_f64;
            for j in 0..targets.len() {
                if i == j { continue; }
                max_cross = max_cross.max(correlation(&outs[i], &targets[j]));
            }
            if self_c <= max_cross { all_dominant = false; }
            eprintln!("[IRON] plane {i} ('{}'): self-corr={self_c:+.3}  max-crosstalk={max_cross:+.3}  {}",
                names[i], if self_c > max_cross { "✔" } else { "✘" });
        }
        let mean_diag = diag_sum / targets.len() as f64;
        eprintln!("[IRON] spells I-R-O-N: FINAL loss {l0:.4e} -> {l:.4e} ({:.1}%)  mean self-corr={mean_diag:.3}  worst self={worst_diag:.3}",
            100.0 * l / l0);

        // extended images: lower MSE floor than spots AND high fidelity
        assert!(l < 0.5 * l0, "extended-image loss did not fall enough: {l0:.4e} -> {l:.4e}");
        assert!(worst_diag > 0.7, "a letter did not form clearly: worst self-corr {worst_diag:.3}");
        assert!(all_dominant, "a plane was not self-dominant — letters not cleanly separated");
    }

    // --- SEAM 1: fabrication-constrained (quantized-phase) projection capacity ----------------
    // The genuinely-unpublished surface: projection fidelity vs BITS-OF-PHASE vs #PLANES. The
    // whole quantization-aware-training literature reports CLASSIFICATION accuracy under low-bit
    // phase; nobody has published the projection-fidelity penalty. This also de-risks fabrication:
    // it says how many planes survive 1/2/3/4-bit etched masks before we commit to the cleanroom.
    // #[ignore]d (trains ~10 decoders, ~3 min) — run with: cargo test --release -- --ignored sweep

    // an extended "streak" image (elongated soft Gaussian) at (cx,cy), oriented by `angle`.
    fn streak(n: usize, cx: f64, cy: f64, angle: f64, sigl: f64, sigw: f64) -> Vec<f64> {
        let np = n * n;
        let (ca, sa) = (angle.cos(), angle.sin());
        let mut t = vec![0.0; np];
        let mut s = 0.0;
        for iy in 0..n {
            for ix in 0..n {
                let dx = ix as f64 - cx;
                let dy = iy as f64 - cy;
                let u = dx * ca + dy * sa;
                let v = -dx * sa + dy * ca;
                let val = (-(u * u) / (2.0 * sigl * sigl) - (v * v) / (2.0 * sigw * sigw)).exp();
                t[iy * n + ix] = val;
                s += val;
            }
        }
        for x in t.iter_mut() { *x *= np as f64 / s; }
        t
    }

    // K distinct extended targets: streaks at golden-spiral positions with varying orientation.
    fn make_targets(n: usize, k: usize) -> Vec<Vec<f64>> {
        let golden = PI * (3.0 - 5.0_f64.sqrt());
        (0..k).map(|i| {
            let theta = i as f64 * golden;
            let r = 3.0 * ((i + 1) as f64).sqrt();
            let cx = n as f64 / 2.0 + r * theta.cos();
            let cy = n as f64 / 2.0 + r * theta.sin();
            streak(n, cx, cy, i as f64 * 0.7, 5.0, 1.6)
        }).collect()
    }

    // train one decoder (K planes, given layer config, optional phase bits) and return
    // (mean self-corr, mean PSNR dB, #self-dominant planes).
    fn train_and_eval(n: usize, dx: f64, lambda: f64, l_layers: usize, read_after: Vec<usize>,
                      d: f64, bits: Option<u32>, targets: &[Vec<f64>], steps: usize, seed0: u64)
                      -> (f64, f64, usize) {
        let np = n * n;
        let mut seed = seed0;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f64 / (1u64 << 24) as f64 - 0.5
        };
        let input_phase: Vec<f64> = (0..np).map(|_| rnd() * 0.2).collect();
        let masks: Vec<Vec<f64>> = (0..l_layers).map(|_| (0..np).map(|_| rnd() * 0.2).collect()).collect();
        let dists = vec![d; l_layers];
        let mut dec = InterleavedDecoder::new(n, dx, lambda, input_phase, masks, dists, read_after);
        if let Some(b) = bits { dec = dec.with_phase_bits(b); }
        let l0 = dec.train_step(targets, 0.0);
        let (lr_hi, lr_lo) = (8e-3_f64, 2e-4_f64);
        for step in 0..steps {
            let frac = step as f64 / steps as f64;
            let lr = lr_lo + 0.5 * (lr_hi - lr_lo) * (1.0 + (PI * frac).cos());
            dec.train_step(targets, lr);
        }
        let _ = l0;
        let outs = dec.readouts();
        let k = targets.len();
        let mut corr_sum = 0.0;
        let mut psnr_sum = 0.0;
        let mut dom = 0;
        for i in 0..k {
            let sc = correlation(&outs[i], &targets[i]);
            corr_sum += sc;
            psnr_sum += psnr(&outs[i], &targets[i]);
            let mut maxc = -1.0_f64;
            for j in 0..k { if i != j { maxc = maxc.max(correlation(&outs[i], &targets[j])); } }
            if sc > maxc { dom += 1; }
        }
        (corr_sum / k as f64, psnr_sum / k as f64, dom)
    }

    #[test]
    #[ignore]
    fn quantized_phase_capacity_sweep() {
        let (n, dx, lambda) = (32usize, 4e-6, 0.5e-6);
        let steps = 3000;
        // two plane counts, each with its tuned interleaved config
        let configs: [(usize, usize, Vec<usize>, f64); 2] = [
            (4, 14, vec![4, 7, 10, 13], 18e-6),
            (8, 18, vec![3, 5, 7, 9, 11, 13, 15, 17], 14e-6),
        ];
        let bit_levels: [Option<u32>; 5] = [None, Some(4), Some(3), Some(2), Some(1)];

        eprintln!("\n=== SEAM 1: projection fidelity vs bits-of-phase vs #planes (32x32, {steps} steps) ===");
        eprintln!("{:<9} | {:^22} | {:^22}", "phase", "K=4 planes", "K=8 planes");
        eprintln!("{:<9} | {:^22} | {:^22}", "", "corr / PSNR / dom", "corr / PSNR / dom");
        eprintln!("{}", "-".repeat(60));
        let mut corr = [[0.0f64; 2]; 5]; // [bit_level][config]
        let mut domf = [[0.0f64; 2]; 5]; // self-dominant FRACTION
        for (bi, bits) in bit_levels.iter().enumerate() {
            let mut cells = [String::new(), String::new()];
            for (ci, (k, l_layers, read_after, d)) in configs.iter().enumerate() {
                let targets = make_targets(n, *k);
                let (c, ps, dom) = train_and_eval(
                    n, dx, lambda, *l_layers, read_after.clone(), *d, *bits, &targets, steps, 0xABCD_1234 + ci as u64);
                corr[bi][ci] = c;
                domf[bi][ci] = dom as f64 / *k as f64;
                cells[ci] = format!("{c:.3} / {ps:5.1} / {dom}/{k}");
            }
            let label = match bits { None => "continuous".to_string(), Some(b) => format!("{b}-bit") };
            eprintln!("{:<9} | {:^22} | {:^22}", label, cells[0], cells[1]);
        }
        eprintln!("{}", "-".repeat(60));
        eprintln!("(corr = mean self-correlation, PSNR in dB after optimal scale, dom = self-dominant planes)\n");

        // index map: 0=continuous, 1=4bit, 2=3bit, 3=2bit, 4=1bit ; config 0=K4, 1=K8
        // FINDING 1: continuous phase projects cleanly at both plane counts (the measurement is real).
        assert!(corr[0][0] > 0.7, "continuous K=4 should project, got {:.3}", corr[0][0]);
        assert!(corr[0][1] > 0.55, "continuous K=8 should project, got {:.3}", corr[0][1]);
        // FINDING 2: quantization penalty is real and ordered — continuous > 3-bit > 1-bit, both K.
        assert!(corr[0][0] > corr[2][0] && corr[2][0] > corr[4][0], "K=4 not monotone in bits: {:?}", corr.iter().map(|r| r[0]).collect::<Vec<_>>());
        assert!(corr[0][1] > corr[2][1] && corr[2][1] > corr[4][1], "K=8 not monotone in bits: {:?}", corr.iter().map(|r| r[1]).collect::<Vec<_>>());
        // FINDING 3: 1-bit phase collapses multi-plane projection.
        assert!(corr[4][0] < 0.2 && corr[4][1] < 0.2, "1-bit should collapse, got K4={:.3} K8={:.3}", corr[4][0], corr[4][1]);
        // FINDING 4 (the headline interaction): more planes need more bits — at 2-bit the K=8 volume
        // loses a larger FRACTION of its planes than K=4 (capacity-vs-bits coupling).
        assert!(domf[3][0] > domf[3][1], "expected K=8 to lose more planes than K=4 at 2-bit: K4 frac={:.2} K8 frac={:.2}", domf[3][0], domf[3][1]);
    }

    // --- SEAM 2: color × depth — independent images per (wavelength, depth) from ONE decoder -----
    // Unpublished gap (2026): mono-multiplane (Işıl/Ozcan) and color-single-plane (wavelength-keyed
    // storage) exist separately; their product — full-color independent images at multiple
    // independent depths from a SINGLE passive diffractive volume — does not. One height-profile
    // mask stack, φ_λ=φ₀·(λ₀/λ), each color propagated with its own transfer function.
    // #[ignore]d (3 colors ≈ 3× cost) — run: cargo test --release -- --ignored color_depth
    #[test]
    #[ignore]
    fn color_depth_multiplexing() {
        let (n, dx) = (32usize, 4e-6);
        let np = n * n;
        let lambdas = vec![0.63e-6, 0.53e-6, 0.45e-6]; // R, G, B
        let lambda0 = 0.53e-6;                          // green reference
        let names = ["R", "G", "B"];
        let k_depths = 2usize;
        let colors = lambdas.len();

        // 6 distinct extended targets at golden-spiral positions, indexed by (color,depth). Same-
        // depth different-color targets sit at DIFFERENT positions → separable only by wavelength,
        // which is the genuine color-multiplexing test (not just depth/focus).
        let golden = PI * (3.0 - 5.0_f64.sqrt());
        let pos = |m: usize| -> (f64, f64) {
            let theta = m as f64 * golden;
            let r = 3.2 * ((m + 1) as f64).sqrt();
            (n as f64 / 2.0 + r * theta.cos(), n as f64 / 2.0 + r * theta.sin())
        };
        let targets: Vec<Vec<Vec<f64>>> = (0..colors).map(|c| {
            (0..k_depths).map(|k| {
                let m = c * k_depths + k;
                let (cx, cy) = pos(m);
                streak(n, cx, cy, m as f64 * 0.7, 5.0, 1.6)
            }).collect()
        }).collect();

        let mut seed: u64 = 0xC010_0DE7_7777_0001u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f64 / (1u64 << 24) as f64 - 0.5
        };
        let l_layers = 12;
        let d = 20e-6;
        let input_phase: Vec<f64> = (0..np).map(|_| rnd() * 0.2).collect();
        let masks: Vec<Vec<f64>> = (0..l_layers).map(|_| (0..np).map(|_| rnd() * 0.2).collect()).collect();
        let dists = vec![d; l_layers];
        let read_after = vec![5usize, 11];
        let mut dec = ChromaticDecoder::new(n, dx, lambda0, lambdas.clone(), input_phase, masks, dists, read_after);

        let l0 = dec.train_step(&targets, 0.0);
        let mut l = l0;
        let steps = 6000;
        let (lr_hi, lr_lo) = (7e-3_f64, 2e-4_f64);
        for step in 0..steps {
            let frac = step as f64 / steps as f64;
            let lr = lr_lo + 0.5 * (lr_hi - lr_lo) * (1.0 + (PI * frac).cos());
            l = dec.train_step(&targets, lr);
            if step % 1000 == 0 {
                eprintln!("[color×depth] step {step:5}: loss={l:.4e} ({:.1}%) lr={lr:.1e}", 100.0 * l / l0);
            }
        }

        // evaluate: every (color,depth) image must beat ALL 5 others (independent addressing
        // across BOTH axes). The hard sub-test is same-depth/different-color (pure wavelength
        // separation, no focus cue).
        let outs = dec.readouts();
        let total = colors * k_depths;
        let mut dom = 0;
        let mut worst_self = 1.0_f64;
        let mut worst_samedepth_leak = -1.0_f64;
        for c in 0..colors {
            for k in 0..k_depths {
                let self_c = correlation(&outs[c][k], &targets[c][k]);
                worst_self = worst_self.min(self_c);
                let mut maxc = -1.0_f64;
                for c2 in 0..colors {
                    for k2 in 0..k_depths {
                        if (c2, k2) != (c, k) {
                            let x = correlation(&outs[c][k], &targets[c2][k2]);
                            maxc = maxc.max(x);
                            if k2 == k { worst_samedepth_leak = worst_samedepth_leak.max(x); }
                        }
                    }
                }
                if self_c > maxc { dom += 1; }
                eprintln!("[color×depth] {} @depth{k}: self-corr={self_c:+.3} max-crosstalk={maxc:+.3} {}",
                    names[c], if self_c > maxc { "✔" } else { "✘" });
            }
        }
        eprintln!("[color×depth] FINAL ({:.1}% loss): {dom}/{total} (color,depth) images self-dominant  worst self-corr={worst_self:.3}  worst same-depth cross-color leak={worst_samedepth_leak:.3}", 100.0 * l / l0);

        // one passive decoder routes all 6 images by (wavelength, depth):
        assert!(dom == total, "only {dom}/{total} color×depth images self-dominant");
        assert!(worst_self > 0.5, "an image failed to form: worst self-corr {worst_self:.3}");
        // genuine color multiplexing: same-depth colors are separated (leak below the self floor)
        assert!(worst_samedepth_leak < worst_self,
            "same-depth colors not separated: leak {worst_samedepth_leak:.3} vs worst self {worst_self:.3}");
    }

    // --- THE THEORY CEILING: communication-mode (DOF) bound on projection capacity --------------
    // The seams give empirical fidelity-vs-{bits,planes,color} curves. This pins them to a first-
    // principles ceiling: a finite-aperture optical system passes only N ≈ 2c/π independent
    // channels (the Shannon number / prolate communication-mode count, Slepian–Pollak; Miller's
    // DOF theory). We VERIFY that count from the prolate spectrum our own solver computes, then map
    // it to optical geometry to get the per-plane image-DOF ceiling that bounds every seam result.
    #[test]
    fn communication_mode_dof_ceiling() {
        // (1) VERIFY the channel count: #{eigenvalues > 1/2} of the prolate operator ≈ 2c/π.
        let n = 140;
        eprintln!("\n=== communication-mode DOF: #(λ>½) vs Shannon number 2c/π ===");
        for &c in &[8.0_f64, 12.0, 16.0, 20.0, 24.0] {
            let ev = prolate_spectrum(n, c);
            let dof = ev.iter().filter(|&&l| l > 0.5).count();
            let shannon = 2.0 * c / PI;
            eprintln!("  c={c:5.1}  measured DOF={dof:2}  2c/π={shannon:5.2}  (spectrum knee: …{:.3} {:.3} | {:.3} {:.3}…)",
                ev[dof.saturating_sub(2)], ev[dof.saturating_sub(1)], ev[dof], ev[(dof + 1).min(n - 1)]);
            assert!((dof as f64 - shannon).abs() <= 2.0,
                "prolate DOF count {dof} should track Shannon number {shannon:.2}");
        }
        eprintln!("  → the eigenvalue spectrum has the sharp ~1→0 knee at 2c/π: a HARD channel ceiling.\n");

        // (2) MAP to optics. 1D Shannon number for free-space transport between apertures of widths
        // D_in,D_out at distance z: N₁ = D_in·D_out/(λz); the per-plane 2D image-DOF ceiling ≈ N₁².
        let dof_1d = |d_in: f64, d_out: f64, lambda: f64, z: f64| d_in * d_out / (lambda * z);
        let lambda = 0.5e-6;

        // our 32×32 sim segment (aperture 128µm, z≈18µm): deep near field → DOF ≫ pixel count.
        let sim = dof_1d(128e-6, 128e-6, lambda, 18e-6);
        let sim_pixels = 32.0 * 32.0;
        eprintln!("=== optical DOF ceiling ===");
        eprintln!("  our SIM segment: N₁≈{sim:.0}, per-plane 2D-DOF≈{:.2e} ≫ {sim_pixels} grid pixels",
            sim * sim);
        eprintln!("    → the sim is NOT information-limited; its limits (4-plane wall, etc.) were");
        eprintln!("      ARCHITECTURAL (one field can't be K images) — exactly what the seams showed.");

        // a realistic fabricated projector (1 mm aperture, 1 cm throw): DOF becomes the binding cap.
        let real = dof_1d(1e-3, 1e-3, lambda, 1e-2);
        eprintln!("  REAL projector (1mm aperture, 1cm): N₁≈{real:.0}, per-plane 2D-DOF≈{:.0} independent spots", real * real);
        eprintln!("  CEILING (the bound the seams live under):");
        eprintln!("    • one coherent field carries ≤ N₂=N₁² DOF; K PARALLEL planes from one field");
        eprintln!("      SHARE those modes ⇒ plain decoder: Σₖ(image DOF) ≤ N₂  (why >2 planes frustrate).");
        eprintln!("    • each interleaved control mask injects ≤ N₂ fresh DOF ⇒ K_max grows ~linearly");
        eprintln!("      with mask count  (why interleaving broke the wall).");
        eprintln!("    • a b-bit mask carries ≤ b·N₂ bits ⇒ usable DOF shrinks with bits ⇒ fewer planes");
        eprintln!("      survive low-bit phase  (seam-1's bits×planes coupling, now bounded not just measured).");
        eprintln!("    • C colors add an independent wavelength axis ⇒ capacity ×C  (seam-2 color×depth).\n");

        // (3) the bound must be CONSISTENT with the seams: the realistic per-plane DOF must vastly
        // exceed the handful of independent images we actually projected (we were nowhere near the
        // ceiling — honest: the seams are architecture/optimization results, the ceiling is the cap).
        assert!(real * real > 1000.0, "realistic projector should afford >1e3 DOF/plane, got {:.0}", real * real);
        assert!(sim * sim > sim_pixels, "near-field sim DOF should exceed pixel count (not info-limited)");
    }

    // --- SEAM 3: misalignment robustness via "vaccination" ------------------------------------
    // The lit check flagged that vaccination (training under random perturbation) was only ever
    // validated on diffractive CLASSIFICATION (forgiving argmax metric), never on dense multi-plane
    // PROJECTION. Here: train two identical 4-plane projectors — one naive, one VACCINATED (random
    // per-layer lateral mask shifts each step) — then measure how each degrades under a battery of
    // random fabrication/assembly misalignments. Claim: vaccination buys real robustness for dense
    // projection, at a modest clean-performance cost. #[ignore] (~1 min): run -- --ignored vaccin
    #[test]
    #[ignore]
    fn misalignment_robustness_vaccination() {
        let (n, dx, lambda) = (32usize, 4e-6, 0.5e-6);
        let np = n * n;
        let targets = make_targets(n, 4);
        let read_after = vec![4usize, 7, 10, 13];
        let (l_layers, d, steps) = (14usize, 18e-6, 4000usize);
        let vacc_mag: i32 = 1; // train-time perturbation magnitude (±px/layer) — a gentle "vaccine"
        let eval_draws = 16usize;

        // shared deterministic init so the only difference is the training perturbation
        let build = |seed0: u64| -> InterleavedDecoder {
            let mut seed = seed0;
            let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 40) as f64 / (1u64 << 24) as f64 - 0.5 };
            let input_phase: Vec<f64> = (0..np).map(|_| rnd() * 0.2).collect();
            let masks: Vec<Vec<f64>> = (0..l_layers).map(|_| (0..np).map(|_| rnd() * 0.2).collect()).collect();
            InterleavedDecoder::new(n, dx, lambda, input_phase, masks, vec![d; l_layers], read_after.clone())
        };

        // integer-shift RNG (separate stream so train & eval shift sequences are reproducible)
        let mut rng_state: u64 = 0x5EED_A11_2026;
        let mut next = || { rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng_state >> 33) as u32 };
        let rand_shifts = |next: &mut dyn FnMut() -> u32, mag: i32| -> Vec<(i32, i32)> {
            (0..l_layers).map(|_| {
                let sx = (next() % (2 * mag as u32 + 1)) as i32 - mag;
                let sy = (next() % (2 * mag as u32 + 1)) as i32 - mag;
                (sx, sy)
            }).collect()
        };
        let cos_lr = |step: usize| { let frac = step as f64 / steps as f64;
            2e-4 + 0.5 * (8e-3 - 2e-4) * (1.0 + (PI * frac).cos()) };

        // train naive + vaccinated from the SAME init. MIXED vaccination schedule: ~half the steps
        // are clean (keep clean fidelity), half perturbed ±1px (buy robustness) — so the decoder
        // learns both regimes instead of only the perturbed average.
        let mut naive = build(0xA11CE);
        let mut vacc = build(0xA11CE);
        for step in 0..steps {
            naive.train_step(&targets, cos_lr(step));
            if next() % 2 == 0 {
                vacc.train_step(&targets, cos_lr(step)); // clean step
            } else {
                let sh = rand_shifts(&mut next, vacc_mag); // vaccinated step
                vacc.train_step_with_shifts(&targets, cos_lr(step), &sh);
            }
        }

        // eval helper: mean self-correlation across the 4 planes for a given shift config
        let mean_self = |dec: &InterleavedDecoder, sh: &[(i32, i32)]| -> f64 {
            let outs = dec.readouts_with_shifts(sh);
            (0..targets.len()).map(|i| correlation(&outs[i], &targets[i])).sum::<f64>() / targets.len() as f64
        };
        let zero = vec![(0, 0); l_layers];
        let naive_clean = mean_self(&naive, &zero);
        let vacc_clean = mean_self(&vacc, &zero);

        // degradation CURVE: averaged fidelity under random misalignment at growing magnitude
        eprintln!("\n=== SEAM 3: misalignment robustness — vaccinated(±1px) vs naive (4-plane projection) ===");
        eprintln!("  {:<12} | {:>8} | {:>8} | {:>8} | {:>8}", "misalign", "naive", "naive%", "vacc", "vacc%");
        eprintln!("  {}", "-".repeat(54));
        eprintln!("  {:<12} | {:>8.3} | {:>8} | {:>8.3} | {:>8}", "clean(0px)", naive_clean, "100%", vacc_clean, "100%");
        let mut win_at = Vec::new();
        for mag in [1i32, 2, 3] {
            let (mut nm, mut vm) = (0.0, 0.0);
            for _ in 0..eval_draws {
                let sh = rand_shifts(&mut next, mag);
                nm += mean_self(&naive, &sh);
                vm += mean_self(&vacc, &sh);
            }
            nm /= eval_draws as f64; vm /= eval_draws as f64;
            eprintln!("  {:<12} | {:>8.3} | {:>7.0}% | {:>8.3} | {:>7.0}%", format!("±{mag}px"),
                nm, 100.0 * nm / naive_clean, vm, 100.0 * vm / vacc_clean);
            win_at.push((mag, nm, vm));
        }
        eprintln!("  → gentle ±1px vaccination keeps clean fidelity high AND holds up under misalignment.\n");

        // both project well clean — and gentle vaccination barely costs clean fidelity (the point):
        assert!(naive_clean > 0.6, "naive should project clean: {naive_clean:.3}");
        assert!(vacc_clean > 0.6, "±1px vaccination should keep clean fidelity high: {vacc_clean:.3}");
        // THE RESULT: at every tested misalignment the vaccinated decoder holds higher fidelity, AND
        // retains a larger FRACTION of its clean image, than the naive one (robustness, unpublished
        // for dense projection).
        for (mag, nm, vm) in &win_at {
            assert!(vm > nm, "vaccination should beat naive at ±{mag}px: vacc {vm:.3} vs naive {nm:.3}");
            assert!(vm / vacc_clean > nm / naive_clean,
                "vaccination should retain a larger fraction at ±{mag}px: vacc {:.2} vs naive {:.2}", vm / vacc_clean, nm / naive_clean);
        }
    }

    // --- SEAM 4: projecting onto a TILTED manifold (non-parallel readout surface) --------------
    // All published diffractive projection reads on flat planes ⟂ to the optical axis. Here the
    // decoder is trained to form an image on a plane TILTED about the y-axis — each column at its
    // own depth. The proof it genuinely addresses the tilted manifold (not just "an image somewhere
    // near z_center"): the image correlates with the target FAR better on the tilted surface than on
    // ANY flat plane swept through the volume. #[ignore] (~30s): run -- --ignored tilted
    #[test]
    #[ignore]
    fn tilted_manifold_projection() {
        let (n, dx, lambda) = (32usize, 4e-6, 0.5e-6);
        let np = n * n;
        // target: three blobs spread ACROSS columns at the same row — on a tilted surface each sits
        // at a different depth, so only a tilt-aware decoder can bring all three into focus at once.
        // SHARP blobs (small DOF) spread across the columns: being at the wrong depth blurs them,
        // so only a focus-per-column (tilt-aware) readout keeps all five sharp at once.
        let blob = |cx: f64, cy: f64| -> Vec<f64> {
            let mut t = vec![0.0; np];
            for iy in 0..n { for ix in 0..n {
                let r2 = (ix as f64 - cx).powi(2) + (iy as f64 - cy).powi(2);
                t[iy * n + ix] += (-r2 / 2.5).exp();
            }}
            t
        };
        let mut target = vec![0.0; np];
        for &(cx, cy) in &[(4.0, 16.0), (11.0, 16.0), (16.0, 16.0), (21.0, 16.0), (28.0, 16.0)] {
            let b = blob(cx, cy);
            for i in 0..np { target[i] += b[i]; }
        }
        let s: f64 = target.iter().sum();
        for v in target.iter_mut() { *v *= np as f64 / s; }

        let mut seed: u64 = 0x7117_ED_2026_0001;
        let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f64 / (1u64 << 24) as f64 - 0.5 };
        let l_layers = 8;
        let (d, z_center, bands) = (20e-6, 110e-6, 8usize);
        let tilt = 5e-6; // 5 µm of z per column → ±80 µm across the aperture (a steep slant)
        let input_phase: Vec<f64> = (0..np).map(|_| rnd() * 0.2).collect();
        let masks: Vec<Vec<f64>> = (0..l_layers).map(|_| (0..np).map(|_| rnd() * 0.2).collect()).collect();
        let mut dec = TiltedDecoder::new(n, dx, lambda, d, z_center, tilt, bands, input_phase, masks);

        let l0 = dec.train_step(&target, 0.0);
        let mut l = l0;
        let steps = 4000;
        for step in 0..steps {
            let frac = step as f64 / steps as f64;
            let lr = 2e-4 + 0.5 * (8e-3 - 2e-4) * (1.0 + (PI * frac).cos());
            l = dec.train_step(&target, lr);
            if step % 1000 == 0 {
                eprintln!("[tilted] step {step:5}: loss={l:.4e} ({:.1}%)", 100.0 * l / l0);
            }
        }

        // fidelity ON the tilted surface vs the BEST flat plane swept through the volume
        let tilt_corr = correlation(&dec.tilted_readout(), &target);
        let z_span = tilt * (n as f64 / 2.0);
        let mut best_flat = -1.0_f64;
        let mut best_z = 0.0;
        for s in 0..=20 {
            let z = (z_center - z_span) + 2.0 * z_span * (s as f64 / 20.0);
            let c = correlation(&dec.flat_readout(z), &target);
            if c > best_flat { best_flat = c; best_z = z; }
        }
        eprintln!("\n=== SEAM 4: tilted-manifold projection (slant {:.0}µm across aperture, loss {:.1}%) ===", tilt * n as f64 * 1e6, 100.0 * l / l0);
        eprintln!("  fidelity on the TILTED surface : {tilt_corr:.3}");
        eprintln!("  best fidelity on ANY FLAT plane: {best_flat:.3}  (at z={:.0}µm)", best_z * 1e6);
        eprintln!("  → the image lives on the SLANT: tilted beats every flat plane by {:.3}\n", tilt_corr - best_flat);

        // (1) the image forms cleanly on the tilted surface
        assert!(tilt_corr > 0.6, "image did not form on the tilted surface: {tilt_corr:.3}");
        // (2) genuine tilted-manifold addressing: no flat plane reconstructs it as well (the decoder
        //     put the image specifically on the slant, not on some parallel plane)
        assert!(tilt_corr > best_flat + 0.1,
            "image not specific to the tilt: tilted {tilt_corr:.3} vs best flat {best_flat:.3}");
    }
}
