//! iron-seal — sovereign optical SECURITY SEAL ("Verified by Iron", physically).
//!
//! A passive diffractive phase plate (the "seal") trained so that a hidden authentication code
//! appears in the readout ONLY under the correct key — the right wavelength AND the right viewing
//! depth. Under any wrong wavelength or wrong depth the readout is featureless noise. A
//! counterfeiter photographing the seal under ordinary light sees nothing (it is phase, not
//! amplitude), cannot extract the mask, and cannot reproduce the reveal without the trained plate.
//!
//! The product hook: "Verified by Iron" — read the seal with the secret (λ, z) key, the Iron code
//! appears; the measured correlation is the authentic/counterfeit decision score.
//!
//! Pure-Rust, zero-dependency. `cargo test` is the oracle: the wave-optics sim verifies that the
//! seal (1) reveals at the key, (2) is wavelength-secure, (3) is depth-secure, with a quantified
//! contrast margin — and that the security GENERALIZES to keys never seen in training.

use std::f64::consts::PI;

// ---------------------------------------------------------------------------------------------
// Minimal wave-optics core (self-contained so this crate never touches iron-optics).
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct C { pub re: f64, pub im: f64 }
impl C {
    pub fn new(re: f64, im: f64) -> C { C { re, im } }
    pub fn zero() -> C { C { re: 0.0, im: 0.0 } }
    pub fn add(self, o: C) -> C { C { re: self.re + o.re, im: self.im + o.im } }
    pub fn mul(self, o: C) -> C { C { re: self.re * o.re - self.im * o.im, im: self.re * o.im + self.im * o.re } }
    pub fn conj(self) -> C { C { re: self.re, im: -self.im } }
    pub fn scale(self, s: f64) -> C { C { re: self.re * s, im: self.im * s } }
    pub fn abs2(self) -> f64 { self.re * self.re + self.im * self.im }
    pub fn expi(t: f64) -> C { C { re: t.cos(), im: t.sin() } }
}

/// In-place radix-2 Cooley-Tukey FFT; `inv` selects inverse (÷len).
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
                a[i + k + len / 2] = u.add(v.scale(-1.0));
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
fn freq(i: usize, n: usize, dx: f64) -> f64 {
    let fi = if i < n / 2 { i as f64 } else { i as f64 - n as f64 };
    fi / (n as f64 * dx)
}

/// A monochromatic complex field on an n×n grid.
#[derive(Clone)]
pub struct Field { pub n: usize, pub dx: f64, pub lambda: f64, pub data: Vec<C> }
impl Field {
    pub fn intensity(&self) -> Vec<f64> { self.data.iter().map(|c| c.abs2()).collect() }
    pub fn apply_phase(&mut self, phase: &[f64]) {
        for (u, &p) in self.data.iter_mut().zip(phase) { *u = u.mul(C::expi(p)); }
    }
    /// Angular-spectrum free-space propagation by `z`.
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

fn im_conj_mul(a: &[C], b: &[C]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x.conj().mul(*y).im).collect()
}

/// Normalized zero-mean cross-correlation in [-1, 1]. 1.0 = readout matches the code exactly.
pub fn correlation(out: &[f64], target: &[f64]) -> f64 {
    let n = out.len() as f64;
    let mo = out.iter().sum::<f64>() / n;
    let mt = target.iter().sum::<f64>() / n;
    let (mut num, mut do2, mut dt2) = (0.0, 0.0, 0.0);
    for (&o, &t) in out.iter().zip(target) {
        let (a, b) = (o - mo, t - mt);
        num += a * b; do2 += a * a; dt2 += b * b;
    }
    let den = (do2 * dt2).sqrt();
    if den > 0.0 { num / den } else { 0.0 }
}

// ---------------------------------------------------------------------------------------------
// The seal.
// ---------------------------------------------------------------------------------------------

/// A diffractive security seal: a stack of L passive phase masks (height profiles, defined at the
/// reference wavelength λ0). Reading at wavelength λ scales each mask phase by λ0/λ (material
/// dispersion in the thin-element approximation) and propagates with λ's own transfer function, so
/// BOTH the wavelength and the readout depth act as keys. Trained by the adjoint method with a
/// contrastive objective: form the code at the correct key, and drive every wrong-key readout
/// orthogonal to the code (no reveal).
pub struct Seal {
    pub n: usize,
    pub dx: f64,
    pub lambda0: f64,        // reference wavelength (height→phase calibration)
    pub d: f64,              // inter-mask propagation distance
    pub masks: Vec<Vec<f64>>,
    pub vel: Vec<Vec<f64>>,  // momentum
}

impl Seal {
    pub fn new(n: usize, dx: f64, lambda0: f64, d: f64, masks: Vec<Vec<f64>>) -> Seal {
        let vel = masks.iter().map(|_| vec![0.0; n * n]).collect();
        Seal { n, dx, lambda0, d, masks, vel }
    }

    /// Read the seal under key (wavelength `lambda`, readout depth `z`): a unit plane wave passes
    /// through the mask stack (each mask phase scaled by λ0/λ, inter-mask gap `d`), then propagates
    /// `z` to the readout plane. Returns the readout INTENSITY (what a camera at (λ, z) sees).
    pub fn read(&self, lambda: f64, z: f64) -> Vec<f64> {
        let g = self.lambda0 / lambda;
        let mut u = Field { n: self.n, dx: self.dx, lambda, data: vec![C::new(1.0, 0.0); self.n * self.n] };
        let l = self.masks.len();
        for (i, m) in self.masks.iter().enumerate() {
            let eff: Vec<f64> = m.iter().map(|&p| p * g).collect();
            u.apply_phase(&eff);
            u.propagate(if i + 1 < l { self.d } else { z });
        }
        u.intensity()
    }

    // forward for one key, returning (u_read field, per-mask scaled phases, post-mask fields)
    fn forward(&self, lambda: f64, z: f64) -> (Field, Vec<Vec<f64>>, Vec<Vec<C>>) {
        let g = self.lambda0 / lambda;
        let l = self.masks.len();
        let mut u = Field { n: self.n, dx: self.dx, lambda, data: vec![C::new(1.0, 0.0); self.n * self.n] };
        let mut eff_all = Vec::with_capacity(l);
        let mut v_post = Vec::with_capacity(l);
        for (i, m) in self.masks.iter().enumerate() {
            let eff: Vec<f64> = m.iter().map(|&p| p * g).collect();
            u.apply_phase(&eff);
            v_post.push(u.data.clone());
            eff_all.push(eff);
            u.propagate(if i + 1 < l { self.d } else { z });
        }
        (u, eff_all, v_post)
    }

    // accumulate mask gradients given a readout-plane adjoint `e_read` for key (lambda,z)
    fn backprop(&self, lambda: f64, z: f64, e_read: Vec<C>, eff_all: &[Vec<f64>],
                v_post: &[Vec<C>], grad: &mut [Vec<f64>]) {
        let g = self.lambda0 / lambda;
        let l = self.masks.len();
        let mut e = Field { n: self.n, dx: self.dx, lambda, data: e_read };
        for i in (0..l).rev() {
            e.propagate(-(if i + 1 < l { self.d } else { z })); // adjoint at v_post[i]
            let gphase = im_conj_mul(&v_post[i], &e.data);
            for k in 0..self.n * self.n { grad[i][k] += g * gphase[k]; } // chain ∂(p·g)/∂p = g
            for k in 0..self.n * self.n { e.data[k] = e.data[k].mul(C::expi(-eff_all[i][k])); }
        }
    }

    /// One contrastive adjoint step. `key=(λ,z)` reveals `code`; each `wrong` key is driven
    /// orthogonal to the code (weight `beta`). Returns the positive (reveal) squared-error loss.
    pub fn train_step(&mut self, code: &[f64], key: (f64, f64), wrongs: &[(f64, f64)],
                      beta: f64, lr: f64) -> f64 {
        let np = self.n * self.n;
        let mut grad: Vec<Vec<f64>> = self.masks.iter().map(|_| vec![0.0; np]).collect();

        // zero-mean code (the pattern the wrong keys must avoid)
        let mt = code.iter().sum::<f64>() / np as f64;
        let cd: Vec<f64> = code.iter().map(|&t| t - mt).collect();

        // --- positive: form the code at the correct key ---
        let (u, eff_all, v_post) = self.forward(key.0, key.1);
        let mut e_read = vec![C::zero(); np];
        let mut loss = 0.0;
        for i in 0..np {
            let diff = u.data[i].abs2() - code[i];
            loss += diff * diff;
            e_read[i] = u.data[i].scale(2.0 * diff); // dL/du* for |u|² loss
        }
        self.backprop(key.0, key.1, e_read, &eff_all, &v_post, &mut grad);

        // --- negative: each wrong key's readout orthogonal to the code ---
        // penalty = beta * S²,  S = Σ_i I_wrong[i]·cd[i]  → minimizing drives I_wrong ⟂ code.
        for &(lw, zw) in wrongs {
            let (uw, eff_w, v_w) = self.forward(lw, zw);
            let inten: Vec<f64> = uw.data.iter().map(|c| c.abs2()).collect();
            let s: f64 = inten.iter().zip(&cd).map(|(&i, &c)| i * c).sum();
            // dPenalty/dI[i] = 2·beta·S·cd[i] ; dI/du* = u
            let mut e_w = vec![C::zero(); np];
            for i in 0..np { e_w[i] = uw.data[i].scale(2.0 * beta * s * cd[i]); }
            self.backprop(lw, zw, e_w, &eff_w, &v_w, &mut grad);
        }

        // --- momentum SGD ---
        const MOM: f64 = 0.9;
        for l in 0..self.masks.len() {
            for i in 0..np {
                self.vel[l][i] = MOM * self.vel[l][i] + grad[l][i];
                self.masks[l][i] -= lr * self.vel[l][i];
            }
        }
        loss
    }
}

/// Build a deterministic binary block "fingerprint" code (the authentication pattern) — an
/// `cells`×`cells` grid of on/off blocks, normalized so its total intensity matches the unit
/// plane wave's conserved energy (Σ = n²). This stands in for an Iron serial code / logo.
pub fn fingerprint(n: usize, cells: usize, seed: u64) -> Vec<f64> {
    let mut t = vec![0.0; n * n];
    let bs = n / cells;
    let mut s = seed | 1;
    let mut bit = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s >> 33) & 1 == 1 };
    for cy in 0..cells {
        for cx in 0..cells {
            if bit() {
                for dy in 0..bs { for dx in 0..bs {
                    let (ix, iy) = (cx * bs + dx, cy * bs + dy);
                    t[iy * n + ix] = 1.0;
                }}
            }
        }
    }
    let sum: f64 = t.iter().sum();
    if sum > 0.0 { for v in t.iter_mut() { *v *= (n * n) as f64 / sum; } }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    // train a seal to reveal `code` at key (λk, zk), suppressing the given wrong keys
    fn train_seal(n: usize, dx: f64, lambda0: f64, d: f64, l_masks: usize,
                  code: &[f64], key: (f64, f64), wrongs: &[(f64, f64)],
                  beta: f64, steps: usize, seed: u64) -> Seal {
        let mut s = seed;
        let mut rnd = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 40) as f64 / (1u64 << 24) as f64 - 0.5 };
        let masks: Vec<Vec<f64>> = (0..l_masks).map(|_| (0..n * n).map(|_| rnd() * 0.3).collect()).collect();
        let mut seal = Seal::new(n, dx, lambda0, d, masks);
        let l0 = seal.train_step(code, key, &[], 0.0, 0.0);
        for step in 0..steps {
            let frac = step as f64 / steps as f64;
            let lr = 2e-4 + 0.5 * (6e-3 - 2e-4) * (1.0 + (PI * frac).cos());
            // CURRICULUM: first 35% of steps form the code (β=0); then ramp in suppression. Forming
            // a strong reveal first, then hiding it from wrong keys, beats fighting both at once.
            let beta_eff = beta * ((frac - 0.35).max(0.0) / 0.65);
            let l = seal.train_step(code, key, wrongs, beta_eff, lr);
            if step % 1000 == 0 { eprintln!("[seal] step {step:5}: reveal-loss={l:.3e} ({:.1}%)  β={beta_eff:.3}", 100.0 * l / l0); }
        }
        seal
    }

    #[test]
    fn fft_roundtrips() {
        // physics sanity: the borrowed core must round-trip (a wrong FFT = a meaningless seal).
        let n = 16;
        let mut a: Vec<C> = (0..n).map(|i| C::new((i as f64 * 0.3).sin(), (i as f64 * 0.1).cos())).collect();
        let orig = a.clone();
        fft1(&mut a, false); fft1(&mut a, true);
        let err = a.iter().zip(&orig).map(|(x, y)| (x.re - y.re).abs().max((x.im - y.im).abs())).fold(0.0, f64::max);
        assert!(err < 1e-10, "FFT round-trip failed: {err}");
    }

    #[test]
    fn seal_reveals_only_under_the_correct_key() {
        // The headline product test: ONE diffractive seal reveals the Iron code at the secret
        // (wavelength, depth) key, and stays dark under wrong wavelength OR wrong depth — including
        // keys it was NEVER trained against (security that generalizes, not memorizes).
        let (n, dx, lambda0, d) = (32usize, 4e-6, 0.532e-6, 40e-6);
        let code = fingerprint(n, 6, 0xACE5_EA1); // 6×6 block fingerprint (Iron serial code)
        let key = (0.532e-6, 120e-6);             // secret: green @ 120 µm
        // wrong keys used during TRAINING — a tight RING around the key, so the seal learns to be
        // SHARPLY selective (a counterfeiter even moderately off the key sees nothing).
        let train_wrongs = [
            (0.497e-6, 120e-6), (0.567e-6, 120e-6), // ∓35nm colour
            (0.482e-6, 120e-6), (0.582e-6, 120e-6), // ∓50nm colour
            (0.532e-6, 92e-6),  (0.532e-6, 148e-6), // ∓28µm depth
            (0.532e-6, 78e-6),  (0.532e-6, 162e-6), // ∓42µm depth
        ];
        let seal = train_seal(n, dx, lambda0, d, 4, &code, key, &train_wrongs, 0.12, 6000, 0xB0A7);

        let reveal = correlation(&seal.read(key.0, key.1), &code);

        // Selectivity sweeps: how the reveal falls off as the reader's key drifts (the "key
        // bandwidth" — a real, characterizable security property of the seal).
        eprintln!("\n=== Verified by Iron — optical seal ===");
        eprintln!("  reveal @ correct key (λ=532nm, z=120µm): corr = {reveal:.3}\n");
        eprintln!("  wavelength selectivity (z=120µm fixed):");
        for dl in [-72i32, -48, -24, -12, 0, 12, 24, 48, 72] {
            let lam = key.0 + dl as f64 * 1e-9;
            eprintln!("    λ={:>3}nm (Δ{:+3}nm): corr={:+.3}", (lam * 1e9) as i32, dl, correlation(&seal.read(lam, key.1), &code));
        }
        eprintln!("  depth selectivity (λ=532nm fixed):");
        for dz in [-40i32, -28, -16, -8, 0, 8, 16, 28, 40] {
            let z = key.1 + dz as f64 * 1e-6;
            eprintln!("    z={:>3}µm (Δ{:+3}µm): corr={:+.3}", (z * 1e6) as i32, dz, correlation(&seal.read(key.0, z), &code));
        }

        // HELD-OUT counterfeiter keys: a reader that does NOT know the key, off by a meaningful
        // amount (≥40nm in colour or ≥35µm in depth) — none was used in training.
        let held_out = [
            (0.455e-6, 120e-6), (0.610e-6, 120e-6), // far wrong colour
            (0.532e-6, 55e-6),  (0.532e-6, 185e-6), // far wrong depth
            (0.465e-6, 80e-6),  (0.600e-6, 170e-6), // wrong on BOTH axes
        ];
        let mut worst_holdout = -1.0_f64;
        eprintln!("  counterfeiter views (held out, off-key):");
        for &(lw, zw) in &held_out {
            let c = correlation(&seal.read(lw, zw), &code);
            worst_holdout = worst_holdout.max(c);
            eprintln!("    λ={:.0}nm z={:.0}µm: corr={c:+.3}", lw * 1e9, zw * 1e6);
        }
        eprintln!("  → authentic score {reveal:.3} vs worst counterfeit-view {worst_holdout:.3}  (margin {:.3})\n", reveal - worst_holdout);

        // (1) the seal reveals the code crisply at the key
        assert!(reveal > 0.7, "seal did not reveal the code at its key: {reveal:.3}");
        // (2) security GENERALIZES to off-key readers never seen in training, by a clear margin
        //     (this margin is the authentic/counterfeit decision threshold).
        assert!(reveal > worst_holdout + 0.3,
            "insufficient security margin: reveal {reveal:.3} vs worst held-out {worst_holdout:.3}");
        // (3) every off-key view is genuinely uninformative
        assert!(worst_holdout < 0.4, "an off-key reader leaked the code: {worst_holdout:.3}");
    }
}
