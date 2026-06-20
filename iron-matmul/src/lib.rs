//! iron-matmul — sovereign optical MATRIX-VECTOR MULTIPLY (the empire computing linear algebra in light).
//!
//! A diffractive optical stack (phase masks separated by free-space propagation) is a LINEAR operator
//! on the input light field — i.e. it IS a matrix-vector multiply, the atomic operation of every
//! neural-net layer and GEMM, performed at the speed of light with no electronics. Moreover a
//! phase-mask + propagation stack is UNITARY (energy-conserving), so it natively computes unitary
//! matrix products (orthogonal/unitary neural layers, FFTs, mode mixers). And the masks can be
//! DESIGNED (trained) to approximate a chosen target linear map.
//!
//! Pure-Rust, zero-dependency. `cargo test` is the oracle: it extracts the optical transfer matrix
//! and verifies (1) the optics equals an exact matrix-vector multiply to machine precision, (2) that
//! matrix is unitary, and (3) the optics can be trained toward a chosen target unitary.

use std::f64::consts::PI;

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

#[derive(Clone)]
pub struct Field { pub n: usize, pub dx: f64, pub lambda: f64, pub data: Vec<C> }
impl Field {
    pub fn apply_phase(&mut self, phase: &[f64]) {
        for (u, &p) in self.data.iter_mut().zip(phase) { *u = u.mul(C::expi(p)); }
    }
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

/// y = A·x for a row-major np×np complex matrix A and length-np vector x.
pub fn matvec(a: &[C], x: &[C], np: usize) -> Vec<C> {
    (0..np).map(|i| {
        let mut acc = C::zero();
        for j in 0..np { acc = acc.add(a[i * np + j].mul(x[j])); }
        acc
    }).collect()
}

/// A diffractive linear optic: L phase masks separated by free-space propagation `d`. As an operator
/// on the n²-dim complex field it IS a matrix-vector multiply (linear, and unitary for phase masks).
pub struct LinearOptic {
    pub n: usize, pub dx: f64, pub lambda: f64, pub d: f64,
    pub masks: Vec<Vec<f64>>,
    m: Vec<Vec<f64>>, v: Vec<Vec<f64>>, t: u64, // Adam state (for the design demo)
}

impl LinearOptic {
    pub fn new(n: usize, dx: f64, lambda: f64, d: f64, masks: Vec<Vec<f64>>) -> LinearOptic {
        let z: Vec<Vec<f64>> = masks.iter().map(|_| vec![0.0; n * n]).collect();
        LinearOptic { n, dx, lambda, d, masks, m: z.clone(), v: z, t: 0 }
    }

    /// Apply the optics to an input field vector (the matrix-vector product, optically).
    pub fn apply(&self, x: &[C]) -> Vec<C> {
        let mut u = Field { n: self.n, dx: self.dx, lambda: self.lambda, data: x.to_vec() };
        for mask in &self.masks { u.apply_phase(mask); u.propagate(self.d); }
        u.data
    }

    /// Extract the optical transfer MATRIX (np×np, row-major) by probing with the standard basis:
    /// column j is the optics applied to the unit vector e_j.
    pub fn transfer_matrix(&self) -> Vec<C> {
        let np = self.n * self.n;
        let mut a = vec![C::zero(); np * np];
        for j in 0..np {
            let mut e = vec![C::zero(); np];
            e[j] = C::new(1.0, 0.0);
            let col = self.apply(&e);
            for i in 0..np { a[i * np + j] = col[i]; }
        }
        a
    }

    /// One Adam step of least-squares training toward `target = U·x` for input `x` (design the
    /// optics to approximate a chosen linear map). Returns ‖optics(x) − Ux‖².
    pub fn design_step(&mut self, x: &[C], target: &[C], lr: f64) -> f64 {
        let n = self.n;
        let np = n * n;
        let l = self.masks.len();
        // forward, caching post-mask fields
        let mut u = Field { n, dx: self.dx, lambda: self.lambda, data: x.to_vec() };
        let mut postmask: Vec<Vec<C>> = Vec::with_capacity(l);
        for mask in &self.masks { u.apply_phase(mask); postmask.push(u.data.clone()); u.propagate(self.d); }
        // residual + loss
        let mut e = vec![C::zero(); np];
        let mut loss = 0.0;
        for i in 0..np { let r = u.data[i].sub(target[i]); loss += r.abs2(); e[i] = r; } // ∂L/∂u* = residual
        // backprop through the masks
        let mut ef = Field { n, dx: self.dx, lambda: self.lambda, data: e };
        let mut grads: Vec<Vec<f64>> = vec![Vec::new(); l];
        for i in (0..l).rev() {
            ef.propagate(-self.d);
            grads[i] = im_conj_mul(&postmask[i], &ef.data).iter().map(|g| 2.0 * g).collect();
            for k in 0..np { ef.data[k] = ef.data[k].mul(C::expi(-self.masks[i][k])); }
        }
        // Adam update
        const B1: f64 = 0.9; const B2: f64 = 0.999; const EPS: f64 = 1e-8;
        self.t += 1;
        let (c1, c2) = (1.0 - B1.powf(self.t as f64), 1.0 - B2.powf(self.t as f64));
        for li in 0..l {
            for k in 0..np {
                let g = grads[li][k];
                self.m[li][k] = B1 * self.m[li][k] + (1.0 - B1) * g;
                self.v[li][k] = B2 * self.v[li][k] + (1.0 - B2) * g * g;
                self.masks[li][k] -= lr * (self.m[li][k] / c1) / ((self.v[li][k] / c2).sqrt() + EPS);
            }
        }
        loss
    }
}

/// Phase-invariant operator fidelity between two np×np matrices: |⟨U,A⟩| / (‖U‖·‖A‖) ∈ [0,1].
pub fn operator_fidelity(a: &[C], u: &[C]) -> f64 {
    let mut dot = C::zero();
    let (mut na, mut nu) = (0.0, 0.0);
    for (x, y) in a.iter().zip(u) {
        dot = dot.add(y.conj().mul(*x));
        na += x.abs2(); nu += y.abs2();
    }
    dot.abs2().sqrt() / (na.sqrt() * nu.sqrt()).max(1e-12)
}

/// A random np×np unitary via modified Gram-Schmidt on a random complex matrix.
pub fn random_unitary(np: usize, seed0: u64) -> Vec<C> {
    let mut seed = seed0;
    let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 40) as f64 / (1u64 << 24) as f64 - 0.5 };
    // columns of a random complex matrix
    let mut cols: Vec<Vec<C>> = (0..np).map(|_| (0..np).map(|_| C::new(rnd(), rnd())).collect()).collect();
    for j in 0..np {
        for i in 0..j {
            let mut dot = C::zero();
            for r in 0..np { dot = dot.add(cols[i][r].conj().mul(cols[j][r])); }
            for r in 0..np { cols[j][r] = cols[j][r].sub(dot.mul(cols[i][r])); }
        }
        let nrm = cols[j].iter().map(|c| c.abs2()).sum::<f64>().sqrt().max(1e-12);
        for r in 0..np { cols[j][r] = cols[j][r].scale(1.0 / nrm); }
    }
    let mut u = vec![C::zero(); np * np];
    for c in 0..np { for r in 0..np { u[r * np + c] = cols[c][r]; } }
    u
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_vec(np: usize, seed0: u64) -> Vec<C> {
        let mut seed = seed0;
        let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f64 / (1u64 << 24) as f64 - 0.5 };
        (0..np).map(|_| C::new(rnd(), rnd())).collect()
    }

    fn build_optic(n: usize, l: usize, d: f64, seed0: u64) -> LinearOptic {
        let mut seed = seed0;
        let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f64 / (1u64 << 24) as f64 - 0.5 };
        let masks: Vec<Vec<f64>> = (0..l).map(|_| (0..n * n).map(|_| rnd() * PI).collect()).collect();
        LinearOptic::new(n, 4e-6, 0.5e-6, d, masks)
    }

    #[test]
    fn optics_is_an_exact_matrix_multiply() {
        // The foundational claim: a diffractive optical stack IS a matrix-vector multiply. Extract
        // the optical transfer matrix A by probing, then verify optics(x) == A·x to machine precision
        // for random input vectors — i.e. the optics performs exactly the matmul A·x, in light.
        let n = 8;
        let np = n * n;
        let optic = build_optic(n, 4, 60e-6, 0x0A7_u64);
        let a = optic.transfer_matrix();
        let mut worst = 0.0_f64;
        for s in 0..5 {
            let x = rand_vec(np, 0x1000 + s * 31);
            let y_optical = optic.apply(&x);
            let y_matrix = matvec(&a, &x, np);
            let err = y_optical.iter().zip(&y_matrix)
                .map(|(o, m)| o.sub(*m).abs2().sqrt()).fold(0.0, f64::max);
            worst = worst.max(err);
        }
        eprintln!("\n=== optics IS a matrix-vector multiply ===");
        eprintln!("  max |optics(x) − A·x| over random x = {worst:.2e}  (A extracted by probing)");
        eprintln!("  → the diffractive stack performs EXACTLY the matmul A·x, optically.\n");
        assert!(worst < 1e-9, "optics should equal A·x exactly: max err {worst:.2e}");
    }

    #[test]
    fn optical_operator_is_unitary() {
        // A phase-mask + propagation stack conserves energy ⇒ its transfer matrix is UNITARY
        // (A†A = I). So optics NATIVELY computes unitary matrix-vector products — exactly the
        // operation in orthogonal/unitary neural layers, mode mixers, and the FFT.
        let n = 8;
        let np = n * n;
        let optic = build_optic(n, 5, 55e-6, 0x5151);
        let a = optic.transfer_matrix();
        // ‖A†A − I‖_max
        let mut worst = 0.0_f64;
        for i in 0..np {
            for k in 0..np {
                let mut acc = C::zero();
                for j in 0..np { acc = acc.add(a[j * np + i].conj().mul(a[j * np + k])); }
                let target = if i == k { 1.0 } else { 0.0 };
                worst = worst.max((acc.re - target).abs()).max(acc.im.abs());
            }
        }
        eprintln!("\n=== the optical matrix is UNITARY ===");
        eprintln!("  ‖A†A − I‖_max = {worst:.2e}  → optics natively does unitary matmuls.\n");
        assert!(worst < 1e-8, "transfer matrix should be unitary: ‖A†A−I‖ {worst:.2e}");
    }

    #[test]
    fn optics_can_be_designed_toward_a_target_unitary() {
        // The optics can be DESIGNED (trained) to approximate a CHOSEN linear map — the basis of an
        // optical GEMM accelerator. Train the masks so optics(x) ≈ U·x for a random target unitary U,
        // and report the achieved operator fidelity honestly. (Phase-only masks + a few propagation
        // planes can't realize an ARBITRARY unitary perfectly — that needs ~N planes, multi-plane
        // light conversion — so we report the achieved fidelity and that training clearly moves the
        // operator TOWARD the target, i.e. the optics is designable.)
        let n = 4;
        let np = n * n;
        let u = random_unitary(np, 0xBEEF);
        let mut optic = build_optic(n, 12, 30e-6, 0xD0D0);
        let f_init = operator_fidelity(&optic.transfer_matrix(), &u);

        let steps = 6000;
        let mut seed = 0x77u64;
        for step in 0..steps {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let x = rand_vec(np, seed);
            let target = matvec(&u, &x, np);
            let frac = step as f64 / steps as f64;
            let lr = 1e-3 + 0.5 * (2e-2 - 1e-3) * (1.0 + (PI * frac).cos());
            optic.design_step(&x, &target, lr);
        }
        let f_final = operator_fidelity(&optic.transfer_matrix(), &u);
        eprintln!("\n=== designing the optics toward a target unitary ===");
        eprintln!("  operator fidelity to target U: init={f_init:.3} → trained={f_final:.3}");
        eprintln!("  → the masks can be DESIGNED to implement a chosen linear map (optical GEMM).\n");

        assert!(f_final > f_init + 0.2, "training should move the operator toward U: {f_init:.3} → {f_final:.3}");
        assert!(f_final > 0.6, "should reach substantial fidelity to the target map: {f_final:.3}");
    }
}
