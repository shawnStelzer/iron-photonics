//! iron-halo — sovereign multi-focal diffractive AR combiner for the Halo glasses.
//!
//! The hardest unsolved problem in AR displays is the **vergence-accommodation conflict (VAC)**:
//! conventional combiners put ALL virtual content on a single focal plane, so when your eyes verge
//! on a near object the eye still has to focus at the panel's fixed distance — the mismatch causes
//! fatigue, nausea, and breaks depth realism. A trained multi-layer diffractive element fixes this:
//! ONE passive combiner places different content at different REAL focal depths, so the eye
//! accommodates (focuses) naturally — a near UI label is genuinely near, a far AI-person's face is
//! genuinely far. This is exactly the empire's multi-plane diffractive decoder, applied to the eye.
//!
//! Pure-Rust, zero-dependency. `cargo test` is the oracle: the wave sim verifies that each content
//! layer is sharp ONLY at its own focal depth (accommodation selectivity), and that NO single focal
//! plane can show both sharp at once — which is precisely why a conventional single-plane AR display
//! produces VAC and this one does not.

use std::f64::consts::PI;

// ---------------------------------------------------------------------------------------------
// Minimal wave-optics core (self-contained; never touches iron-optics).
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
    pub fn intensity(&self) -> Vec<f64> { self.data.iter().map(|c| c.abs2()).collect() }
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
// The multi-focal AR combiner.
// ---------------------------------------------------------------------------------------------

/// A diffractive AR combiner: an encoder phase (what the microdisplay/SLM shows) + a stack of
/// passive diffractive layers (the waveguide combiner optics). Trained so that each content layer
/// forms a sharp image at its OWN focal depth — placing virtual content at real, eye-accommodatable
/// distances. The adjoint method, summed over the focal planes.
pub struct Combiner {
    pub n: usize,
    pub dx: f64,
    pub lambda: f64,
    pub d: f64,                // inter-layer distance
    pub input_phase: Vec<f64>, // encoder (microdisplay)
    pub masks: Vec<Vec<f64>>,  // diffractive combiner layers
    pub vel_in: Vec<f64>,
    pub vel_m: Vec<Vec<f64>>,
}

impl Combiner {
    pub fn new(n: usize, dx: f64, lambda: f64, d: f64, input_phase: Vec<f64>, masks: Vec<Vec<f64>>) -> Combiner {
        let np = n * n;
        let vel_m = masks.iter().map(|_| vec![0.0; np]).collect();
        Combiner { n, dx, lambda, d, input_phase, masks, vel_in: vec![0.0; np], vel_m }
    }

    fn output_field(&self) -> Field {
        let mut u = Field { n: self.n, dx: self.dx, lambda: self.lambda,
            data: self.input_phase.iter().map(|&p| C::expi(p)).collect() };
        for m in &self.masks { u.apply_phase(m); u.propagate(self.d); }
        u
    }

    /// Intensity the eye sees when ACCOMMODATED (focused) at focal offset `z` — i.e. the retinal
    /// image when the eye's focus is set to read the plane `z` beyond the combiner output.
    pub fn view_focused_at(&self, z: f64) -> Vec<f64> {
        let mut f = self.output_field();
        f.propagate(z);
        f.intensity()
    }

    /// One adjoint step. `planes` = list of (focal depth z, content image) to place at that depth.
    pub fn train_step(&mut self, planes: &[(f64, Vec<f64>)], lr: f64) -> f64 {
        let n = self.n;
        let np = n * n;
        // forward through the combiner, storing post-mask fields for backprop
        let u0: Vec<C> = self.input_phase.iter().map(|&p| C::expi(p)).collect();
        let mut u = Field { n, dx: self.dx, lambda: self.lambda, data: u0.clone() };
        let mut postmask: Vec<Vec<C>> = Vec::with_capacity(self.masks.len());
        for m in &self.masks { u.apply_phase(m); postmask.push(u.data.clone()); u.propagate(self.d); }
        let u_out = u;

        // per focal plane: form content, accumulate adjoint at the combiner output
        let mut e_out = vec![C::zero(); np];
        let mut loss = 0.0;
        for (z, content) in planes {
            let mut uz = u_out.clone();
            uz.propagate(*z);
            let mut ez = vec![C::zero(); np];
            for i in 0..np {
                let diff = uz.data[i].abs2() - content[i];
                loss += diff * diff;
                ez[i] = uz.data[i].scale(2.0 * diff);
            }
            let mut ezf = Field { n, dx: self.dx, lambda: self.lambda, data: ez };
            ezf.propagate(-z);
            for i in 0..np { e_out[i] = e_out[i].add(ezf.data[i]); }
        }

        // backprop through the diffractive layers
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
            self.vel_in[i] = MOM * self.vel_in[i] + grad_in[i];
            self.input_phase[i] -= lr * self.vel_in[i];
        }
        for l in 0..l_n {
            for i in 0..np {
                self.vel_m[l][i] = MOM * self.vel_m[l][i] + grads[l][i];
                self.masks[l][i] -= lr * self.vel_m[l][i];
            }
        }
        loss
    }
}

/// Normalize an image to the conserved per-plane energy (Σ = n²).
fn norm(mut t: Vec<f64>, n: usize) -> Vec<f64> {
    let s: f64 = t.iter().sum();
    if s > 0.0 { for v in t.iter_mut() { *v *= (n * n) as f64 / s; } }
    t
}

/// A "UI label" content: three horizontal text-like bars (a near caption / HUD element).
pub fn label(n: usize) -> Vec<f64> {
    let mut t = vec![0.0; n * n];
    for &row in &[10usize, 16, 22] {
        for r in row..row + 2 { for c in 6..n - 6 { t[r * n + c] = 1.0; } }
    }
    norm(t, n)
}

/// A "face" content: two eyes + a smile arc (a far AI-person's head).
pub fn face(n: usize) -> Vec<f64> {
    let mut t = vec![0.0; n * n];
    let blob = |t: &mut [f64], cx: f64, cy: f64, r: f64| {
        for iy in 0..n { for ix in 0..n {
            let d2 = (ix as f64 - cx).powi(2) + (iy as f64 - cy).powi(2);
            if d2 < r * r { t[iy * n + ix] += 1.0; }
        }}
    };
    blob(&mut t, 12.0, 12.0, 2.2); // left eye
    blob(&mut t, 20.0, 12.0, 2.2); // right eye
    for ix in 9..24 {              // smile arc
        let iy = (20.0 + 3.0 * (((ix as f64 - 16.0) / 7.0).powi(2) - 1.0).abs()) as usize;
        for yy in iy..iy + 2 { if yy < n { t[yy * n + ix] += 1.0; } }
    }
    norm(t, n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combiner_places_content_at_two_real_focal_depths() {
        // THE Halo demonstration: ONE passive diffractive combiner puts a UI LABEL at a NEAR focal
        // depth and an AI-person's FACE at a FAR focal depth. The eye focusing near sees the label
        // sharp and the face naturally defocused; focusing far, vice-versa — real accommodation,
        // which a single-focal-plane AR display physically cannot provide (that mismatch IS VAC).
        let (n, dx, lambda) = (32usize, 4e-6, 0.53e-6);
        let z_near = 60e-6;   // near focal plane  (UI caption distance)
        let z_far = 180e-6;   // far focal plane   (the AI-person, "across the room")
        let label_img = label(n);
        let face_img = face(n);
        let planes = vec![(z_near, label_img.clone()), (z_far, face_img.clone())];

        let mut seed: u64 = 0x4A10_0DE_F00D;
        let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f64 / (1u64 << 24) as f64 - 0.5 };
        let l_masks = 5;
        let input_phase: Vec<f64> = (0..n * n).map(|_| rnd() * 0.2).collect();
        let masks: Vec<Vec<f64>> = (0..l_masks).map(|_| (0..n * n).map(|_| rnd() * 0.2).collect()).collect();
        let mut comb = Combiner::new(n, dx, lambda, 70e-6, input_phase, masks);

        let l0 = comb.train_step(&planes, 0.0);
        let steps = 3500;
        for step in 0..steps {
            let frac = step as f64 / steps as f64;
            let lr = 2e-4 + 0.5 * (8e-3 - 2e-4) * (1.0 + (PI * frac).cos());
            let l = comb.train_step(&planes, lr);
            if step % 700 == 0 { eprintln!("[halo] step {step:4}: loss={l:.3e} ({:.1}%)", 100.0 * l / l0); }
        }

        // what the eye sees when accommodated to each depth
        let near_view = comb.view_focused_at(z_near);
        let far_view = comb.view_focused_at(z_far);
        let label_at_near = correlation(&near_view, &label_img);
        let face_at_near = correlation(&near_view, &face_img);
        let label_at_far = correlation(&far_view, &label_img);
        let face_at_far = correlation(&far_view, &face_img);

        // VAC baseline: sweep the eye's focus through the whole volume — is there ANY single focal
        // depth where BOTH the label and the face are simultaneously sharp? (A conventional
        // single-plane display only has one focal depth, so if no plane shows both, that display
        // cannot present this scene without vergence-accommodation conflict.)
        let mut best_single_plane = -1.0_f64;
        for s in 0..=40 {
            let z = 20e-6 + (220e-6 - 20e-6) * (s as f64 / 40.0);
            let v = comb.view_focused_at(z);
            let both = correlation(&v, &label_img).min(correlation(&v, &face_img));
            best_single_plane = best_single_plane.max(both);
        }

        eprintln!("\n=== Halo AR — multi-focal diffractive combiner ===");
        eprintln!("  eye focused NEAR ({:.0}µm): label={label_at_near:.3}  face={face_at_near:.3}", z_near * 1e6);
        eprintln!("  eye focused FAR  ({:.0}µm): label={label_at_far:.3}  face={face_at_far:.3}", z_far * 1e6);
        eprintln!("  accommodation selectivity: label sharpens {:.0}% near→far, face sharpens {:.0}% far→near",
            100.0 * (label_at_near - label_at_far) / label_at_near.max(1e-6),
            100.0 * (face_at_far - face_at_near) / face_at_far.max(1e-6));
        eprintln!("  VAC baseline — best single focal plane showing BOTH sharp: {best_single_plane:.3}");
        eprintln!("  → content lives at TWO real focal depths; no single plane fuses both ⇒ multi-focal beats a flat display.\n");

        // (1) each content forms sharply at its OWN focal depth
        assert!(label_at_near > 0.7, "label not sharp at the near focal depth: {label_at_near:.3}");
        assert!(face_at_far > 0.7, "face not sharp at the far focal depth: {face_at_far:.3}");
        // (2) accommodation selectivity: each content is sharper at its own depth than at the other
        //     (the eye must REFOCUS to move between them — genuine depth, the VAC fix)
        assert!(label_at_near > label_at_far + 0.2, "label not depth-selective: near {label_at_near:.3} vs far {label_at_far:.3}");
        assert!(face_at_far > face_at_near + 0.2, "face not depth-selective: far {face_at_far:.3} vs near {face_at_near:.3}");
        // (3) VAC proof: no single focal plane shows both sharp (a flat display can't render this scene)
        assert!(best_single_plane < label_at_near.min(face_at_far) - 0.2,
            "a single plane fused both ({best_single_plane:.3}) — VAC argument not demonstrated");
    }
}
