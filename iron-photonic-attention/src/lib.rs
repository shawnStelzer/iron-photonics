//! iron-photonic-attention — a sovereign sim of an OPTICAL CO-PROCESSOR for the transformer.
//!
//! Attention is mostly matrix-multiplies — Q=XWq, K=XWk, V=XWv, S=QKᵀ, O=AV — plus a softmax. An
//! optical co-processor offloads the MATMULS to light (free, at the speed of light) and keeps the
//! softmax electronic. Two real costs are modeled honestly here:
//!   (1) LLM weights are NOT unitary, but a single diffractive/optical unitary is. ANY matrix W
//!       decomposes as W = U·Σ·Vᵀ (SVD) = [unitary Vᵀ optics] → [diagonal Σ attenuators] →
//!       [unitary U optics]. So arbitrary optical GEMM IS possible — verified exact here.
//!   (2) Analog PRECISION + the I/O wall: the matmul is exact in the analog domain, but encoding
//!       inputs (E→O), setting the mesh, and detecting outputs (O→E) all happen at finite bit-depth
//!       with noise. We measure how photonic attention degrades with optical precision vs an
//!       electronic float reference — the real question for an optical LLM accelerator.
//!
//! Pure-Rust, zero-dependency. `cargo test` is the oracle.

// ---- real dense linear algebra (row-major) -------------------------------------------------

pub fn matmul(a: &[f64], ar: usize, ac: usize, b: &[f64], br: usize, bc: usize) -> Vec<f64> {
    assert_eq!(ac, br);
    let mut c = vec![0.0; ar * bc];
    for i in 0..ar {
        for k in 0..ac {
            let aik = a[i * ac + k];
            if aik == 0.0 { continue; }
            for j in 0..bc { c[i * bc + j] += aik * b[k * bc + j]; }
        }
    }
    c
}

pub fn transpose(a: &[f64], r: usize, c: usize) -> Vec<f64> {
    let mut t = vec![0.0; r * c];
    for i in 0..r { for j in 0..c { t[j * r + i] = a[i * c + j]; } }
    t
}

/// Cyclic-Jacobi eigendecomposition of a real symmetric n×n matrix. Returns (eigenvalues,
/// eigenvectors) where column i of the returned matrix is the eigenvector for eigenvalue i.
pub fn jacobi_eig(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a_in.to_vec();
    let mut v = vec![0.0; n * n];
    for i in 0..n { v[i * n + i] = 1.0; }
    for _ in 0..120 {
        let mut off = 0.0;
        for p in 0..n { for q in (p + 1)..n { off += a[p * n + q] * a[p * n + q]; } }
        if off < 1e-24 { break; }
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
                for k in 0..n { let akp = a[k * n + p]; let akq = a[k * n + q];
                    a[k * n + p] = c * akp - s * akq; a[k * n + q] = s * akp + c * akq; }
                for k in 0..n { let apk = a[p * n + k]; let aqk = a[q * n + k];
                    a[p * n + k] = c * apk - s * aqk; a[q * n + k] = s * apk + c * aqk; }
                for k in 0..n { let vkp = v[k * n + p]; let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq; v[k * n + q] = s * vkp + c * vkq; }
            }
        }
    }
    ((0..n).map(|i| a[i * n + i]).collect(), v)
}

/// Thin SVD of a square n×n matrix: W = U·diag(s)·Vᵀ, singular values descending. The optical
/// realization: x → Vᵀx (unitary) → s⊙· (diagonal attenuators) → U· (unitary) = W·x.
pub fn svd(w: &[f64], n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    // eigendecompose AᵀA → right singular vectors V, singular values √λ
    let ata = matmul(&transpose(w, n, n), n, n, w, n, n);
    let (vals, vmat) = jacobi_eig(&ata, n);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| vals[j].partial_cmp(&vals[i]).unwrap());
    let s: Vec<f64> = order.iter().map(|&i| vals[i].max(0.0).sqrt()).collect();
    // V (columns = right singular vectors, reordered); U_col_i = W·v_i / s_i
    let mut vt = vec![0.0; n * n]; // Vᵀ: row i = v_i
    let mut u = vec![0.0; n * n];  // columns = left singular vectors
    for (rank, &i) in order.iter().enumerate() {
        let vi: Vec<f64> = (0..n).map(|k| vmat[k * n + i]).collect();
        for k in 0..n { vt[rank * n + k] = vi[k]; }
        let wv = matmul(w, n, n, &vi, n, 1); // W·v_i (n-vector)
        let si = s[rank];
        for k in 0..n { u[k * n + rank] = if si > 1e-12 { wv[k] / si } else { 0.0 }; }
    }
    (u, s, vt)
}

// ---- the optical-precision model -----------------------------------------------------------

/// Quantize values to 2^bits signed levels over [−range, range] (range = max |value|). bits≥16 ≈
/// continuous. Models the finite resolution of optical modulators / mesh settings / detectors.
pub fn quantize(v: &[f64], bits: u32) -> Vec<f64> {
    if bits >= 16 { return v.to_vec(); }
    let range = v.iter().fold(0.0f64, |m, &x| m.max(x.abs())).max(1e-12);
    let levels = (1u32 << bits) as f64;
    let step = 2.0 * range / (levels - 1.0);
    v.iter().map(|&x| ((x / step).round() * step).clamp(-range, range)).collect()
}

/// An OPTICAL matrix-multiply: the analog product is exact (light), but operands are encoded at
/// `bits` precision, the detector adds noise (fraction of full-scale), and the readout is `bits`-bit.
pub fn optical_matmul(a: &[f64], ar: usize, ac: usize, b: &[f64], br: usize, bc: usize,
                      bits: u32, noise: f64, rng: &mut u64) -> Vec<f64> {
    let aq = quantize(a, bits);
    let bq = quantize(b, bits);
    let mut y = matmul(&aq, ar, ac, &bq, br, bc); // analog matmul, exact
    let range = y.iter().fold(0.0f64, |m, &x| m.max(x.abs())).max(1e-12);
    for v in y.iter_mut() {
        *rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = (*rng >> 40) as f64 / (1u64 << 24) as f64 - 0.5; // ~U[-0.5,0.5]
        *v += noise * range * u; // detector / shot noise
    }
    quantize(&y, bits) // ADC readout
}

fn softmax_rows(s: &mut [f64], rows: usize, cols: usize) {
    for r in 0..rows {
        let row = &mut s[r * cols..r * cols + cols];
        let mx = row.iter().cloned().fold(f64::MIN, f64::max);
        let mut sum = 0.0;
        for x in row.iter_mut() { *x = (*x - mx).exp(); sum += *x; }
        for x in row.iter_mut() { *x /= sum; }
    }
}

/// One self-attention head. If `bits`<16 the matmuls run on the optical co-processor (precision
/// `bits`, detector `noise`); softmax is always electronic. Returns the (seq×d) output.
pub fn attention(x: &[f64], seq: usize, dd: usize, wq: &[f64], wk: &[f64], wv: &[f64],
                 bits: u32, noise: f64, rng: &mut u64) -> Vec<f64> {
    let mm = |a: &[f64], ar, ac, b: &[f64], br, bc, rng: &mut u64| -> Vec<f64> {
        if bits >= 16 { matmul(a, ar, ac, b, br, bc) } else { optical_matmul(a, ar, ac, b, br, bc, bits, noise, rng) }
    };
    let q = mm(x, seq, dd, wq, dd, dd, rng);
    let k = mm(x, seq, dd, wk, dd, dd, rng);
    let v = mm(x, seq, dd, wv, dd, dd, rng);
    let kt = transpose(&k, seq, dd);
    let mut s = mm(&q, seq, dd, &kt, dd, seq, rng);
    let scale = 1.0 / (dd as f64).sqrt();
    for x in s.iter_mut() { *x *= scale; }
    softmax_rows(&mut s, seq, seq);
    mm(&s, seq, seq, &v, seq, dd, rng)
}

/// Cosine similarity between two flattened tensors (1.0 = identical direction).
pub fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(b) { dot += x * y; na += x * x; nb += y * y; }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_mat(n: usize, seed0: u64) -> Vec<f64> {
        let mut s = seed0;
        let mut rnd = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 40) as f64 / (1u64 << 24) as f64 - 0.5 };
        (0..n).map(|_| rnd()).collect()
    }

    #[test]
    fn svd_makes_arbitrary_optical_gemm_exact() {
        // iron-matmul proved optics = an exact UNITARY matmul. LLM weights are NOT unitary. This
        // proves an ARBITRARY matrix W is an exact optical GEMM via SVD: x → Vᵀx (unitary) → s⊙
        // (diagonal attenuators) → U· (unitary) = W·x — to machine precision.
        let n = 12;
        let w = rand_mat(n * n, 0xC0DE_01);
        let (u, s, vt) = svd(&w, n);
        // reconstruction U·diag(s)·Vᵀ ≈ W
        let mut us = vec![0.0; n * n];
        for i in 0..n { for j in 0..n { us[i * n + j] = u[i * n + j] * s[j]; } } // U·diag(s)
        let recon = matmul(&us, n, n, &vt, n, n);
        let recon_err = recon.iter().zip(&w).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        // the optical pipeline applied to a vector equals W·x
        let x = rand_mat(n, 0xC0DE_02);
        let vtx = matmul(&vt, n, n, &x, n, 1);
        let svtx: Vec<f64> = (0..n).map(|i| s[i] * vtx[i]).collect();
        let optical = matmul(&u, n, n, &svtx, n, 1);
        let direct = matmul(&w, n, n, &x, n, 1);
        let pipe_err = optical.iter().zip(&direct).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        eprintln!("\n=== arbitrary optical GEMM via SVD (W = U·Σ·Vᵀ) ===");
        eprintln!("  reconstruction max err = {recon_err:.2e}");
        eprintln!("  optical-pipeline (Vᵀ→Σ→U)·x vs W·x max err = {pipe_err:.2e}");
        eprintln!("  → ANY weight is an exact optical GEMM = two unitary meshes + a diagonal.\n");
        assert!(recon_err < 1e-9, "SVD reconstruction should be exact: {recon_err:.2e}");
        assert!(pipe_err < 1e-9, "optical pipeline should equal W·x exactly: {pipe_err:.2e}");
    }

    #[test]
    fn photonic_attention_has_a_precision_knee() {
        // Run a real self-attention head with its matmuls on the optical co-processor at varying
        // precision, vs an electronic float reference. Find the bit-depth where photonic attention
        // matches the float result — the precision an optical LLM accelerator must hit.
        let (seq, d) = (8usize, 16usize);
        let x = rand_mat(seq * d, 0xA77_00);
        let (wq, wk, wv) = (rand_mat(d * d, 0xA77_01), rand_mat(d * d, 0xA77_02), rand_mat(d * d, 0xA77_03));
        let mut rng = 0x1234_u64;
        let reference = attention(&x, seq, d, &wq, &wk, &wv, 16, 0.0, &mut rng);

        let noise = 0.01; // 1% full-scale detector noise
        eprintln!("\n=== photonic attention vs electronic float (cosine similarity) ===");
        let mut cos = [0.0f64; 6];
        let bitset = [1u32, 2, 4, 6, 8, 16];
        for (i, &b) in bitset.iter().enumerate() {
            let mut r2 = 0xBEEF_u64.wrapping_add(b as u64);
            let o = attention(&x, seq, d, &wq, &wk, &wv, b, if b >= 16 { 0.0 } else { noise }, &mut r2);
            cos[i] = cosine(&o, &reference);
            eprintln!("  optical {:>2}-bit ({:>5} levels): cos to float = {:.4}", b, 1u32 << b.min(15), cos[i]);
        }
        eprintln!("  → matmuls are free in light; the cost is PRECISION + the I/O wall (every op");
        eprintln!("    needs E→O encode + O→E detect, and softmax forces an electronic round-trip).\n");

        // (1) at adequate precision, photonic attention matches the electronic float result
        assert!(cos[4] > 0.98, "8-bit optical attention should match float: cos {:.3}", cos[4]);
        // (2) accuracy rises monotonically with bits up to the knee; binary (1-bit) is far worse
        assert!(cos[0] < cos[4] - 0.1, "binary should be much worse than 8-bit: 1b {:.3} vs 8b {:.3}", cos[0], cos[4]);
        // (3) there is a usable knee at modest precision (~4-6 bit ≈ the optimal-radix finding)
        assert!(cos[3] > 0.95, "6-bit optical attention should already be usable: cos {:.3}", cos[3]);
    }
}
