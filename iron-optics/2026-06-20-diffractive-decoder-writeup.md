# A Sovereign, Verified Study of Multi-Plane Diffractive Image Projection

**iron-optics — 2026-06-20.** Pure-Rust (zero-dependency) differentiable wave-optics
simulator; `cargo test` is the oracle. 16 tests, all green.

---

## Abstract

We reproduce the snapshot 3D diffractive decoder (Işıl, Chen, Li, Ardıç, … Ozcan,
*Light: Sci. & Appl.* 2026, arXiv:2512.20464) — a digital encoder + passive multilayer
diffractive decoder that projects a different image at each axial depth from a single
snapshot — in a fully-owned pure-Rust stack, then push past it along four axes that the
published literature leaves open and bound all four with a first-principles
degrees-of-freedom (DOF) ceiling we compute and verify. **The concept is reproduction,
not new physics; the four "seams" are genuinely-unpublished *measured* results for dense
projection, and the unifying value is a sovereign, verified instrument.**

---

## 1. What this is, and what it is not

Honest framing up front (a lit check confirmed each claim):

- The **target concept is a reproduction** of Işıl/Ozcan 2026.
- The **machinery is foundational**: diffractive deep neural networks (D2NN; Lin et al.,
  *Science* 2018) trained by backprop through a wave model; angular-spectrum free-space
  propagation (Goodman, *Introduction to Fourier Optics*).
- Our "interleaved" decoder topology (a control mask near each readout plane) is the
  **standard multilayer D2NN layout**, re-derived empirically — not a new architecture.

What *is* new here: (i) a sovereign, dependency-free, physics-verified differentiable
optics engine that we own end to end, where most D2NN work is Python/TensorFlow; and
(ii) four measured projection results that fill specific gaps in the published record,
each gated by the wave-sim oracle (which refused several plateaued "almost passes" along
the way).

---

## 2. The instrument

`src/lib.rs`: complex field type, radix-2 FFT/2D-FFT, **angular-spectrum propagation**
`H(f;z)=exp(ikz√(1−(λf_x)²−(λf_y)²))`, trainable phase masks, and adjoint
(backprop-through-the-wave) training with momentum. The physics core is verified against
the laws it must obey *before* any optimization is built on it: FFT round-trips, energy
conservation, propagation reversibility (`propagate(z)∘propagate(−z)=I`), lossless phase
masks. A wrong propagator would silently corrupt every downstream result; these 5 tests
are the foundation.

**Fidelity metric.** Because an energy-conserving field has a free overall scale and
cannot pack all its energy into a few pixels (a "scattered-light pedestal" floors the raw
squared error), we judge projection by scale-invariant **normalized correlation** and by
**self-dominance** (each plane's image correlates with *its own* target better than with
any other plane's). PSNR is reported but is a poor discriminator for sparse targets
(it stayed ~16–19 dB while correlation collapsed across the quantization sweep).

---

## 3. The reproduce → invent arc

| Step | Result (mean self-correlation unless noted) |
|---|---|
| 2-plane baseline (reproduction) | loss halved; one snapshot → 2 images at 2 depths |
| 3-plane volume | 0.82 / 0.81 / 0.83 — spot flies left→center→right |
| **4-plane wall (naive "all masks up front")** | **fails**: worst self 0.345 < crosstalk 0.588 (an inner plane resembles a *neighbour's* target more than its own) |
| **4-plane, interleaved decoder** | **breaks the wall**: 0.60/0.59/0.63/0.81; worst self 0.593 > worst crosstalk 0.495 (every plane self-dominant) |
| 8-plane golden-angle spiral | 8/8 self-dominant — a real 3D trajectory (vortex) |
| "IRON" extended images (4 letters at 4 depths) | 0.86/0.91/0.92/0.95 (mean 0.91), loss → 27.6% |

Two findings forced by the oracle: (a) the 4-plane failure is **architectural, not
capacity** — going 32×32→64×64 (4× the grid DOF) did *not* help; placing a control surface
at each depth did. (b) **Points are the worst case** — extended images spread the
conserved energy, collapsing the MSE floor (~68% for spots → 27.6% for letters) and
lifting fidelity (~0.59 → 0.91); this is exactly why the paper projects images.

---

## 4. Four open seams (measured)

Each is sim-only on the existing oracle and fills a specific published gap.

**Seam 1 — Fabrication-constrained (quantized-phase) capacity.** The
quantization-aware-training literature reports *classification* accuracy vs bits-of-phase;
the projection-fidelity penalty is unpublished. With straight-through quantization
(2^b levels):

| phase | K=4 planes | K=8 planes |
|---|---|---|
| continuous | 0.77 | 0.63 |
| 4-bit | 0.61 | 0.44 |
| 3-bit | 0.43 | 0.32 |
| 2-bit | 0.22 | 0.14 |
| 1-bit | 0.04 | 0.03 |

Monotone collapse; 1-bit destroys multi-plane projection; and the **headline coupling —
more planes need more bits** (at 2-bit, K=8 keeps only 3/8 planes self-dominant vs K=4's
4/4). **Fab guidance: ≥3–4-bit masks before committing to the cleanroom.**

**Seam 2 — Color × depth multiplexing.** Mono-multiplane (Işıl/Ozcan) and
color-single-plane (wavelength-keyed storage) exist separately; their *product* does not.
A single passive height-profile stack (phase scales as `φ_λ = φ₀·λ₀/λ`, each colour
propagated with its own transfer function) under R/G/B illumination projects **6
independent images by (colour, depth), 6/6 self-dominant** (R 0.63/0.91, G 0.54/0.85,
B 0.51/0.87). Decisive sub-test: same-depth different-colour images — separable *only* by
wavelength, no focus cue — leak 0.362, below the 0.510 self-floor. Genuine chromatic
multiplexing.

**Seam 3 — Misalignment robustness via "vaccination."** Vaccination (training under random
perturbation) was validated only on classification. Modelling lateral mask displacement
(with the gradient correctly un-shifted: the adjoint of a shift-by-*s* is a shift-by-(−*s*)):

| misalignment | naive | vaccinated (mixed ±1px) |
|---|---|---|
| clean (0px) | 0.768 (100%) | 0.714 (100%) |
| ±1px | 0.073 (9%) | 0.305 (43%) |
| ±2px | 0.022 (3%) | 0.248 (35%) |
| ±3px | 0.033 (4%) | 0.202 (28%) |

Naive multi-plane projection is **catastrophically brittle** (9% fidelity at a *single*
pixel of error). A mixed schedule (half clean, half ±1px-perturbed) keeps clean fidelity
nearly intact while being **5–9× more robust** — near-free robustness.

**Seam 4 — Tilted-manifold projection.** All published diffractive projection reads on
flat planes ⟂ the axis. A `TiltedDecoder` reads on a plane tilted about y (each column at
its own depth, band-discretized). The image forms at **0.982** on a 160 µm slant, while
the best of 21 flat planes swept through the volume reaches only **0.862** — the image
lives on the slant, not on any parallel plane (margin 0.119).

---

## 5. The ceiling that unifies them

A finite-aperture system passes only `N ≈ 2c/π` independent channels (the Shannon
number / prolate communication-mode count; Slepian–Pollak, Miller's DOF theory). We
compute the prolate eigenspectrum with our own cyclic-Jacobi solver and **verify
`#{λ>½} ≈ 2c/π` to within ±1** (c = 8…24), with the characteristic sharp 1→0 eigenvalue
knee landing exactly at the count — a hard channel ceiling. Mapping to optics
(`N₁ = D_in·D_out/λz`, per-plane 2D-DOF ≈ N₁²) yields one principle that explains every
result above:

| Observation | Bound that predicts it |
|---|---|
| Naive decoder fails past ~2 planes | K parallel planes from one field **share** its N₂ modes |
| Interleaving breaks the wall | each control mask **injects** ≤ N₂ fresh DOF → K_max grows with masks |
| Seam 1: fewer bits → fewer planes | a b-bit mask carries ≤ b·N₂ bits → usable DOF shrinks |
| Seam 2: colour × depth works | C colours add an independent axis → capacity ×C |
| Seam 3: perturbation degrades fidelity | misalignment scrambles modes → usable DOF shrinks; vaccination spends modes on a robust subspace |
| Seam 4: tilt is "free" | a tilted readout re-maps the *same* mode budget onto a non-parallel manifold |

**The honest punchline the ceiling delivered:** our 32×32 sim is deep near-field
(N₁ ≈ 1820, ~3.3×10⁶ DOF/plane ≫ 1024 pixels) — it was **never information-limited**, so
the 4-plane wall was purely architectural, exactly as the seams showed. The DOF ceiling
becomes the binding constraint only for real hardware (~4×10⁴ DOF/plane for a 1 mm
aperture at 1 cm throw).

---

## 6. Caveats (kept explicit)

- All results are **simulation** at **32×32** — small, near-field; not silicon.
- Seam 2 uses the **thin-element, non-dispersive-index** approximation (`φ∝height/λ`);
  real material dispersion Δn(λ) is unmodeled.
- Seam 3's tradeoff is **harsher than a real device would see**: 1px = 3% of this tiny
  aperture; a realistic large aperture makes ±1px a fractional perturbation.
- Seam 4's tilt is **band-discretized** (8 strips), an approximation to a continuous slant.

---

## 7. What would make this publishable, and what's next

A genuine contribution would require either (a) a fair head-to-head against the published
decoder at *identical* specs showing we beat its reported fidelity, or (b) attacking an
open question — which the four seams begin to do, but at toy scale. The credible path:

1. **GPU the propagator** (a designed angular-spectrum PTX kernel exists) → run at the
   grid sizes where the DOF ceiling actually binds, turning toy curves into real ones.
2. **Re-run all four seams at realistic aperture/NA** so the caveats in §6 dissolve.
3. **Generalization vs memorization** for projectors (the one remaining seam).
4. Add real **material dispersion** to seam 2 and a **continuous** tilt to seam 4.

The instrument — sovereign, verified, dependency-free — is the durable asset; the seams
are the map of where the open ground is.

---

*Reproducibility: `cargo test --release` (12 fast tests); the four seams +
DOF detail run via `cargo test --release -- --ignored {sweep|color_depth|vaccin|tilted}`.
Every number above is emitted by a test assertion, not transcribed by hand.*
