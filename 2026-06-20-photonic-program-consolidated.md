# The Sovereign Photonic Program — Consolidated Writeup

**2026-06-20.** Supersedes `iron-optics/2026-06-20-diffractive-decoder-writeup.md` (which covered Part I only). Everything below is pure-Rust, zero-dependency, `cargo test` as the oracle; every number is emitted by a test assertion or measured on the real GB10, not transcribed by hand.

---

## 0. Honest framing (read this first)

This program built a **sovereign, verified, GPU-accelerated wave-optics stack** and used it to reproduce a published diffractive decoder, push past it along four measured axes, bound them with a computed theory ceiling, accelerate the whole thing ~130–200× on real silicon, and prototype five photonic-application bricks (security seal, AR combiner, optical neural net, optical matrix-multiply, optimal-radix study).

**What this is NOT: a string of scientific breakthroughs.** The concepts are largely reproduction or confirmation of established work. The durable value is (a) the **owned, end-to-end, physics-verified instrument** (most of this field is Python/TensorFlow; ours is sovereign pure-Rust on our own silicon), (b) a handful of **small genuinely-unpublished measured contributions** (the four seams), and (c) **de-risking** the photonic-compute vision in simulation. The novelty ledger in §6 states plainly what is reproduction, what is measured-new, what is engineering, and what is *not* a breakthrough.

---

## 1. The instrument

- **Physics core** (`iron-optics/src/lib.rs`): complex field, radix-2 FFT/2D-FFT, angular-spectrum propagation `H(f;z)=exp(ikz√(1−(λf)²))`, trainable phase masks, adjoint (backprop-through-the-wave) training. Verified against the laws it must obey *before* anything is built on it — FFT round-trips, energy conservation, propagation reversibility, lossless phase masks (5 tests).
- **Fidelity metric**: scale-invariant **correlation** + **self-dominance** (each plane matches its own target better than any other). PSNR is reported but is a poor discriminator for sparse targets (stays ~16–19 dB while correlation collapses).
- **GPU** (`iron-cuda`, hand-written PTX, sm_121): the propagator and full multi-mask training run resident on the GB10. ~130–200× over the CPU baseline, matching the CPU f64 oracle to ~1e-6. §4.

---

## 2. Part I — the diffractive decoder (reproduce → invent)

Target: Işıl/Ozcan et al., *Light: Sci. & Appl.* 2026 (arXiv:2512.20464) — one snapshot, a different image at each axial depth.

| Step | Result (mean self-correlation unless noted) |
|---|---|
| 2-plane baseline (reproduction) | loss halved; one snapshot → 2 images at 2 depths |
| 3-plane volume | 0.82 / 0.81 / 0.83 |
| **4-plane wall (naive "all masks up front")** | **fails**: worst self 0.345 < crosstalk 0.588 |
| **4-plane, interleaved decoder** | **breaks the wall**: 0.60/0.59/0.63/0.81; worst self 0.593 > worst crosstalk 0.495 |
| 8-plane golden-angle spiral | 8/8 self-dominant — a real 3D trajectory |
| "IRON" extended images (4 letters / 4 depths) | 0.86/0.91/0.92/0.95 (mean 0.91), loss → 27.6% |

Two findings forced by the oracle: (a) the 4-plane failure is **architectural, not capacity** — 32×32→64×64 (4× DOF) did not help; a control surface at each depth did. (b) **Points are the worst case** — extended images spread the conserved energy, collapsing the MSE floor and lifting fidelity ~0.59→0.91.

---

## 3. Part II — four measured seams + the theory ceiling

Each is sim-only on the existing oracle and fills a specific gap a literature check confirmed is open.

- **Seam 1 — quantized-phase capacity.** Projection fidelity vs bits-of-phase vs #planes (the QAT literature reports only *classification* accuracy). continuous 0.77(K4)/0.63(K8) → 4-bit 0.61/0.44 → 3-bit 0.43/0.32 → 2-bit 0.22/0.14 → 1-bit 0.04/0.03. Headline: **more planes need more bits** (K=8 loses planes faster). Fab guidance: ≥3–4-bit masks.
- **Seam 2 — colour × depth.** One passive height stack, R/G/B, **6 independent images by (colour, depth), 6/6 self-dominant**; same-depth cross-colour leak 0.36 < self-floor 0.51 (genuine chromatic separation). Sits in the gap between two 2026 Ozcan papers (mono-multiplane vs colour-single-plane).
- **Seam 3 — misalignment robustness (vaccination).** Naive multi-plane projection is catastrophically brittle (0.768 → **0.073 at ±1 px**). Mixed-schedule vaccination keeps clean fidelity (0.714) while holding 43%/35%/28% at ±1/2/3 px — **5–9× more robust**. (Vaccination was validated only on classification before.)
- **Seam 4 — tilted-manifold projection.** Image forms at **0.982** on a slant, beating the best of 21 flat planes (0.862). All prior diffractive projection uses parallel axis-normal planes.

**The DOF ceiling.** A finite aperture passes `N ≈ 2c/π` independent channels (Slepian–Pollak / Miller). We compute the prolate eigenspectrum with our own cyclic-Jacobi solver and **verify `#{λ>½} ≈ 2c/π` to ±1**. One principle predicts every seam: K parallel planes share N₂ modes (why naive fails), each interleaved mask injects ≤N₂ fresh DOF (why interleaving scales), a b-bit mask carries ≤b·N₂ bits (seam 1), C colours ×C (seam 2). **Honest punchline: our 32×32 sim is deep near-field (~3.3×10⁶ DOF/plane ≫ 1024 pixels) — never information-limited; the wall was architectural.** The ceiling binds only for real hardware (~4×10⁴ DOF/plane at 1 mm aperture, 1 cm throw).

---

## 4. Part III — GPU acceleration (measured on the real GB10, sm_121)

- **Hand-written PTX angular-spectrum propagate**, matches the CPU f64 oracle to ~1e-6. Milestone 1 (multi-launch): 6–15×. **Milestone 2 (fused shared-memory FFT + coalesced transpose): ~130–200× resident** (peak ~202× at n=1024), and the high plateau **holds at n=2048/4096** where the naive version had collapsed.
- **n=8192** enabled via an authorized 64 KB dynamic-shared-memory opt-in: still **123–137×**.
- **GPU-resident multi-mask training** (full forward + adjoint resident; grad-checked vs CPU f64 to 1.8e-4): **133× at n=1024** — a 1024² 8000-step run drops from **~4.4 hours (CPU) to ~3.4 minutes**.
- **The IRON seam HOLDS at n=1024** (self-corr ~0.87, all letters self-dominant — same as 32×32). This **dissolves the "32×32 toy" caveat**: the projection works at realistic apertures.
- Honest: single-*spot* targets are **degenerate at high n** (an energy-conserving field cannot pack into a few tiny spots — structural, seed-independent, GPU loss matched CPU exactly). Extended images are the well-posed target. compute-sanitizer deferred to a quiet window (correctness anchored by the per-step grad-check).

---

## 5. Part IV — the photonic application layer (five bricks)

All pure-Rust, oracle-gated.

- **iron-seal — optical security seal ("Verified by Iron").** A passive plate reveals a hidden code ONLY at the secret (wavelength, depth) key: reveal corr 0.810, every off-key/counterfeiter view ~0.00, **authentic-vs-counterfeit margin 0.791**. Quantified the selectivity↔reveal tradeoff.
- **iron-halo — multi-focal AR combiner (the VAC fix).** One passive combiner places a UI label at a near focal depth and a face at a far one: focus near → label 0.94 / face 0.42; focus far → 0.32 / 0.99. **No single focal plane shows both sharp** (best 0.648) ⇒ a flat display cannot render the scene without vergence-accommodation conflict; this can.
- **iron-d2nn — all-optical neural network + compute studies** (8 tests). Classifier 82.5% held-out (60–70% at 1550 nm). Findings in §6.
- **iron-matmul — verified optical matrix-multiply** (3 tests). A diffractive stack **is** a matmul to **7e-16** (machine precision), natively **unitary** (‖A†A−I‖=7e-16), and **designable** toward a chosen target unitary (operator fidelity 0.009→0.811, honest: phase-only + a few planes can't hit an arbitrary unitary perfectly).
- The GB10 kernel is what lets all of these be *designed* at realistic scale.

### The photon-compute findings (iron-d2nn)
- **Light computes, not just filters.** A linear D2NN's detector computes a *quadratic* — solves 2-bit XOR (100%) but is capped on 3-bit parity (~75%). A Kerr nonlinearity **breaks the ceiling: parity 88% > 75%** — *identically at 500 nm and 1550 nm telecom IR*.
- **The bottleneck was optimization, not the optics.** Plain momentum SGD stalls on the rough nonlinear landscape (nonlinear net can't even do XOR); **Adam + γ-curriculum realizes the advantage.** Validated by a finite-difference grad-check that first caught a real Wirtinger factor-of-2 bug in the gradient.
- **Programmable.** A fixed diffractive backbone + ONE tunable layer does 3 conflicting tasks (73% avg) by reloading only that layer; a same-depth fixed net collapses to 31% (chance). The tunable layer = the programmability (fix for "fixed-function once etched").
- **Parallel.** One mask stack runs 2 tasks at once by colour (R 88% / B 75%; control: R on the wrong task 8%) — throughput ×K via dispersion.
- **Optimal radix.** Binary (base 2) is the *worst* usable optical base (~14%, below chance). Accuracy knees at **base 8–16 (3–4 bits)** then plateaus; the optimum ≈ 2π/σ, climbing as fabrication noise drops. Optics is natively analog, so high radix is free until the level spacing meets the noise floor.

---

## 6. Novelty ledger (the honest accounting)

**Reproduction / confirmation of established work (NOT novel):** the diffractive decoder concept (Ozcan 2026); D2NN (Lin, *Science* 2018); angular spectrum (Goodman); the "interleaved" topology (standard multi-layer D2NN); optics-is-a-(unitary)-matmul (Miller multi-plane light conversion; optical computing); Kerr nonlinearity for compute (nonlinear optics); wavelength multiplexing (Ozcan); multi-focal AR / VAC (display research); optical security/encryption (established); **analog-beats-binary / optimal radix (information theory + analog optics).**

**Genuinely-unpublished *as measured* (small but real contributions):** the four seams — quantized-phase **projection** capacity; colour×depth **multi-plane** product; **projection** misalignment-robustness via vaccination; **tilted-manifold** trained-diffractive projection. Each fills a specific gap a lit check confirmed open.

**Durable engineering assets (the real value):** a sovereign, dependency-free, physics-verified differentiable wave-optics + DOF + **130–200× GPU** stack, owned end-to-end; five working application prototypes; the whole photonic-compute case de-risked in sim.

**The closest thing to an insight (still not a breakthrough):** "training, not the optics hardware, is the bottleneck for nonlinear optical compute — and the right optimizer realizes the advantage." Consistent with the known difficulty of training nonlinear optical networks; valuable, but not new ground.

**Did the latest work (optimal base) find a new breakthrough? No.** It is a clean measurement confirming established physics (analog optics, quantization-vs-SNR), consistent with seam 1.

---

## 7. Caveats (kept explicit)

- The seams and compute studies are **simulation**, mostly **32×32** (a few at n=1024 via GPU); not silicon.
- Seam 2 / iron-seal use the **thin-element, non-dispersive-index** approximation; real Δn(λ) is unmodeled.
- Seam 3's tradeoff is harsher than a real device would see (1 px = 3% of a 32-grid aperture); at n=1024 it should soften (a real, honest aperture-size effect — being measured in GPU milestone 4).
- Optical matmul reaches arbitrary unitaries only partially (0.81 with 12 planes); exact arbitrary unitary needs ~N planes (MPLC).
- Everything is **classical** wave optics — no entanglement, and it doesn't need it. Quantum photonics is a separate, far-harder machine (single photons, squeezed light); entanglement gives no free speedup to classical matmul/inference (no-communication theorem). A real v2 frontier, not a tweak.

---

## 8. What would make any of this a real contribution, and what's next

1. **Scale.** Re-run the four seams at n=1024 (GPU milestone 4, in flight) to put real-aperture numbers against the DOF ceiling — dissolving the small-grid caveat for the seams as it already did for the decoder.
2. **A fair head-to-head** vs the published decoder at identical specs (planes, NA, λ, pixel count) showing we *beat* reported fidelity — the only path from "reproduction" to "contribution" on the core result.
3. **Fabricate.** The sim output is a fabricable mask design; seam 1 already says the bit-depth (≥3–4) and §5 the optimal radix (8–16). Wisconsin nanofab.
4. **Material dispersion** for seam 2 / the seal; a **continuous** tilt for seam 4; **generalization-vs-memorization** for projectors (the one untouched seam).

The instrument — sovereign, verified, GPU-accelerated, owned end-to-end — is the asset. The science is honest: reproduction + a few small measured contributions + a de-risked vision, not a pile of breakthroughs.

---

*Reproducibility: `cargo test --release` in each crate (iron-optics, iron-seal, iron-halo, iron-d2nn, iron-matmul); research sweeps via `cargo test --release -- --ignored <name>`; GPU via the `gpu` feature + the iron-optics-gpu-bench on the GB10.*
