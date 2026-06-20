# Sovereign Diffractive-Optics Suite (pure-Rust, zero-dependency)

A self-contained set of verified, dependency-free Rust crates for **differentiable wave-optics
simulation and diffractive-optical-network design**. Built as a reproduce-then-explore study of the
snapshot 3D diffractive decoder (Işıl/Ozcan et al., *Light: Sci. & Appl.* 2026, arXiv:2512.20464),
with the underlying physics anchored in D2NN (Lin et al., *Science* 2018) and angular-spectrum
Fourier optics (Goodman). Every result is gated by the wave-sim oracle — `cargo test` is the proof.

> **Honest scope:** this is **simulation + design software**, not fabricated hardware. The *concept*
> (different images at different axial depths from one passive diffractive volume) is reproduction of
> published work; the contributions here are (a) a sovereign, physics-verified, GPU-accelerable
> instrument owned end-to-end, and (b) a handful of genuinely-unpublished **measured** results (the
> "seams"). See `2026-06-20-photonic-program-consolidated.md` for the full, honestly-laid-out account
> including a novelty ledger and caveats.

## Crates (each builds + tests independently: `cd <crate> && cargo test --release`)

| Crate | What it is |
|---|---|
| **iron-optics** | The core: complex field, FFT/2D-FFT, **angular-spectrum propagation** (physics-verified), trainable phase masks, the **interleaved diffractive decoder** (control surface per readout plane — breaks the multi-plane wall), 8-plane 3D-trajectory + extended-image projection, four measured **seams** (quantized-phase capacity, colour×depth, misalignment-robustness via vaccination, tilted-manifold), and a verified **communication-mode DOF / Shannon-number ceiling**. 16 tests. |
| **iron-seal** | Optical security seal: a passive plate that reveals a hidden code only at a secret (wavelength, depth) key (sharp 2D optical key, authentic-vs-counterfeit margin ≈0.79). |
| **iron-halo** | Multi-focal AR combiner: one passive element places content at multiple **real focal depths** — the fix for the vergence-accommodation conflict (no single focal plane shows both sharp). |
| **iron-d2nn** | All-optical diffractive neural network: classifies inputs by pure light propagation; demonstrates **light computes (not just filters)** via a Kerr nonlinearity breaking the linear quadratic ceiling (Adam optimizer is the enabler), a programmable (one-tunable-layer) variant, wavelength-parallel inference, and the **optimal radix (≈8–16 phase levels, binary is worst)**. 8 tests. |
| **iron-matmul** | Optical matrix-multiply: a diffractive stack **is** an exact matmul (machine precision), natively **unitary**; arbitrary matrices via SVD = two unitary meshes + a diagonal. |
| **iron-photonic-attention** | Optical co-processor for the transformer: SVD-based arbitrary GEMM (exact) + a photonic attention head with a measured **precision knee** (~6-bit) vs an electronic float reference; honest about the I/O wall. |
| **iron-photonics** | **The toolkit** — consolidates the above into one library + a design CLI that emits a **fabricable** mask design (phase masks quantized to N levels = etch steps / SLM settings, + manifest), re-simulated to verify "what-you-fab = what-you-get". `cargo run --release --bin iron-photonics -- design --demo trio --bits 4 --out design.txt`. |

## Quick start
```
cd iron-optics && cargo test --release          # physics core + decoder + seams (some sweeps are #[ignore]d)
cd ../iron-photonics && cargo test --release     # the toolkit
cargo run --release --bin iron-photonics -- design --demo spiral --bits 4 --out design.txt
```
Research sweeps are marked `#[ignore]` (they train several models): run e.g.
`cargo test --release -- --ignored sweep` (quantized-phase capacity), `... color_depth`, `... vaccin`, `... tilted`.

## Key honest caveats (for whoever builds on this)
- All results are **simulation**, mostly **32×32** grids (a few validated at n=1024 on GPU). Not silicon.
- The fidelity metric is scale-invariant **correlation / self-dominance**; raw MSE has an energy-conservation floor (you cannot pack conserved energy into tiny spots — extended images are the well-posed target).
- Seam approximations: thin-element non-dispersive-index (colour×depth / seal), band-discretized tilt (tilted manifold). Real material dispersion Δn(λ) and a continuous tilt are unmodeled.
- Optical matmul reaches *arbitrary* unitaries only partially with few planes (multi-plane light conversion needs ~N planes).

## The open / physical frontier (what a lab could do next)
- **Fabricate** a design: the toolkit's output is a fabricable mask (≥3–4-bit phase per the capacity study). Nanofab litho (e.g. UW-Madison NFC) or THz-scale 3D printing for the passive cascade.
- **SLM bench**: a phase-only LCoS SLM (Holoeye/Thorlabs) physically realizes a single mask / the reconfigurable layer — load the toolkit's quantized levels directly.
- **Scale**: re-run the seams at realistic aperture/NA where the DOF ceiling actually binds.
- **Remaining seam**: generalization-vs-memorization for diffractive projectors.

Pure Rust, zero external dependencies, MIT-spirit sovereign code. Built 2026-06-20.
