# Announcing iron-photonics — a pure-Rust diffractive optical-computing simulator (open source, MIT)

**TL;DR:** `iron-photonics` is a sovereign, **zero-dependency Rust** toolkit for simulating and
designing **diffractive optical neural networks** — the kind of computing where light passing
through trained phase masks *is* the computation. Every result is verified by `cargo test` (the
wave-physics sim is the correctness oracle). It reproduces a recent *Light: Science & Applications*
result, explores a few measured extensions, and exports **fabricable mask designs**. MIT-licensed,
built as a learning resource and a sovereign research instrument.

**Repo:** https://github.com/shawnStelzer/iron-photonics

---

## What it is

Diffractive optical neural networks (D2NNs) compute with light: an input is encoded into a coherent
optical field, propagates through a stack of passive phase masks (the trained "weights"), and the
output plane is read by a detector — the calculation happens at the speed of light, with no
electronics in the forward path. `iron-photonics` is a from-scratch, dependency-free Rust
implementation of the full differentiable wave-optics stack needed to *design* such systems.

It is a **reproduce-then-explore** study of the snapshot 3D diffractive decoder
(Işıl, Chen, Li, … Ozcan, *Light: Sci. & Appl.* 2026, arXiv:2512.20464), grounded in the foundational
D2NN work (Lin et al., *Science* 2018) and angular-spectrum Fourier optics (Goodman).

## What's inside (7 zero-dependency crates)

- **iron-optics** — verified wave core (FFT, angular-spectrum propagation, phase masks), the
  interleaved diffractive decoder (a control surface per readout plane — projects different images
  at different axial depths), 8-plane 3D-trajectory + extended-image projection, four measured
  "seams" (quantized-phase fabrication capacity, colour×depth multiplexing, misalignment robustness,
  tilted-manifold projection), and a verified communication-mode (degrees-of-freedom / Shannon)
  capacity ceiling.
- **iron-seal** — an optical security seal: a passive plate that reveals a hidden code only under a
  secret (wavelength, depth) key.
- **iron-halo** — a multi-focal augmented-reality combiner that places content at multiple real
  focal depths (the fix for the vergence-accommodation conflict).
- **iron-d2nn** — an all-optical neural network: classification by pure light propagation;
  demonstrates that an optical Kerr nonlinearity lets the network compute beyond a linear filter,
  and measures the optimal phase radix (~8–16 levels; binary is worst).
- **iron-matmul** — an exact, natively-unitary optical matrix multiply; arbitrary matrices via SVD.
- **iron-photonic-attention** — a sketch of an optical co-processor for transformer attention, with
  a measured precision knee.
- **iron-photonics** — the toolkit: one library + a CLI that emits a **fabricable** mask design
  (phase masks quantized to N levels = etch steps / spatial-light-modulator settings, plus a
  physical manifest), re-simulated to verify "what-you-fabricate = what-you-get".

## Honest scope (please read)

This is **simulation and design software, not fabricated hardware.** The *concept* — different
images at different axial depths from one passive diffractive volume — is a reproduction of published
work; the contributions here are (1) a sovereign, physics-verified, GPU-accelerable instrument owned
end-to-end (most of this field is Python/TensorFlow), and (2) a handful of genuinely-unpublished
*measured* results on toy (mostly 32×32) grids. The repository ships a full novelty ledger and an
explicit list of caveats and approximations — nothing here is overclaimed.

## Run it

```sh
git clone https://github.com/shawnStelzer/iron-photonics
cd iron-photonics/iron-optics && cargo test --release        # physics core + decoder + seams
cd ../iron-photonics && cargo run --release --bin iron-photonics -- design --demo spiral --bits 4 --out design.txt
```

Pure Rust, zero external dependencies. `cargo test` is the proof.

## For researchers / students

The toolkit's output is a fabricable mask design (≥3–4-bit phase per the capacity study), suitable
for nanofabrication or a spatial light modulator. Open directions noted in the README include
scaling to realistic aperture/NA, real material dispersion, and generalization-vs-memorization for
diffractive projectors. Contributions and corrections welcome.

*Released 2026 under the MIT License.*
