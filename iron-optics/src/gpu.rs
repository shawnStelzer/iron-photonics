//! GPU angular-spectrum propagation (feature = "gpu").
//!
//! A drop-in accelerator for [`crate::Field::propagate`] that runs the whole
//! propagate resident on a Blackwell GB10 (sm_121) via iron-cuda's hand-written
//! PTX. The CPU `Field::propagate` in `lib.rs` is the verified f64 oracle and is
//! left completely untouched; this module is purely additive and opt-in.
//!
//! Two kernel paths, both verified against the physics oracles (reversibility,
//! energy, CPU-vs-GPU intensity) on a real GB10:
//!   * FUSED (default for n <= 4096): single-CTA shared-memory FFT + tiled
//!     coalesced transpose, 8 launches/propagate. Measured ~100-200x over the CPU
//!     radix-2 FFT (peak ~200x resident at n=1024, climbing through n=4096).
//!   * milestone-1 (n > 4096): per-stage global-memory FFT, ~46 launches; ~6-15x.
//!     Used as the large-n fallback until a >48 KB-smem fused path lands.
//!
//! The GPU path is f32 (consumer Blackwell FP64 is ~1/64 throughput); it matches
//! the CPU to the PHYSICS oracles (~1e-6 reversibility / intensity), not bitwise.
//!
//! Holding a `GpuPropagator` keeps the CUDA context + loaded modules alive across
//! many propagates. This convenience wrapper does a host<->device copy per call;
//! for maximum throughput keep the field resident on-device and call iron-cuda's
//! `OpticsFftFused::propagate_gpu` (which operates on `CudaBuffer`s) directly.

use crate::Field;
use iron_cuda::kernels::{OpticsFft, OpticsFftFused};
use iron_cuda::CudaDevice;

/// A live CUDA context + loaded optics FFT modules. Reuse across many propagates.
pub struct GpuPropagator {
    dev: CudaDevice,
    fused: OpticsFftFused,
    fallback: OpticsFft,
}

impl GpuPropagator {
    /// Initialize CUDA device 0 and load both the fused and milestone-1 modules.
    pub fn new() -> Result<Self, String> {
        let dev = CudaDevice::new(0)?;
        let fused = OpticsFftFused::new(&dev)?;
        let fallback = OpticsFft::new(&dev)?;
        Ok(Self { dev, fused, fallback })
    }

    /// GPU name (e.g. "NVIDIA GB10").
    pub fn device_name(&self) -> String {
        self.dev.name()
    }

    /// Propagate `field` by `z` metres in place on the GPU. `field.n` must be a
    /// power of two. Uploads, runs the resident propagate (fused for n<=4096,
    /// milestone-1 otherwise), downloads the result back into `field.data` (f64).
    /// Equivalent to the CPU `Field::propagate(z)` up to f32 precision.
    pub fn propagate(&self, field: &mut Field, z: f64) -> Result<(), String> {
        let n = field.n;
        let nbytes = n * n * 8;
        let mut bytes = Vec::with_capacity(nbytes);
        for c in &field.data {
            bytes.extend_from_slice(&(c.re as f32).to_le_bytes());
            bytes.extend_from_slice(&(c.im as f32).to_le_bytes());
        }
        let buf = self.dev.alloc(nbytes)?;
        self.dev.htod(&buf, &bytes)?;
        if n <= self.fused.max_n() {
            let scratch = self.dev.alloc(nbytes)?;
            let r = self.fused.propagate_gpu(&buf, &scratch, n, field.dx, field.lambda, z);
            self.dev.free(scratch)?;
            r?;
        } else {
            self.fallback.propagate_gpu(&buf, n, field.dx, field.lambda, z)?;
        }
        self.dev.synchronize()?;
        let mut out = vec![0u8; nbytes];
        self.dev.dtoh(&buf, &mut out)?;
        self.dev.free(buf)?;
        for (i, ch) in out.chunks(8).enumerate() {
            field.data[i].re = f32::from_le_bytes(ch[0..4].try_into().unwrap()) as f64;
            field.data[i].im = f32::from_le_bytes(ch[4..8].try_into().unwrap()) as f64;
        }
        Ok(())
    }
}
