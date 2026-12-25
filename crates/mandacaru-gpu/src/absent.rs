//! Targets without Metal: the device does not exist, so no kernel can be called.
use crate::{GemmJob, Result, Rotation, Source, Target};
use num_complex::Complex32;
use std::sync::Arc;

/// The system device; never constructible here.
pub enum Device {}
/// A compiled transform; never constructible here.
pub enum Fft3Plan {}
/// A compiled float64 transform; never constructible here.
pub enum Fft3PlanF64 {}

impl Device {
    /// There is no device off macOS.
    pub fn system() -> Option<&'static Device> {
        None
    }
    pub fn name(&self) -> &str {
        match *self {}
    }
    pub fn backend(&self) -> &'static str {
        match *self {}
    }
    pub fn supports_f64(&self) -> bool {
        match *self {}
    }
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f64(
        &self,
        _transpose_a: bool,
        _m: usize,
        _n: usize,
        _k: usize,
        _alpha: f64,
        _a: &[f64],
        _lda: usize,
        _b: &[f64],
        _ldb: usize,
        _beta: f64,
        _c: &mut [f64],
        _ldc: usize,
    ) -> Result<()> {
        match *self {}
    }
    pub fn gemm_f32(&self, _jobs: &mut [GemmJob<'_>]) -> Result<()> {
        match *self {}
    }
    pub fn supports_gemm(&self, _job: &GemmJob<'_>) -> bool {
        match *self {}
    }
    pub fn fft3_plan(&self, _shape: [usize; 3]) -> Result<Option<Arc<Fft3Plan>>> {
        match *self {}
    }
    pub fn fft3(
        &self,
        _plan: &Fft3Plan,
        _data: Target<'_, Complex32>,
        _inverse: bool,
    ) -> Result<()> {
        match *self {}
    }
    pub fn poisson(
        &self,
        _plan: &Fft3Plan,
        _data: Target<'_, Complex32>,
        _kernel: Source<'_, Complex32>,
    ) -> Result<()> {
        match *self {}
    }
    pub fn rotate_chain(
        &self,
        _state: Target<'_, Complex32>,
        _rotations: &[Rotation<'_>],
    ) -> Result<()> {
        match *self {}
    }
    pub fn overlap(
        &self,
        _bra: Source<'_, Complex32>,
        _ket: Source<'_, Complex32>,
        _flip: u64,
        _strings: &[(u64, [f32; 2])],
    ) -> Result<[f32; 2]> {
        match *self {}
    }
    pub fn fft3_plan_f64(&self, _shape: [usize; 3]) -> Result<Option<Arc<Fft3PlanF64>>> {
        match *self {}
    }
    pub fn fft3_f64(
        &self,
        _plan: &Fft3PlanF64,
        _data: &mut [num_complex::Complex64],
        _inverse: bool,
    ) -> Result<()> {
        match *self {}
    }
    pub fn poisson_f64(
        &self,
        _plan: &Fft3PlanF64,
        _data: &mut [num_complex::Complex64],
        _kernel: &[num_complex::Complex64],
    ) -> Result<()> {
        match *self {}
    }
    pub fn rotate_chain_f64(
        &self,
        _state: &mut [num_complex::Complex64],
        _rotations: &[crate::RotationF64<'_>],
    ) -> Result<()> {
        match *self {}
    }
    pub fn overlap_f64(
        &self,
        _bra: &[num_complex::Complex64],
        _ket: &[num_complex::Complex64],
        _flip: u64,
        _strings: &[(u64, [f64; 2])],
    ) -> Result<[f64; 2]> {
        match *self {}
    }
}
