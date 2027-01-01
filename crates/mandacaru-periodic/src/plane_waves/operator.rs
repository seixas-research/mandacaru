//! `H` and `S` of one k-point as a [`HermitianPair`] for the block eigensolver: the kinetic
//! diagonal, the local potential through the FFT box, and the projector terms as two matrix
//! products.
//!
//! Local term. A block of coefficients `c` is scattered into the FFT box; the backward transform
//! (which carries `1 / N`) gives `u / N` with `u(r_j) = sum_G c_G exp(i G . r_j)`; multiplied by
//! `v(r_j)` and transformed forward (unnormalized) it is `N` times the coefficients of `v u / N`,
//! that is `(v c)_G`: no factor of `N` is left over (the periodic part of the wave is what the
//! grid sees, the factor `exp(i k . r)` cancels in the product).

use mandacaru_math::{
    block_eigen::HermitianPair, fft::Fft3, gemm::complex_matmul, wave_sphere::WaveSphere, Buffer,
    Context, Real, Result,
};
use nalgebra::DMatrix;
use num_complex::Complex;

/// How many bands one pass of the local term transforms together.
const CHUNK: usize = 4;

/// The Hamiltonian and overlap of one k-point.
pub struct KOperator<'a, R: Real> {
    sphere: &'a WaveSphere,
    kinetic: &'a [R],
    projections: &'a DMatrix<Complex<R>>,
    /// `D_ion + sum_a w_a B_a` (`p x p`).
    coupling: &'a DMatrix<Complex<R>>,
    /// The overlap operator `dS` of the projector space (`p x p`).
    overlap: &'a DMatrix<Complex<R>>,
    /// The local potential on the grid (Hartree), real.
    potential: &'a [R],
    /// A meta-GGA's `v_tau` on the grid and the `k + G` of the vectors: the term `-1/2 div (v_tau
    /// grad psi)`.
    kinetic_potential: Option<(&'a [R], &'a [R])>,
    /// The compressed exact exchange of a hybrid, `sqrt(fraction) xi` (`n_G x bands`): `H` takes
    /// `-xi xi^+`.
    exchange: Option<&'a DMatrix<Complex<R>>>,
    /// The exact one-center terms of a float32 run in a raw projector basis, applied in the dual
    /// layout: the dual projections `P_d` (`n_G x p`) and the dual-layout operator `O_d`
    /// (`p x p`), `H` takes `P_d O_d P_d^H` ([`crate::sphere_hartree::SphereHartree::working`]).
    dual_sphere: Option<(&'a DMatrix<Complex<R>>, &'a DMatrix<Complex<R>>)>,
    fft: &'a mut Fft3<R>,
    boxes: Buffer<Complex<R>>,
    /// Preallocated scratch buffer for gathering chunked bands from the FFT box in `local`.
    gathered: Vec<Complex<R>>,
    /// The mean kinetic energy scale of the preconditioner is set from each residual.
    applications: usize,
}

impl<'a, R: Real> KOperator<'a, R> {
    /// The operator of the k-point whose plane waves are `sphere` (`kinetic` their `|k + G|^2/2`,
    /// `projections` the `n_G x p` matrix `P`). The FFT box of `fft` must be the sphere's.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &Context,
        sphere: &'a WaveSphere,
        kinetic: &'a [R],
        projections: &'a DMatrix<Complex<R>>,
        coupling: &'a DMatrix<Complex<R>>,
        overlap: &'a DMatrix<Complex<R>>,
        potential: &'a [R],
        fft: &'a mut Fft3<R>,
    ) -> Result<Self> {
        let boxes = ctx.allocate::<Complex<R>>(CHUNK * sphere.box_len())?;
        let gathered = vec![Complex::new(R::ZERO, R::ZERO); CHUNK * sphere.len()];
        Ok(Self {
            sphere,
            kinetic,
            projections,
            coupling,
            overlap,
            potential,
            kinetic_potential: None,
            exchange: None,
            dual_sphere: None,
            fft,
            boxes,
            gathered,
            applications: 0,
        })
    }

    /// The operator with the meta-GGA term `-1/2 div (v_tau grad)`: `v_tau` on the grid and
    /// `k + G` of the vectors (three numbers each).
    pub fn with_kinetic_potential(mut self, v_tau: &'a [R], momenta: &'a [R]) -> Self {
        self.kinetic_potential = Some((v_tau, momenta));
        self
    }

    /// The operator with the compressed exchange `-xi xi^+` of a hybrid functional.
    pub fn with_exchange(mut self, xi: &'a DMatrix<Complex<R>>) -> Self {
        self.exchange = Some(xi);
        self
    }

    /// The operator with the sphere terms applied through the dual projections `dual` with the
    /// dual-layout operator `operator`: the term the raw layout loses `cond(V)^2 eps` of.
    pub fn with_sphere(
        mut self,
        dual: &'a DMatrix<Complex<R>>,
        operator: &'a DMatrix<Complex<R>>,
    ) -> Self {
        self.dual_sphere = Some((dual, operator));
        self
    }

    /// The number of `H` applications of one band each so far.
    pub fn applications(&self) -> usize {
        self.applications
    }

    /// `out += v x` for the bands of `x`, band chunks through the box.
    fn local(&mut self, x: &DMatrix<Complex<R>>, out: &mut DMatrix<Complex<R>>) -> Result<()> {
        let support = self.sphere.support();
        let (n, bands) = x.shape();
        let volume = self.sphere.box_len();
        let mut start = 0;
        while start < bands {
            let count = CHUNK.min(bands - start);
            let source = &x.as_slice()[start * n..(start + count) * n];
            let boxes = &mut self.boxes.as_mut_slice()[..count * volume];
            self.sphere.scatter(count, source, boxes)?;
            for one in boxes.chunks_exact_mut(volume) {
                self.fft.transform_sphere(one, true, support)?;
                for (value, &v) in one.iter_mut().zip(self.potential) {
                    *value = value.scale(v);
                }
                self.fft.transform_sphere(one, false, support)?;
            }
            let gathered = &mut self.gathered[..count * n];
            self.sphere.gather(count, boxes, gathered)?;
            for (to, from) in out.as_mut_slice()[start * n..(start + count) * n]
                .iter_mut()
                .zip(gathered.iter())
            {
                *to += *from;
            }
            start += count;
        }
        Ok(())
    }
}

impl<R: Real> KOperator<'_, R> {
    /// `out += -1/2 sum_a i q_a [v_tau (i q_a x)]`: the gradient of every band along each axis
    /// through the box, multiplied by `v_tau`, transformed back, and contracted with `i q_a`
    /// (the divergence), so that `<x| T_tau |x> = 1/2 int v_tau |grad x|^2`.
    fn kinetic_term(
        &mut self,
        x: &DMatrix<Complex<R>>,
        out: &mut DMatrix<Complex<R>>,
    ) -> Result<()> {
        let Some((v_tau, momenta)) = self.kinetic_potential else {
            return Ok(());
        };
        let (n, bands) = x.shape();
        let volume = self.sphere.box_len();
        let half = R::constant(0.5);
        let mut source = vec![Complex::new(R::ZERO, R::ZERO); CHUNK * n];
        let mut gathered = vec![Complex::new(R::ZERO, R::ZERO); CHUNK * n];
        let mut start = 0;
        while start < bands {
            let count = CHUNK.min(bands - start);
            for axis in 0..3 {
                for (band, column) in source.chunks_exact_mut(n).take(count).enumerate() {
                    let c = &x.as_slice()[(start + band) * n..(start + band + 1) * n];
                    for ((to, from), q) in column.iter_mut().zip(c).zip(momenta.chunks_exact(3)) {
                        *to = Complex::new(-q[axis] * from.im, q[axis] * from.re);
                    }
                }
                let boxes = &mut self.boxes.as_mut_slice()[..count * volume];
                self.sphere.scatter(count, &source[..count * n], boxes)?;
                for one in boxes.chunks_exact_mut(volume) {
                    self.fft.transform(one, true)?;
                    for (value, &v) in one.iter_mut().zip(v_tau) {
                        *value = value.scale(v);
                    }
                    self.fft.transform(one, false)?;
                }
                self.sphere
                    .gather(count, boxes, &mut gathered[..count * n])?;
                for (band, column) in gathered.chunks_exact(n).take(count).enumerate() {
                    let target =
                        &mut out.as_mut_slice()[(start + band) * n..(start + band + 1) * n];
                    for ((to, from), q) in
                        target.iter_mut().zip(column).zip(momenta.chunks_exact(3))
                    {
                        // -1/2 i q_axis F
                        *to += Complex::new(half * q[axis] * from.im, -half * q[axis] * from.re);
                    }
                }
            }
            start += count;
        }
        Ok(())
    }
}

impl<R: Real> HermitianPair<R> for KOperator<'_, R> {
    fn dimension(&self) -> usize {
        self.sphere.len()
    }

    fn apply_h(&mut self, x: &DMatrix<Complex<R>>, out: &mut DMatrix<Complex<R>>) -> Result<()> {
        let n = x.nrows();
        self.applications += x.ncols();
        // The projector terms first, then the kinetic diagonal and the local term added.
        let bands = x.ncols();
        let p = self.projections.ncols();
        let projected = complex_matmul(true, self.projections, 0..p, x, 0..bands)?;
        *out = complex_matmul(
            false,
            self.projections,
            0..p,
            &(self.coupling * projected),
            0..bands,
        )?;
        for (mut column, source) in out.column_iter_mut().zip(x.column_iter()) {
            for (g, (to, from)) in column.iter_mut().zip(source.iter()).enumerate().take(n) {
                *to += from.scale(self.kinetic[g]);
            }
        }
        if let Some((dual, operator)) = self.dual_sphere {
            let q = dual.ncols();
            let projected = complex_matmul(true, dual, 0..q, x, 0..bands)?;
            *out += complex_matmul(false, dual, 0..q, &(operator * projected), 0..bands)?;
        }
        self.local(x, out)?;
        self.kinetic_term(x, out)?;
        if let Some(xi) = self.exchange {
            let (kept, bands) = (xi.ncols(), x.ncols());
            let overlaps = complex_matmul(true, xi, 0..kept, x, 0..bands)?;
            *out -= complex_matmul(false, xi, 0..kept, &overlaps, 0..bands)?;
        }
        Ok(())
    }

    fn apply_s(&mut self, x: &DMatrix<Complex<R>>, out: &mut DMatrix<Complex<R>>) -> Result<()> {
        let bands = x.ncols();
        let p = self.projections.ncols();
        let projected = complex_matmul(true, self.projections, 0..p, x, 0..bands)?;
        *out = x + complex_matmul(
            false,
            self.projections,
            0..p,
            &(self.overlap * projected),
            0..bands,
        )?;
        Ok(())
    }

    /// The Teter-Payne-Allan smoothed inverse kinetic energy: `K(x) = (27 + 18 x + 12 x^2 +
    /// 8 x^3) / (27 + 18 x + 12 x^2 + 8 x^3 + 16 x^4)` with `x = T_G / (1.5 T_ref)` and `T_ref`
    /// the kinetic energy of the residual itself, which is an inverse `1 / T` at high `T_G`
    /// and flat below `T_ref`.
    fn precondition(&self, residual: &[Complex<R>], _value: R, out: &mut [Complex<R>]) {
        let (mut weight, mut energy) = (R::ZERO, R::ZERO);
        for (r, &t) in residual.iter().zip(self.kinetic) {
            let norm = r.norm_sqr();
            weight += norm;
            energy += norm * t;
        }
        let floor = R::constant(1e-3);
        let reference = if weight > R::ZERO {
            let mean = energy / weight;
            if mean > floor {
                mean
            } else {
                floor
            }
        } else {
            R::ONE
        };
        let scale = R::constant(1.5) * reference;
        for ((o, r), &t) in out.iter_mut().zip(residual).zip(self.kinetic) {
            let x = t / scale;
            let (x2, x3) = (x * x, x * x * x);
            let numerator = R::constant(27.)
                + R::constant(18.) * x
                + R::constant(12.) * x2
                + R::constant(8.) * x3;
            let k = numerator / (numerator + R::constant(16.) * x3 * x);
            *o = r.scale(k / scale);
        }
    }
}
