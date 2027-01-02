//! The integrals of an all-electron numerical-orbital basis (`NAO`): the overlap, kinetic and
//! nuclear-attraction matrices and, later, the Hartree, exchange-correlation and two-electron
//! terms come from the atom-centered engine. No uniform grid is built or sampled for them; the
//! grid of the request is kept as the default of the sampled output.
use super::*;
use crate::atom_centered::{Engine, Level};

/// The engine of `basis` in the scalar `S`, shared when `shared` already is one of that scalar.
pub(crate) fn engine_in<S: MolecularReal>(
    ctx: &Context,
    basis: &Basis,
    geometry: &Geometry,
) -> Result<Arc<Engine<S>>> {
    let level = basis
        .atomic_grid
        .ok_or_else(|| invalid("the basis has no atom-centered integration level"))?;
    let levels = geometry
        .numbers()
        .iter()
        .map(|&z| Level::from_options(level, z, &basis.grid_options))
        .collect::<Result<Vec<_>>>()?;
    Ok(Arc::new(
        Engine::<S>::new_oriented(
            ctx,
            basis,
            geometry.numbers(),
            geometry.positions(),
            &levels,
            basis.oriented_grid,
        )?
        .with_charges(geometry.charges()),
    ))
}

/// The scaled-ZORA levels and total-energy correction of a state
/// ([`MolecularIntegrals::scaled_zora`]).
#[derive(Clone, Debug)]
pub struct ScaledZora<R> {
    /// The scaled levels `eps_i / (1 + S_i)`, per spin channel.
    pub energies: Vec<Vec<R>>,
    /// The scalings `S_i`, per spin channel.
    pub scalings: Vec<Vec<R>>,
    /// Added to the unscaled ZORA total energy.
    pub energy_correction: R,
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The integrals of an isolated all-electron `NAO` molecule in the scalar `R`. `grid` is
    /// the default grid of the sampled output; nothing is sampled on it, and `samples` is
    /// dropped.
    pub(super) fn build_atomic(
        ctx: &Context,
        (geometry, grid, basis): (Geometry, SpatialGrid, Basis),
        (kinetic, cholesky): (&str, Option<f64>),
    ) -> Result<Self> {
        if kinetic != "spectral" && kinetic != "fd" {
            return Err(invalid("kinetic must be spectral or fd"));
        }
        let m = basis.orbitals.len();
        let width = std::mem::size_of::<R>();
        let matrices = ctx.reserve(product(&[m, m, width, 12])?)?;
        let engine = engine_in::<R>(ctx, &basis, &geometry)?;
        let half = R::constant(0.5);
        let symmetric = |a: DMatrix<R>| (&a + a.transpose()) * half;
        let (s_raw, t_raw, plain_raw, v_raw) = engine.one_body_matrices();
        let s = symmetric(s_raw);
        let t = symmetric(t_raw);
        let plain = symmetric(plain_raw);
        let v = symmetric(v_raw);
        let buffer = |a: &DMatrix<R>| -> Result<Buffer<R>> {
            let mut out = ctx.allocate::<R>(m * m)?;
            for i in 0..m {
                for j in 0..m {
                    out.as_mut_slice()[i * m + j] = a[(i, j)];
                }
            }
            Ok(out)
        };
        let (overlap, kinetic_matrix, potential) = (buffer(&s)?, buffer(&t)?, buffer(&v)?);
        let (values, vectors) = real_eigen(DMatrix::from_row_slice(m, m, overlap.as_slice()))?;
        let overlap_min = values[0];
        if overlap_min <= R::OVERLAP_FLOOR {
            return Err(invalid(format!(
                "basis is linearly dependent on the atom-centered grid (overlap eigenvalue {:e})",
                overlap_min.widen()
            )));
        }
        let lowdin = &vectors
            * DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
                m,
                values.iter().map(|s| R::ONE / s.root()),
            ))
            * vectors.transpose();
        let h = lowdin.transpose() * (&t + &v) * &lowdin;
        let mut one = ctx.allocate::<R>(m * m)?;
        for a in 0..m {
            for b in 0..m {
                one.as_mut_slice()[a * m + b] = half * (h[(a, b)] + h[(b, a)]);
            }
        }
        let cholesky_tolerance = cholesky.unwrap_or(DEFAULT_CHOLESKY_TOLERANCE_HA);
        if !cholesky_tolerance.is_finite() || cholesky_tolerance <= 0. {
            return Err(invalid("Cholesky tolerance must be finite and positive"));
        }
        let positions = geometry.positions();
        let numbers = geometry.charges();
        let mut nuclear = R::ZERO;
        for a in 0..numbers.len() {
            for b in 0..a {
                let distance = (0..3)
                    .map(|j| (positions[a][j] - positions[b][j]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                if distance < 1e-12 {
                    return Err(invalid("nuclei must not coincide"));
                }
                nuclear += R::constant(numbers[a] * numbers[b] / distance);
            }
        }
        let resolution_ratios = basis
            .orbitals
            .iter()
            .enumerate()
            .map(|(a, o)| plain[(a, a)] / s[(a, a)] / R::constant(o.exact_kinetic()))
            .collect();
        Ok(Self {
            context: ctx.clone(),
            geometry,
            grid: super::quadrature::no_grid()?,
            output: Some(grid),
            basis,
            samples: Arc::new(RealSamples::zeros(ctx, R::precision(), 0)?),
            orthonormal_samples: Arc::new(RealSamples::zeros(ctx, R::precision(), 0)?),
            overlap,
            kinetic: kinetic_matrix,
            potential,
            lowdin,
            one,
            eri: Mutex::new(None),
            cholesky_tolerance,
            fixed_pivots: None,
            fixed_kept: None,
            nuclear,
            kinetic_method: kinetic.into(),
            overlap_min,
            resolution_ratios,
            corrections: None,
            paw_setup: None,
            supercell: None,
            madelung: 0.,
            paw_supercell: None,
            atomic: Some(engine),
            atomic_hubbard: None,
            spin_orbit: Default::default(),
            electric_field: None,
            solvent: None,
            reaction: None,
            _matrices: matrices,
        })
    }

    /// The integrals of an isolated `PAW-NAO` molecule (float64 only): smooth kinetic, local
    /// potential, Hartree, and exchange-correlation run on the atom-centered `Engine`, while
    /// PAW projectors, overlap corrections, compensation leaves, and exact one-center sphere
    /// terms live in `corrections`.
    pub(crate) fn build_atomic_paw(
        ctx: &Context,
        (geometry, grid, basis): (Geometry, SpatialGrid, Basis),
        engine: Arc<Engine<R>>,
        v_grid: DMatrix<R>,
        (kinetic, cholesky): (&str, Option<f64>),
        mut corrections: MolecularCorrections,
        paw_setup: Arc<crate::paw::Setup>,
    ) -> Result<Self> {
        if R::precision() != mandacaru_math::storage::Precision::Float64 {
            return Err(invalid("PAW-NAO is float64 only; float32 is not supported"));
        }
        if kinetic != "spectral" && kinetic != "fd" {
            return Err(invalid("kinetic must be spectral or fd"));
        }
        let m = basis.orbitals.len();
        let width = std::mem::size_of::<R>();
        let matrices = ctx.reserve(product(&[m, m, width, 12])?)?;
        let half = R::constant(0.5);
        let symmetric = |a: DMatrix<R>| (&a + a.transpose()) * half;
        let s_smooth = symmetric(engine.overlap());
        let s = DMatrix::from_fn(m, m, |i, j| {
            s_smooth[(i, j)] + R::constant(corrections.overlap[(i, j)])
        });
        let t = symmetric(engine.kinetic_plain());
        let v_smooth = symmetric(v_grid);
        let v = DMatrix::from_fn(m, m, |i, j| {
            v_smooth[(i, j)] + R::constant(corrections.potential[(i, j)])
        });
        let buffer = |a: &DMatrix<R>| -> Result<Buffer<R>> {
            let mut out = ctx.allocate::<R>(m * m)?;
            for i in 0..m {
                for j in 0..m {
                    out.as_mut_slice()[i * m + j] = a[(i, j)];
                }
            }
            Ok(out)
        };
        let (overlap, kinetic_matrix, potential) = (buffer(&s)?, buffer(&t)?, buffer(&v)?);
        let (values, vectors) = real_eigen(DMatrix::from_row_slice(m, m, overlap.as_slice()))?;
        let overlap_min = values[0];
        if overlap_min <= R::OVERLAP_FLOOR {
            return Err(invalid(format!(
                "PAW-NAO basis is linearly dependent on the atom-centered grid (overlap eigenvalue {:e})",
                overlap_min.widen()
            )));
        }
        let lowdin = &vectors
            * DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
                m,
                values.iter().map(|ev| R::ONE / ev.root()),
            ))
            * vectors.transpose();
        let lowdin_f64 = DMatrix::from_fn(m, m, |i, j| lowdin[(i, j)].widen());
        {
            let pairs = Arc::get_mut(&mut corrections.pairs)
                .ok_or_else(|| invalid("setup Coulomb corrections require unique ownership"))?;
            if let Some(dft) = corrections.dft.as_mut() {
                dft.one = lowdin_f64.transpose() * &dft.one * &lowdin_f64;
                mandacaru_paw::pair_leaves::PairCorrection::congruence(
                    &mut [pairs, &mut dft.pairs],
                    &lowdin_f64,
                );
            } else {
                mandacaru_paw::pair_leaves::PairCorrection::congruence(&mut [pairs], &lowdin_f64);
            }
            if let Some(spheres) = corrections.spheres.as_mut() {
                spheres.set_frame_in(&lowdin_f64);
            }
            if let Some(hubbard) = corrections.hubbard.as_mut() {
                for shell in &mut hubbard.shells {
                    let q_raw = lowdin_f64.transpose() * &shell.q_ao;
                    match hubbard.projector {
                        mandacaru_models::hubbard::Projector::Raw => {
                            shell.q = q_raw;
                            shell.metric = None;
                        }
                        mandacaru_models::hubbard::Projector::Orthonormal => {
                            let gram = q_raw.transpose() * &q_raw;
                            let metric =
                                mandacaru_paw::shell::RealOrthonormalMetric::from_gram(&gram)?;
                            shell.q = &q_raw * &metric.inv_sqrt;
                            shell.metric = Some(metric);
                        }
                    }
                }
            }
        }
        let h = lowdin.transpose() * (&t + &v) * &lowdin;
        let mut one = ctx.allocate::<R>(m * m)?;
        for a in 0..m {
            for b in 0..m {
                one.as_mut_slice()[a * m + b] = half * (h[(a, b)] + h[(b, a)]);
            }
        }
        let cholesky_tolerance = cholesky.unwrap_or(DEFAULT_CHOLESKY_TOLERANCE_HA);
        if !cholesky_tolerance.is_finite() || cholesky_tolerance <= 0. {
            return Err(invalid("Cholesky tolerance must be finite and positive"));
        }
        let positions = geometry.positions();
        let mut nuclear = R::ZERO;
        for a in 0..corrections.charges.len() {
            for b in 0..a {
                let d = (0..3)
                    .map(|j| (positions[a][j] - positions[b][j]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                if d < 1e-12 {
                    return Err(invalid("nuclei must not coincide"));
                }
                nuclear += R::constant(corrections.charges[a] * corrections.charges[b] / d);
            }
        }
        let resolution_ratios = basis
            .orbitals
            .iter()
            .enumerate()
            .map(|(a, o)| t[(a, a)] / s_smooth[(a, a)] / R::constant(o.exact_kinetic()))
            .collect();
        Ok(Self {
            context: ctx.clone(),
            geometry,
            grid: super::quadrature::no_grid()?,
            output: Some(grid),
            basis,
            samples: Arc::new(RealSamples::zeros(ctx, R::precision(), 0)?),
            orthonormal_samples: Arc::new(RealSamples::zeros(ctx, R::precision(), 0)?),
            overlap,
            kinetic: kinetic_matrix,
            potential,
            lowdin,
            one,
            eri: Mutex::new(None),
            cholesky_tolerance,
            fixed_pivots: None,
            fixed_kept: None,
            nuclear,
            kinetic_method: kinetic.into(),
            overlap_min,
            resolution_ratios,
            corrections: Some(Arc::new(corrections)),
            paw_setup: Some(paw_setup),
            supercell: None,
            madelung: 0.,
            paw_supercell: None,
            atomic: Some(engine),
            atomic_hubbard: None,
            spin_orbit: Default::default(),
            electric_field: None,
            solvent: None,
            reaction: None,
            _matrices: matrices,
        })
    }

    /// The scaled-ZORA energy of a converged collinear state: the levels `eps_i / (1 + S_i)` with
    /// `S_i = int k^2 / (4 c^2) |grad psi_i|^2` of the converged orbitals, and the first-order
    /// correction `-sum_i f_i eps_i S_i / (1 + S_i)` of the total energy. No fitted constant. The
    /// forces follow the unscaled ZORA energy. `None` for a nonrelativistic basis.
    pub fn scaled_zora(&self, state: &crate::scf::MeanField<R>) -> Result<Option<ScaledZora<R>>> {
        let Some(engine) = &self.atomic else {
            return Ok(None);
        };
        let Some(w) = engine.zora_scaling() else {
            return Ok(None);
        };
        let restricted = state.method == mandacaru_models::spin::SpinRep::Restricted;
        let channels = if restricted { 1 } else { 2 };
        if !restricted && state.method != mandacaru_models::spin::SpinRep::Unrestricted {
            return Err(invalid(
                "the scaled ZORA correction of a noncollinear state is not implemented",
            ));
        }
        if state.coefficients.len() != channels || state.energies.len() != channels {
            return Err(invalid(
                "SCF state dimensions do not match molecular integrals",
            ));
        }
        let m = self.m();
        let multiplicity = R::constant(if restricted { 2. } else { 1. });
        let mut energies = vec![];
        let mut scalings = vec![];
        let mut correction = R::ZERO;
        for s in 0..channels {
            let c = &self.lowdin * state.coefficients[s].map(|c| c.re);
            let mut shifted = Vec::with_capacity(m);
            let mut scaling = Vec::with_capacity(m);
            for i in 0..m {
                let column = c.column(i);
                let x = (&w * column).dot(&column);
                let e = state.energies[s][i];
                shifted.push(e / (R::ONE + x));
                scaling.push(x);
                correction -= multiplicity * state.occupations[s][i] * e * x / (R::ONE + x);
            }
            energies.push(shifted);
            scalings.push(scaling);
        }
        Ok(Some(ScaledZora {
            energies,
            scalings,
            energy_correction: correction,
        }))
    }

    /// The engine of these integrals in the scalar `S`: shared for the scalar of the integrals,
    /// built again for the other.
    pub(super) fn atomic_in<S: MolecularReal>(&self) -> Result<Option<Arc<Engine<S>>>> {
        let Some(engine) = &self.atomic else {
            return Ok(None);
        };
        let shared: Arc<dyn std::any::Any + Send + Sync> = engine.clone();
        match shared.downcast::<Engine<S>>() {
            Ok(same) => Ok(Some(same)),
            Err(_) => Ok(Some(engine_in::<S>(
                &self.context,
                &self.basis,
                &self.geometry,
            )?)),
        }
    }
}
