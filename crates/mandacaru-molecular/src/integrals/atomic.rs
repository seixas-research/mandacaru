//! The integrals of an all-electron numerical-orbital basis (`NAO-AE`): the overlap, kinetic and
//! nuclear-attraction matrices and, later, the Hartree, exchange-correlation and two-electron
//! terms come from the atom-centered engine, not from the uniform grid. The uniform grid stays
//! for what it can show (orbital and density samples for volumetric output).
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
        .map(|&z| Level::preset(level, z))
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
    /// The integrals of an isolated all-electron `NAO-AE` molecule in the scalar `R`, with
    /// `samples` the orbital samples on the uniform grid (kept for volumetric output only).
    pub(super) fn build_atomic(
        ctx: &Context,
        (geometry, grid, basis): (Geometry, SpatialGrid, Basis),
        samples: RealSamples,
        (kinetic, cholesky): (&str, Option<f64>),
    ) -> Result<Self> {
        if kinetic != "spectral" && kinetic != "fd" {
            return Err(invalid("kinetic must be spectral or fd"));
        }
        let m = basis.orbitals.len();
        let g = grid.index.points();
        if samples.len() != product(&[m, g])? {
            return Err(invalid("orbital samples must match the basis and grid"));
        }
        let stored = R::view(&samples).ok_or_else(|| {
            invalid("the orbital samples are not stored in the calculation's scalar")
        })?;
        let width = std::mem::size_of::<R>();
        let matrices = ctx.reserve(product(&[m, m, width, 12])?)?;
        let engine = engine_in::<R>(ctx, &basis, &geometry)?;
        let half = R::constant(0.5);
        let symmetric = |a: DMatrix<R>| (&a + a.transpose()) * half;
        let s = symmetric(engine.overlap());
        let t = symmetric(engine.kinetic());
        let plain = if engine.kernel.is_empty() {
            t.clone()
        } else {
            symmetric(engine.kinetic_plain())
        };
        let v = symmetric(engine.nuclear_attraction());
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
        // The orthonormal rows of the uniform-grid samples, by blocks of points.
        let mut orthonormal_samples = RealSamples::zeros(ctx, R::precision(), product(&[m, g])?)?;
        {
            let rows = R::view_mut(&mut orthonormal_samples).ok_or_else(|| {
                invalid("the orthonormal samples are not stored in the calculation's scalar")
            })?;
            let stride = POINT_BLOCK.min(g);
            for start in (0..g).step_by(stride) {
                let count = stride.min(g - start);
                let mut raw = DMatrix::<R>::zeros(count, m);
                for a in 0..m {
                    for k in 0..count {
                        raw[(k, a)] = stored[a * g + start + k];
                    }
                }
                let block = mandacaru_math::gemm::real_product(&raw, &lowdin);
                for p in 0..m {
                    for k in 0..count {
                        rows[p * g + start + k] = block[(k, p)];
                    }
                }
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
            grid,
            basis,
            samples: Arc::new(samples),
            orthonormal_samples: Arc::new(orthonormal_samples),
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
