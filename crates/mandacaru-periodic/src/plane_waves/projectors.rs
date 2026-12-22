//! The projections of the plane waves on the PAW projectors,
//! `P[G, (a, i, l, m)] = <chi_G | p_(a,i,l,m)>`.
//!
//! With the plane wave `chi_G(r) = exp(i q . r) / sqrt(Omega)`, `q = k + G`, and the projector
//! `p(r) = R_i(|r - R_a|) Y_lm(r^ - R_a)` (complex harmonics with the Condon-Shortley phase, the
//! crystal's own), the Rayleigh expansion gives
//!
//! ```text
//! <chi_G | p> = (1 / sqrt(Omega)) (-i)^l beta_{l,i}(|q|) Y_lm(q^) exp(-i q . R_a),
//! beta_{l,i}(q) = 4 pi int R_i(r) j_l(q r) r^2 dr,
//! ```
//!
//! `beta` being the reciprocal table of the record. The columns follow the setup's projector
//! list, so the crystal's `dS`, `D_ion` and multipole blocks apply unchanged.

use super::basis::Basis;
use crate::{invalid, real::PeriodicReal, setup::PeriodicSetup};
use mandacaru_math::{Context, Real, Result};
use mandacaru_paw::{
    multipole::harmonic,
    reciprocal_tables::{RadialTable, SpeciesTables, TableOptions, TABLE_TOP},
};
use nalgebra::DMatrix;
use num_complex::{Complex, Complex64};
use std::{collections::HashMap, f64::consts::PI};

/// The reciprocal tables of the species of `setup`, built to carry every wave vector of `basis`
/// and of the density grid (the short-range potential is formed on it).
pub fn species_tables<R: PeriodicReal>(
    ctx: &Context,
    setup: &PeriodicSetup,
    basis: &Basis<R>,
) -> Result<Vec<SpeciesTables>> {
    species_tables_in(ctx, setup, basis, !setup.dual)
}

/// [`species_tables`] of the raw projectors of the datasets (`raw`) or of their dual ones.
pub fn species_tables_in<R: PeriodicReal>(
    ctx: &Context,
    setup: &PeriodicSetup,
    basis: &Basis<R>,
    raw: bool,
) -> Result<Vec<SpeciesTables>> {
    let mut longest: f64 = 0.;
    for k in 0..basis.len() {
        let waves = basis.sphere(k).norm_squared::<f64>(ctx)?;
        longest = waves
            .as_slice()
            .iter()
            .fold(longest, |a, &w| a.max(w.sqrt()));
    }
    let inverse = setup
        .lattice
        .try_inverse()
        .ok_or_else(|| invalid("singular crystal lattice matrix"))?;
    let reciprocal = 2. * PI * inverse.transpose();
    let shape = setup.grid.index.shape();
    let corner: f64 = (0..3)
        .map(|axis| reciprocal.column(axis).norm() * shape[axis] as f64 / 2.)
        .sum();
    let options = TableOptions {
        top: TABLE_TOP.max(1.02 * longest).max(1.02 * corner),
        ..TableOptions::default()
    };
    setup
        .datasets
        .iter()
        .map(|dataset| {
            // The reference atom's one-center terms of the species in the scalar of the run.
            let species = R::species(ctx, dataset, raw)?;
            SpeciesTables::new(ctx, &species, setup.sigma, &options)
        })
        .collect()
}

/// The reciprocal table of every projector column of `setup`, in the setup's column order.
pub(super) fn column_tables<'a>(
    setup: &PeriodicSetup,
    tables: &'a [SpeciesTables],
) -> Result<Vec<&'a RadialTable>> {
    setup
        .projectors
        .iter()
        .map(|projector| {
            let species = setup.atoms_species[projector.atom];
            tables[species]
                .projectors
                .iter()
                .find(|t| t.l == projector.l && t.index == projector.index)
                .ok_or_else(|| invalid("a projector has no reciprocal table"))
        })
        .collect()
}

/// The reciprocal table of every spin-orbit projector of `setup` (the j-resolved union list), in
/// the list's order.
pub(super) fn spin_orbit_tables<'a>(
    setup: &PeriodicSetup,
    tables: &'a [SpeciesTables],
) -> Result<Vec<&'a RadialTable>> {
    setup
        .spin_orbit_projectors
        .iter()
        .map(|projector| {
            let species = setup.atoms_species[projector.atom];
            tables[species]
                .spin_orbit
                .iter()
                .find(|t| t.l == projector.l && t.index == projector.index)
                .ok_or_else(|| invalid("a spin-orbit projector has no reciprocal table"))
        })
        .collect()
}

/// `P` of every k-point, `n_G x p` each.
pub struct Projections<R: Real> {
    matrices: Vec<DMatrix<Complex<R>>>,
}

impl<R: PeriodicReal> Projections<R> {
    /// The projections on the dual projectors of the datasets, `<chi_G | p_dual>`: the
    /// projections a float32 run in a raw projector basis forms its sphere density from
    /// ([`crate::sphere_hartree::SphereHartree::working`]), rounded once from the file's dual
    /// radial tables.
    pub fn dual(ctx: &Context, setup: &PeriodicSetup, basis: &Basis<R>) -> Result<Self> {
        let tables = species_tables_in(ctx, setup, basis, false)?;
        let columns = column_tables(setup, &tables)?;
        Self::on(ctx, setup, basis, &setup.projectors, &columns)
    }
}

impl<R: Real> Projections<R> {
    /// The projections of the plane waves of `basis` on the projectors of `setup`, rounded once
    /// from `f64` to `R`.
    pub fn new(
        ctx: &Context,
        setup: &PeriodicSetup,
        basis: &Basis<R>,
        tables: &[SpeciesTables],
    ) -> Result<Self> {
        let columns = column_tables(setup, tables)?;
        Self::on(ctx, setup, basis, &setup.projectors, &columns)
    }

    /// The projections on the spin-orbit projectors of `setup` (the j-resolved union list of a
    /// fully relativistic dataset): `n_G x c` per k-point, `c` the length of that list.
    pub fn spin_orbit(
        ctx: &Context,
        setup: &PeriodicSetup,
        basis: &Basis<R>,
        tables: &[SpeciesTables],
    ) -> Result<Self> {
        let columns = spin_orbit_tables(setup, tables)?;
        Self::on(ctx, setup, basis, &setup.spin_orbit_projectors, &columns)
    }

    /// The projections on `projectors`, the table of column `c` being `columns[c]`.
    fn on(
        ctx: &Context,
        setup: &PeriodicSetup,
        basis: &Basis<R>,
        projectors: &[crate::setup::spheres::Projector],
        columns: &[&RadialTable],
    ) -> Result<Self> {
        let volume = setup.lattice.determinant().abs();
        let scale = 1. / volume.sqrt();
        let p = projectors.len();
        let mut matrices = Vec::with_capacity(basis.len());
        for k in 0..basis.len() {
            let sphere = basis.sphere(k);
            let waves = sphere.cartesian::<f64>(ctx)?;
            let waves: Vec<[f64; 3]> = waves
                .as_slice()
                .chunks_exact(3)
                .map(|w| [w[0], w[1], w[2]])
                .collect();
            let lengths: Vec<f64> = waves
                .iter()
                .map(|w| (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt())
                .collect();
            let mut harmonics: HashMap<(usize, i32), Vec<Complex64>> = HashMap::new();
            let mut matrix = DMatrix::from_element(waves.len(), p, Complex::new(R::ZERO, R::ZERO));
            for (column, projector) in projectors.iter().enumerate() {
                let (l, m) = (projector.l, projector.m);
                let ylm = harmonics.entry((l, m)).or_insert_with(|| {
                    waves
                        .iter()
                        .zip(&lengths)
                        .map(|(w, &length)| {
                            let direction = if length > 1e-12 {
                                [w[0] / length, w[1] / length, w[2] / length]
                            } else {
                                [0., 0., 1.]
                            };
                            harmonic(l, m, direction, false)
                        })
                        .collect()
                });
                let phase_l = Complex64::new(0., -1.).powi(l as i32);
                let table = &columns[column].table;
                let center = projector.center;
                for (g, (w, &length)) in waves.iter().zip(&lengths).enumerate() {
                    let beta = table.at(length)?;
                    let angle = -(w[0] * center[0] + w[1] * center[1] + w[2] * center[2]);
                    let value = Complex64::from_polar(scale * beta, angle) * phase_l * ylm[g];
                    matrix[(g, column)] =
                        Complex::new(R::constant(value.re), R::constant(value.im));
                }
            }
            matrices.push(matrix);
        }
        Ok(Self { matrices })
    }

    /// `P` of k-point `k`.
    pub fn matrix(&self, k: usize) -> &DMatrix<Complex<R>> {
        &self.matrices[k]
    }

    /// The bytes the matrices of `count` plane waves per point and `p` projectors hold.
    pub fn bytes(counts: &[usize], p: usize) -> usize {
        counts
            .iter()
            .map(|&n| {
                n.saturating_mul(p)
                    .saturating_mul(std::mem::size_of::<Complex<R>>())
            })
            .fold(0usize, usize::saturating_add)
    }
}
