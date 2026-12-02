//! The explicit derivative of the one-body energy of a PAW-LCAO supercell at fixed densities
//! (Bloch-VQE stage 6a, `BLOCH_VQE_PLAN.md` 4.6): the crystal's own force engines contracted with
//! the supercell's densities folded to the mesh.
//!
//! The supercell's one-body energy at a raw-AO density `P` and energy-weighted density `W`,
//! `tr(P h) - tr(W S)`, is `sum_k w_k Re tr[D(k) h(k) - W(k) S(k)]` on the Gamma-centered mesh
//! (`w_k = 1/N`) with the folded densities `D(k) = U [sum_{R,R'} e^{-ik.(R-R')} P_{R,R'}] U^H`
//! in the crystal's (complex-harmonic) rows, `W(k)` the same way: the caller folds them
//! (`molecular::periodic::paw`). `h(k)` is the crystal's bare operator plus the Hartree-Fock
//! one-center operator, `fixed(k) + V_ion + C (sum_a m_a B_a + Delta) C^H`, `m_a = conj(u_ion) +
//! linear` (the fields of zero electron density). Moving a primitive atom moves every image with
//! it, which is what a crystal's derivative is, so the result is `dE_super / dtau` of the
//! collective displacement, per primitive atom.
//!
//! The terms, the electron density entering only linearly:
//! - the matrix terms of [`contract_matrices`] (P1-P5): the overlap against `W`, the kinetic
//!   operator, the ions' local potential and the short-range spheres against `D`, the projections
//!   with `D_ion + sum_a m_a B_a + Delta` against `D` and the augmentation against `W`;
//! - `ion`: `<K rho | d ion>` (`rho` the smooth density of `D`) and `N d e_ion`;
//! - `dense`: `Re (q^+ d u_ion + q d linear)` (`q` the channel moments of `D`);
//! - `constants`: `N d c_ion`.
//!
//! Not here: the electron-electron terms (the hats against `rho`, `q^+ dU q / 2`, the pair
//! densities of the two-body integrals), which are the two-body derivative.
use super::{
    super::{
        gradient::{pulay::contract_matrices, Breakdown, Derivatives, Matrix},
        invalid,
        pairing::{Conjugation, Pairing},
        setup::provider::{Fields, SetupDerivatives},
        solver, Crystal,
    },
    setup::Setup,
};
use mandacaru_math::{fft::Fft3, storage::StoredMatrix, Error, Result, C64};

/// `dE/dtau` per primitive atom of `sum_k w_k Re tr[D(k) h(k) - W(k) S(k)] + N (e_ion + c_ion)`
/// on the crystal `c` of the supercell's mesh (one point per mesh point, one scalar spin
/// channel), `N` the number of points `pairing` lists: `densities[v]` and `weighted[v]` are `D(k)`
/// and `W(k)` in the crystal's rows at the point `v` of the visit list, `onsite` the Hartree-Fock
/// one-center operator (`p x p`). The terms of the [`Breakdown`] that belong to the
/// electron-electron energy are zero.
///
/// The contraction visits the points `pairing` computes, one of each `{k, -k}` and each
/// self-conjugate point, in [`Pairing::computed`] order, with the weights of [`Pairing::weights`]
/// (`2/N` for a point that stands for its pair, `1/N` otherwise). A pair's two points contribute
/// the same to every term, since the operators, derivatives and densities of `-k` are the
/// conjugates of those of `k` through a signed permutation inside each atom's shell, which leaves
/// the real part of a trace and the atom that owns a row or a projector unchanged: the grid
/// density is the same at both points, and the moments of the compensation charge are completed
/// with the conjugate partner ([`Conjugation::completed`]). A pairing of every point (spin-orbit,
/// magnetic and hybrid crystals, and a mesh of self-conjugate points) is the whole-mesh sum.
///
/// A spinor crystal (a spin-orbit dataset) takes the spinor `D(k)` and `W(k)` (`2m x 2m`,
/// spin-major): its provider works in the doubled frame (`I2 x` the scalar operators, the
/// one-center operator doubled here), which contracts the spin-free operators with
/// `D_uu + D_dd`, and adds the spin-orbit projector term (`spin_orbit_rows` / `_columns`).
pub fn one_body_gradient(
    c: &Crystal,
    densities: &[Matrix],
    weighted: &[Matrix],
    onsite: &Matrix,
    pairing: &Pairing,
) -> Result<Breakdown> {
    if c.spins != 1 || c.hubbard.is_some() || c.hybrid.is_some() {
        return Err(Error::Unsupported(
            "the PAW-LCAO supercell's force takes a crystal with one spin channel (scalar or \
             spinor), without DFT+U or exact exchange"
                .into(),
        ));
    }
    let cells = pairing.listed();
    let visited = pairing.computed();
    let nk = visited.len();
    let (m, p) = (c.m, c.p);
    let side = if c.spinor { 2 * m } else { m };
    if densities.len() != nk
        || weighted.len() != nk
        || densities
            .iter()
            .chain(weighted)
            .any(|d| d.shape() != (side, side))
        || onsite.shape() != (p, p)
        || cells != c.points.len()
        || (c.spinor && pairing.is_paired())
    {
        return Err(invalid(
            "the supercell's force takes one density and energy-weighted density per point the \
             pairing computes, of a crystal that lists the pairing's points (m x m, 2m x 2m for \
             a spinor, never paired), and a p x p one-center operator",
        ));
    }
    let ctx = &c.context;
    let weights = pairing.weights();
    let setup = Setup::new(c)?.at_points(&visited)?;
    let cores = setup.cores()?;
    let mut layout = setup.layout(c);
    layout.weights = weights.clone();
    // The densities carry both spins; the bare operator has no exchange-correlation term, so the
    // matrix terms are the four of a semilocal functional.
    layout.degeneracy = 1.;
    layout.request.functional = "lda".into();
    let (so_projectors, so_couplings) = setup.spin_orbit(c)?;
    let mut provider =
        SetupDerivatives::new(ctx, setup.inputs(c, &cores), layout, setup.operators())?;
    if c.spinor {
        provider = provider.with_spin_orbit(&so_projectors, &so_couplings)?;
    }
    let stored = densities
        .iter()
        .map(|d| StoredMatrix::new(ctx, d.clone(), false))
        .collect::<Result<Vec<_>>>()?;
    let n = c.grid.index.points();
    let (rho, q) = if c.spinor {
        solver::density(c, &stored)?
    } else {
        let at: Vec<(usize, f64)> = visited.iter().copied().zip(weights).collect();
        let pairs = pairing
            .is_paired()
            .then(|| Conjugation::of(super::description(c)?))
            .transpose()?;
        solver::density_over(c, &stored, &at, pairs.as_ref())?
    };
    let mut fft = Fft3::new(ctx, c.grid.index.shape())?;
    let mut weights = solver::reciprocal(c, &mut fft, &rho.as_slice()[..n])?;
    let volume = n as f64 * c.grid.index.dv();
    for (w, kernel) in weights.as_mut_slice().iter_mut().zip(c.kernel.as_slice()) {
        *w = w.conj() * (kernel / volume);
    }
    let (potential, moments) = solver::bare_fields(c)?;
    let fields = Fields::new(
        vec![potential.as_slice().to_vec()],
        vec![0.; n],
        weights.as_slice().to_vec(),
        moments.as_slice().to_vec(),
    );
    let extra = [if c.spinor {
        crate::gradient::spinor::doubled(onsite)
    } else {
        onsite.clone()
    }];
    let matrix = contract_matrices(&provider, &fields, Some(&extra), |_, k| {
        (densities[k].clone(), weighted[k].clone())
    })?;
    let atoms = provider.layout().atoms;
    let scale = cells as f64;
    let q = q.as_slice();
    let mut breakdown = Breakdown {
        overlap: matrix.overlap,
        kinetic: matrix.kinetic,
        local: matrix.local,
        short_range: matrix.short_range,
        projection_rows: matrix.rows,
        projection_columns: matrix.columns,
        hats: vec![[0.; 3]; atoms],
        ion: vec![[0.; 3]; atoms],
        dense: vec![[0.; 3]; atoms],
        constants: vec![[0.; 3]; atoms],
        core: vec![[0.; 3]; atoms],
        kinetic_density: vec![[0.; 3]; atoms],
        core_kinetic: vec![[0.; 3]; atoms],
        spin_orbit_rows: matrix.spin_orbit.rows,
        spin_orbit_columns: matrix.spin_orbit.columns,
        exchange_phase: vec![[0.; 3]; atoms],
        exchange_functions: vec![[0.; 3]; atoms],
        exchange_rows: vec![[0.; 3]; atoms],
        exchange_columns: vec![[0.; 3]; atoms],
    };
    for atom in 0..atoms {
        for axis in 0..3 {
            breakdown.ion[atom][axis] = provider.ion_overlap(&fields, atom, axis)?
                + scale * provider.ion_energy(atom, axis)?;
            let dense = provider.dense(atom, axis)?;
            breakdown.dense[atom][axis] = q
                .iter()
                .enumerate()
                .map(|(a, qa)| qa.conj() * dense.uion[a] + qa * dense.linear[a])
                .sum::<C64>()
                .re;
            breakdown.constants[atom][axis] = scale * provider.constant(atom, axis)?;
        }
    }
    Ok(breakdown)
}
