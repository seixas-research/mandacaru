//! Position integrals `<a| r - O |b>` and gradient integrals `<a| grad |b>` of the molecular basis
//! in its orthonormal frame.
//!
//! The smooth part is a quadrature over the grid of the orthonormal samples. On PAW-LCAO the
//! one-center part (`molecular::paw::Setup::position_blocks`) is added through the projections,
//! so the integrals are those of the all-electron pair densities. Because the orthonormal frame is
//! orthonormal in the same metric (grid overlap plus the one-center `q`), moving the origin by
//! `c` changes every matrix by exactly `c` times the identity: a transition moment between
//! orthogonal states does not depend on the origin.
//!
//! Atomic units (Bohr).
use super::real::MolecularReal;
use super::{invalid, MolecularIntegrals};
use mandacaru_math::{product, storage::SampleBlocks, Result};
use nalgebra::DMatrix;

/// The three position matrices about `origin` (Bohr), symmetric, in the orthonormal frame.
pub fn position_integrals<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    origin: [f64; 3],
) -> Result<[DMatrix<R>; 3]> {
    if origin.iter().any(|v| !v.is_finite()) {
        return Err(invalid("the dipole origin must be finite"));
    }
    if integrals.grid.periodic {
        return Err(invalid(
            "position integrals are defined for an isolated molecule, not a periodic grid",
        ));
    }
    if let Some(engine) = integrals.atomic.as_ref() {
        // The atom-centered basis integrates its smooth positions on its own points; on PAW-NAO
        // the one-center dipole blocks are added through the projections, matching PAW-LCAO.
        let lowdin = &integrals.lowdin;
        let mut out: [DMatrix<R>; 3] = std::array::from_fn(|axis| {
            let field: Vec<R> = engine
                .grid
                .points
                .iter()
                .map(|p| R::constant(p[axis] - origin[axis]))
                .collect();
            lowdin.transpose() * engine.matrix_of(&field) * lowdin
        });
        if let Some(raw) = one_center_positions(integrals, origin)? {
            for (sum, raw) in out.iter_mut().zip(raw) {
                let frame = lowdin.transpose() * raw * lowdin;
                *sum += (&frame + frame.transpose()) * R::constant(0.5);
            }
        }
        return Ok(out);
    }
    let ctx = &integrals.context;
    let m = integrals.m();
    let n = integrals.grid.index.points();
    let dv = R::constant(integrals.grid.index.dv());
    let _work = ctx.reserve(product(&[m, m, 8, 6])?)?;
    let mut blocks = SampleBlocks::<R>::new_in(ctx, &integrals.orthonormal_samples, m, n)?;
    let stride = blocks.stride();
    let mut out = [
        DMatrix::<R>::zeros(m, m),
        DMatrix::<R>::zeros(m, m),
        DMatrix::<R>::zeros(m, m),
    ];
    for start in (0..n).step_by(stride) {
        let count = blocks.load(start)?;
        let samples = nalgebra::DMatrixView::from_slice_with_strides_generic(
            blocks.values(),
            nalgebra::Dyn(count),
            nalgebra::Dyn(m),
            nalgebra::Const::<1>,
            nalgebra::Dyn(stride),
        );
        for (axis, sum) in out.iter_mut().enumerate() {
            let weighted = DMatrix::from_fn(count, m, |i, a| {
                samples[(i, a)] * R::constant(integrals.grid.point(start + i)[axis] - origin[axis])
            });
            *sum += samples.transpose() * weighted;
        }
    }
    let half_dv = R::constant(0.5) * dv;
    for sum in &mut out {
        *sum = (&*sum + sum.transpose()) * half_dv;
    }
    if let Some(raw) = one_center_positions(integrals, origin)? {
        for (sum, raw) in out.iter_mut().zip(raw) {
            let frame = integrals.lowdin.transpose() * raw * &integrals.lowdin;
            *sum += (&frame + frame.transpose()) * R::constant(0.5);
        }
    }
    Ok(out)
}

/// The PAW one-center part of the position integrals about `origin` (Bohr) over the raw atomic
/// basis, `sum_A P^A ((R_A - O) Delta^(0) + Delta^(1)) P^A^T` per axis (`None` off PAW-LCAO): the
/// charge and dipole of an atomic-basis pair density that its smooth field leaves out. The
/// dataset's blocks are `f64` tables: each local block is formed in `f64` and rounded once to
/// `R`, with the projections, and the products run in `R`.
pub fn one_center_positions<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    origin: [f64; 3],
) -> Result<Option<[DMatrix<R>; 3]>> {
    let Some(setup) = integrals.paw_setup.as_ref() else {
        return Ok(None);
    };
    let m = integrals.m();
    let projections = integrals
        .corrections
        .as_ref()
        .and_then(|c| c.projections.as_ref())
        .ok_or_else(|| invalid("PAW position integrals need the atoms' projections"))?;
    let atoms = setup.position_blocks();
    if atoms.len() != projections.len() || atoms.len() != integrals.geometry.positions().len() {
        return Err(invalid("PAW projections and atoms disagree"));
    }
    let mut out = [
        DMatrix::<R>::zeros(m, m),
        DMatrix::<R>::zeros(m, m),
        DMatrix::<R>::zeros(m, m),
    ];
    for (axis, raw) in out.iter_mut().enumerate() {
        for ((blocks, c), position) in atoms
            .iter()
            .zip(projections)
            .zip(integrals.geometry.positions())
        {
            if c.nrows() != m || c.ncols() != blocks.overlap.nrows() {
                return Err(invalid("PAW projections and one-center blocks disagree"));
            }
            let local = (&blocks.overlap * (position[axis] - origin[axis]) + &blocks.dipole[axis])
                .map(R::constant);
            let c = c.map(R::constant);
            *raw += &c * local * c.transpose();
        }
    }
    Ok(Some(out))
}

/// The gradient integrals `<a| d/dx_k |b>` (Bohr^-1) in the orthonormal frame: the grid part with
/// the molecular derivative stencil of the SCF (skew-adjoint, so exactly antisymmetric) and, on
/// PAW-LCAO, the one-center part (`molecular::paw::Setup::gradient_blocks`) through the
/// projections. These are the matrix elements of the velocity form of a transition moment.
pub fn gradient_integrals<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
) -> Result<[DMatrix<R>; 3]> {
    if integrals.grid.periodic {
        return Err(invalid(
            "gradient integrals are defined for an isolated molecule, not a periodic grid",
        ));
    }
    if let Some(engine) = integrals.atomic.as_ref() {
        // `int phi_a d phi_b` on the atom-centered points, antisymmetrized (the operator is),
        // plus the PAW one-center gradient blocks on PAW-NAO.
        let m = integrals.m();
        let ones = vec![R::ONE; engine.grid.len()];
        let zeros = vec![R::ZERO; engine.grid.len()];
        let weighted = |axis: usize| -> DMatrix<R> {
            let cur_axes: [&[R]; 3] = std::array::from_fn(|a| {
                if a == axis {
                    ones.as_slice()
                } else {
                    zeros.as_slice()
                }
            });
            let (_, mut mats) = engine.accumulate_weighted_matrices(
                None,
                &engine.grid.weight,
                &[],
                &[],
                &[],
                &[Some(cur_axes)],
            );
            mats.pop().expect("gradient axis") * R::constant(0.5)
        };
        let mut out: [DMatrix<R>; 3] = std::array::from_fn(|axis| {
            integrals.lowdin.transpose() * weighted(axis) * &integrals.lowdin
        });
        if let Some(setup) = integrals.paw_setup.as_ref() {
            let projections = integrals
                .corrections
                .as_ref()
                .and_then(|c| c.projections.as_ref())
                .ok_or_else(|| invalid("PAW gradient integrals need the atoms' projections"))?;
            let atoms = setup.gradient_blocks(&integrals.context)?;
            if atoms.len() != projections.len() {
                return Err(invalid("PAW projections and atoms disagree"));
            }
            for axis in 0..3 {
                let mut raw = DMatrix::<R>::zeros(m, m);
                for (blocks, c) in atoms.iter().zip(projections) {
                    if c.ncols() != blocks[axis].nrows() {
                        return Err(invalid("PAW projections and one-center blocks disagree"));
                    }
                    let c = c.map(R::constant);
                    raw += &c * blocks[axis].map(R::constant) * c.transpose();
                }
                out[axis] += integrals.lowdin.transpose() * raw * &integrals.lowdin;
            }
        }
        return Ok(out);
    }
    let ctx = &integrals.context;
    let m = integrals.m();
    let n = integrals.grid.index.points();
    let dv = R::constant(integrals.grid.index.dv());
    let gradients = super::dft::orbital_gradients(integrals)?;
    let mut values = SampleBlocks::<R>::new_in(ctx, &integrals.orthonormal_samples, m, n)?;
    let mut slopes = SampleBlocks::<R>::new_in(ctx, &gradients, 3 * m, n)?;
    let stride = values.stride();
    let mut out = [
        DMatrix::<R>::zeros(m, m),
        DMatrix::<R>::zeros(m, m),
        DMatrix::<R>::zeros(m, m),
    ];
    for start in (0..n).step_by(stride) {
        let count = values.load(start)?;
        slopes.load(start)?;
        let view = |data: &[R], offset: usize| {
            nalgebra::DMatrixView::from_slice_with_strides_generic(
                &data[offset..],
                nalgebra::Dyn(count),
                nalgebra::Dyn(m),
                nalgebra::Const::<1>,
                nalgebra::Dyn(stride),
            )
            .into_owned()
        };
        let phi = view(values.values(), 0);
        for (axis, sum) in out.iter_mut().enumerate() {
            let slope = view(slopes.values(), axis * m * stride);
            *sum += phi.transpose() * slope;
        }
    }
    for sum in &mut out {
        *sum *= dv;
    }
    if let Some(setup) = integrals.paw_setup.as_ref() {
        let projections = integrals
            .corrections
            .as_ref()
            .and_then(|c| c.projections.as_ref())
            .ok_or_else(|| invalid("PAW gradient integrals need the atoms' projections"))?;
        let atoms = setup.gradient_blocks(ctx)?;
        if atoms.len() != projections.len() {
            return Err(invalid("PAW projections and atoms disagree"));
        }
        for axis in 0..3 {
            let mut raw = DMatrix::<R>::zeros(m, m);
            for (blocks, c) in atoms.iter().zip(projections) {
                if c.ncols() != blocks[axis].nrows() {
                    return Err(invalid("PAW projections and one-center blocks disagree"));
                }
                let c = c.map(R::constant);
                raw += &c * blocks[axis].map(R::constant) * c.transpose();
            }
            out[axis] += integrals.lowdin.transpose() * raw * &integrals.lowdin;
        }
    }
    Ok(out)
}

/// The electric dipole moment `sum_A Z_A (R_A - O) - sum_s g tr(D_s X(O))` (Bohr times the
/// elementary charge) of the molecular state with the orthonormal-frame densities `densities`,
/// about `origin` (Bohr): the ions' charges (the PAW valence charges, the nuclear numbers on an
/// all-electron basis) at their positions, less the electrons through [`position_integrals`]
/// (the PAW one-center dipole included). One per-spin matrix is a restricted state's (`g = 2`),
/// two are both spins (`g = 1`), and a spinor state's `2m x 2m` matrix contributes its charge
/// component. A neutral molecule's moment does not depend on `origin`.
pub fn dipole_moment<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    densities: &[DMatrix<num_complex::Complex<R>>],
    origin: [f64; 3],
) -> Result<[f64; 3]> {
    let m = integrals.m();
    let spinor = densities.len() == 1 && densities[0].shape() == (2 * m, 2 * m);
    if densities.is_empty()
        || densities.len() > 2
        || (!spinor && densities.iter().any(|d| d.shape() != (m, m)))
    {
        return Err(invalid(
            "a dipole moment needs one or two m x m density matrices or one 2m x 2m spinor one",
        ));
    }
    let x = position_integrals(integrals, origin)?;
    let degeneracy = R::constant(if densities.len() == 1 && !spinor {
        2.
    } else {
        1.
    });
    let charge = |d: &DMatrix<num_complex::Complex<R>>, a: usize, b: usize| {
        if spinor {
            (d[(a, b)] + d[(m + a, m + b)]).re
        } else {
            d[(a, b)].re
        }
    };
    let numbers = integrals.geometry.numbers();
    let positions = integrals.geometry.positions();
    let charges: Vec<f64> = (0..numbers.len())
        .map(|i| {
            integrals
                .corrections
                .as_ref()
                .map_or(integrals.geometry.charges()[i], |c| c.charges[i])
        })
        .collect();
    // The ions' charges and positions are float64 tables, rounded once into the scalar of the
    // state; the sums run at that scalar and the moment is reported.
    Ok(std::array::from_fn(|axis| {
        let ions: R = charges
            .iter()
            .zip(positions)
            .map(|(z, r)| R::constant(*z) * R::constant(r[axis] - origin[axis]))
            .sum();
        let electrons: R = densities
            .iter()
            .map(|d| {
                (0..m)
                    .flat_map(|a| (0..m).map(move |b| (a, b)))
                    .map(|(a, b)| charge(d, a, b) * x[axis][(b, a)])
                    .sum::<R>()
            })
            .sum();
        (ions - degeneracy * electrons).report()
    }))
}

/// Electric dipole moment (e*Bohr) from an active-space 1-RDM folded into the molecular reference
/// (for VQE, ADAPT-VQE, VASQA, VALSQA, and active-space correlated states).
pub fn dipole_moment_with_active<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &crate::MeanField<R>,
    active: crate::observables::ActiveDensity<'_, R>,
    origin: [f64; 3],
) -> Result<[f64; 3]> {
    let analysis = crate::observables::analyze(integrals, reference, Some(active))?;
    let half = num_complex::Complex::new(R::constant(0.5), R::ZERO);
    let half_total = analysis.total_density() * half;
    dipole_moment(integrals, &[half_total], origin)
}
