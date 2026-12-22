//! The crystal Kohn-Sham matrix `H(k)` as two-stage terms (`models::term`). The
//! SCF's mixed potentials are the state the terms read: the local potential, the compensation
//! moments' potentials, a meta-GGA's kinetic potential, the `+U` operator and the exact exchange.
//! [`hamiltonian`] (collinear, one spin channel) and [`spinor_hamiltonian`] (`2m x 2m`) are the
//! one loop every consumer of `H(k)` calls: the SCF's diagonalization, the bare one-body
//! operator, the irreducible representations and the real-time step.
use super::{invalid, Crystal, KPoint};
use crate::real::PeriodicReal;
use mandacaru_math::projection::ComplexProjectorWorkspace;
use mandacaru_math::{Real, Result};
use mandacaru_models::noncollinear::assemble_into;
use mandacaru_models::term::{Energies, EnergyTerm, Matrices, MatrixSlot, System};
use nalgebra::DMatrix;
use num_complex::Complex;
use std::cell::RefCell;

/// The potentials `H(k)` is built from (the SCF's mixed input, or a converged result's), in the
/// scalar `R` of the crystal (float64 unless named: the spinor terms are float64).
pub(crate) struct Potentials<'a, R: Real = f64> {
    /// The local potential of the channel (collinear: one spin, `n`; spinor: the four Pauli
    /// channels, `4 n`).
    pub(crate) local: &'a [R],
    /// The compensation moments' potentials (`channels`).
    pub(crate) moments: &'a [Complex<R>],
    /// A meta-GGA's kinetic potential, laid out as `local`.
    pub(crate) kinetic: Option<&'a [R]>,
    /// The `+U` operator in the projector space (`p x p`; a spinor's `2p x 2p`).
    pub(crate) hubbard: Option<&'a DMatrix<Complex<R>>>,
    /// The exact sphere operator in the dual projector layout (`p x p`; a spinor's is one block
    /// for both spins), applied through the dual projections of the point
    /// ([`KPoint::dual_projections`]): a float32 crystal in a raw projector basis, whose sphere
    /// terms the SCF forms in that layout ([`crate::sphere_hartree::SphereHartree::working`]).
    pub(crate) sphere: Option<&'a DMatrix<Complex<R>>>,
    /// The exact exchange operator of the k-point (unscaled).
    pub(crate) exchange: Option<&'a DMatrix<Complex<R>>>,
}

/// One k-point of a collinear crystal: `H(k)` adds the fixed one-body part, the projector-space
/// operator, the local projection, the kinetic potential and the exchange, in that order.
pub(crate) struct Point<'a, R: PeriodicReal = f64> {
    pub(crate) c: &'a Crystal<R>,
    pub(crate) point: &'a KPoint<R>,
    pub(crate) workspace: RefCell<Option<&'a mut ComplexProjectorWorkspace<R>>>,
}

impl<'a, R: PeriodicReal> System for Point<'a, R> {
    type Real = R;
    type State = Potentials<'a, R>;
    type Fields = ();
    type Matrix = DMatrix<Complex<R>>;
    const MATRIX_ORDER: &'static [MatrixSlot] = &[
        MatrixSlot::OneBody,
        MatrixSlot::Augmentation,
        MatrixSlot::Local,
        MatrixSlot::Kinetic,
        MatrixSlot::Exchange,
    ];
}

/// One k-point of a spinor crystal (`2m x 2m`, spin-major).
pub(crate) struct SpinorPoint<'a, R: PeriodicReal = f64> {
    pub(crate) c: &'a Crystal<R>,
    pub(crate) point: &'a KPoint<R>,
}

impl<'a, R: PeriodicReal> System for SpinorPoint<'a, R> {
    type Real = R;
    type State = Potentials<'a, R>;
    type Fields = ();
    type Matrix = DMatrix<Complex<R>>;
    const MATRIX_ORDER: &'static [MatrixSlot] = &[
        MatrixSlot::OneBody,
        MatrixSlot::Augmentation,
        MatrixSlot::Hubbard,
        MatrixSlot::SpinOrbit,
        MatrixSlot::Local,
        MatrixSlot::Kinetic,
        MatrixSlot::Exchange,
    ];
}

/// The projector-space operator `sum_a w_a B_a` of the compensation moments, with a `p x p`
/// `+U` operator added (a spinor's `2p x 2p` one is its own term).
fn projector_operator<R: PeriodicReal>(
    c: &Crystal<R>,
    potentials: &Potentials<R>,
) -> Result<DMatrix<Complex<R>>> {
    let p = c.p;
    let mut operator = DMatrix::<Complex<R>>::from_fn(p, p, |i, j| {
        (0..c.channels)
            .map(|a| potentials.moments[a] * c.blocks.as_slice()[(a * p + i) * p + j])
            .sum()
    });
    if let Some(extra) = potentials.hubbard {
        if extra.shape() == (p, p) {
            operator += extra;
        } else if extra.shape() != (2 * p, 2 * p) {
            return Err(invalid(
                "spinor Hubbard operator must match p x p or 2p x 2p projector dimensions",
            ));
        }
    }
    Ok(operator)
}

/// The sphere operator of `state` in the dual projector layout through the dual projections of
/// `point`: `C_dual O_dual C_dual^dagger`, `None` without one.
fn dual_sphere<R: PeriodicReal>(
    point: &KPoint<R>,
    state: &Potentials<R>,
) -> Result<Option<DMatrix<Complex<R>>>> {
    let Some(operator) = state.sphere else {
        return Ok(None);
    };
    let projections = point.dual_projections.as_ref().ok_or_else(|| {
        invalid("the sphere operator of the dual layout needs the dual projections of the point")
    })?;
    Ok(Some(projections * operator * projections.adjoint()))
}

/// `blockdiag(x, x)`: a spin-independent `m x m` operator in both spin blocks.
fn both_spins<R: Real>(x: &DMatrix<Complex<R>>, m: usize) -> DMatrix<Complex<R>> {
    let mut out = DMatrix::<Complex<R>>::zeros(2 * m, 2 * m);
    for s in 0..2 {
        out.view_mut((s * m, s * m), (m, m)).copy_from(x);
    }
    out
}

/// One Pauli channel's `m x m` matrix as a `2m x 2m` operator (`sigma_a x V`): the channels below
/// `a` are zero and add nothing.
fn channel<R: Real>(a: usize, v: DMatrix<Complex<R>>, m: usize) -> DMatrix<Complex<R>> {
    let mut channels = vec![DMatrix::<Complex<R>>::zeros(m, m); a + 1];
    channels[a] = v;
    let mut out = DMatrix::<Complex<R>>::zeros(2 * m, 2 * m);
    assemble_into(&mut out, &channels, m);
    out
}

/// The fixed one-body part `fixed(k)` (kinetic, ionic, PAW one-center).
pub(crate) struct FixedTerm;

/// The projector-space operator through the projections: the compensation moments and `+U`.
pub(crate) struct ProjectorTerm;

/// The local potential projected on the Bloch orbitals.
pub(crate) struct LocalTerm;

/// A meta-GGA's `T[v_tau] = 1/2 <grad chi | v_tau | grad chi>`.
pub(crate) struct KineticTerm;

/// `-a K(k)`, the screened exact exchange.
pub(crate) struct ExchangeTerm;

/// A spinor's `2p x 2p` `+U` operator through the projections, block by block.
pub(crate) struct SpinorHubbardTerm;

/// The k-point's separable spin-orbit operator.
pub(crate) struct SpinOrbitTerm;

impl<'a, R: PeriodicReal> EnergyTerm<Point<'a, R>> for FixedTerm {
    fn matrices(
        &self,
        system: &Point<'a, R>,
        _state: &Potentials<'a, R>,
        _fields: &(),
        _energies: &mut Energies<R>,
        matrices: &mut Matrices<DMatrix<Complex<R>>>,
    ) -> Result<()> {
        matrices.add(0, MatrixSlot::OneBody, system.point.fixed.clone());
        Ok(())
    }
}

impl<'a, R: PeriodicReal> EnergyTerm<Point<'a, R>> for ProjectorTerm {
    fn matrices(
        &self,
        system: &Point<'a, R>,
        state: &Potentials<'a, R>,
        _fields: &(),
        _energies: &mut Energies<R>,
        matrices: &mut Matrices<DMatrix<Complex<R>>>,
    ) -> Result<()> {
        let operator = projector_operator(system.c, state)?;
        let projections = &system.point.projections;
        let mut augmentation = projections * operator * projections.adjoint();
        if let Some(sphere) = dual_sphere(system.point, state)? {
            augmentation += sphere;
        }
        matrices.add(0, MatrixSlot::Augmentation, augmentation);
        Ok(())
    }
}

impl<'a, R: PeriodicReal> EnergyTerm<Point<'a, R>> for LocalTerm {
    fn matrices(
        &self,
        system: &Point<'a, R>,
        state: &Potentials<'a, R>,
        _fields: &(),
        _energies: &mut Energies<R>,
        matrices: &mut Matrices<DMatrix<Complex<R>>>,
    ) -> Result<()> {
        let c = system.c;
        let (m, n) = (c.m, c.grid.index.points());
        if state.local.len() != n {
            return Err(invalid("local periodic potential must match the grid"));
        }
        let mut field = c.context.allocate::<R>(n)?;
        let dv = R::constant(c.grid.index.dv());
        for (to, from) in field.as_mut_slice().iter_mut().zip(state.local) {
            *to = *from * dv;
        }
        // The orbital stack is streamed tile by tile: a stack on disk is never read back whole.
        let mut lent = system.workspace.borrow_mut();
        let mut fallback;
        let ws = match lent.as_deref_mut() {
            Some(ws) => ws,
            None => {
                fallback = ComplexProjectorWorkspace::<R>::new(&c.context, m, n)?;
                &mut fallback
            }
        };
        let local = R::project(ws, &system.point.psi, field.as_slice())?;
        matrices.add(
            0,
            MatrixSlot::Local,
            DMatrix::<Complex<R>>::from_column_slice(m, m, local),
        );
        Ok(())
    }
}

impl<'a, R: PeriodicReal> EnergyTerm<Point<'a, R>> for KineticTerm {
    fn matrices(
        &self,
        system: &Point<'a, R>,
        state: &Potentials<'a, R>,
        _fields: &(),
        _energies: &mut Energies<R>,
        matrices: &mut Matrices<DMatrix<Complex<R>>>,
    ) -> Result<()> {
        let Some(v) = state.kinetic else {
            return Ok(());
        };
        let m = system.c.m;
        let operator = super::fields::kinetic_operator_in(system.c, system.point, v)?;
        matrices.add(
            0,
            MatrixSlot::Kinetic,
            DMatrix::<Complex<R>>::from_column_slice(m, m, operator.as_slice()),
        );
        Ok(())
    }
}

/// `-(K a)`: added negated, `h - x` is `h + (-x)`.
fn exchange<R: PeriodicReal>(
    c: &Crystal<R>,
    state: &Potentials<R>,
    matrices: &mut Matrices<DMatrix<Complex<R>>>,
) -> Result<()> {
    if let Some(k) = state.exchange {
        let fraction = R::constant(c.require_screened_exchange()?.1);
        matrices.add(
            0,
            MatrixSlot::Exchange,
            -(k * Complex::new(fraction, R::ZERO)),
        );
    }
    Ok(())
}

impl<'a, R: PeriodicReal> EnergyTerm<Point<'a, R>> for ExchangeTerm {
    fn matrices(
        &self,
        system: &Point<'a, R>,
        state: &Potentials<'a, R>,
        _fields: &(),
        _energies: &mut Energies<R>,
        matrices: &mut Matrices<DMatrix<Complex<R>>>,
    ) -> Result<()> {
        exchange(system.c, state, matrices)
    }
}

/// The collinear `H(k)` of one spin channel in the non-orthogonal Bloch basis (Hermitized).
pub(crate) fn hamiltonian<R: PeriodicReal>(
    c: &Crystal<R>,
    point: &KPoint<R>,
    potentials: &Potentials<R>,
    workspace: Option<&mut ComplexProjectorWorkspace<R>>,
) -> Result<DMatrix<Complex<R>>> {
    let system = Point {
        c,
        point,
        workspace: RefCell::new(workspace),
    };
    let terms: [&dyn EnergyTerm<Point<R>>; 5] = [
        &FixedTerm,
        &ProjectorTerm,
        &LocalTerm,
        &KineticTerm,
        &ExchangeTerm,
    ];
    hermitian(run(&system, potentials, &terms)?)
}

impl<'a, R: PeriodicReal> EnergyTerm<SpinorPoint<'a, R>> for FixedTerm {
    fn matrices(
        &self,
        system: &SpinorPoint<'a, R>,
        _state: &Potentials<'a, R>,
        _fields: &(),
        _energies: &mut Energies<R>,
        matrices: &mut Matrices<DMatrix<Complex<R>>>,
    ) -> Result<()> {
        matrices.add(
            0,
            MatrixSlot::OneBody,
            both_spins(&system.point.fixed, system.c.m),
        );
        Ok(())
    }
}

impl<'a, R: PeriodicReal> EnergyTerm<SpinorPoint<'a, R>> for ProjectorTerm {
    fn matrices(
        &self,
        system: &SpinorPoint<'a, R>,
        state: &Potentials<'a, R>,
        _fields: &(),
        _energies: &mut Energies<R>,
        matrices: &mut Matrices<DMatrix<Complex<R>>>,
    ) -> Result<()> {
        let operator = projector_operator(system.c, state)?;
        let projections = &system.point.projections;
        let (m, p) = (system.c.m, system.c.p);
        let mut augmentation = projections * operator * projections.adjoint();
        let mut spinor_sphere = None;
        if let Some(sphere) = state.sphere {
            if sphere.nrows() == p {
                if let Some(sphere) = dual_sphere(system.point, state)? {
                    augmentation += sphere;
                }
            } else {
                spinor_sphere = Some(sphere);
            }
        }
        let mut full = both_spins(&augmentation, m);
        // A Pauli state's sphere operator is `2p x 2p`: each spin block goes through the dual
        // projections of the point.
        if let Some(sphere) = spinor_sphere {
            let projections = system.point.dual_projections.as_ref().ok_or_else(|| {
                invalid(
                    "the sphere operator of the dual layout needs the dual projections of the point",
                )
            })?;
            for r in 0..2 {
                for c in 0..2 {
                    let block = sphere.view((r * p, c * p), (p, p));
                    let carried = projections * block * projections.adjoint();
                    let mut part = full.view_mut((r * m, c * m), (m, m));
                    part += carried;
                }
            }
        }
        matrices.add(0, MatrixSlot::Augmentation, full);
        Ok(())
    }
}

impl<'a, R: PeriodicReal> EnergyTerm<SpinorPoint<'a, R>> for SpinorHubbardTerm {
    fn matrices(
        &self,
        system: &SpinorPoint<'a, R>,
        state: &Potentials<'a, R>,
        _fields: &(),
        _energies: &mut Energies<R>,
        matrices: &mut Matrices<DMatrix<Complex<R>>>,
    ) -> Result<()> {
        let (c, point) = (system.c, system.point);
        let (m, p) = (c.m, c.p);
        let Some(extra) = state.hubbard.filter(|h| h.shape() == (2 * p, 2 * p)) else {
            return Ok(());
        };
        let c_adj = point.projections.adjoint();
        let mut lifted = DMatrix::<Complex<R>>::zeros(2 * m, 2 * m);
        for s in 0..2 {
            for t in 0..2 {
                let block = extra.view((s * p, t * p), (p, p)).into_owned();
                let mut dst = lifted.view_mut((s * m, t * m), (m, m));
                dst += &point.projections * block * &c_adj;
            }
        }
        matrices.add(0, MatrixSlot::Hubbard, lifted);
        Ok(())
    }
}

impl<'a, R: PeriodicReal> EnergyTerm<SpinorPoint<'a, R>> for SpinOrbitTerm {
    fn matrices(
        &self,
        system: &SpinorPoint<'a, R>,
        _state: &Potentials<'a, R>,
        _fields: &(),
        _energies: &mut Energies<R>,
        matrices: &mut Matrices<DMatrix<Complex<R>>>,
    ) -> Result<()> {
        if let Some(soc) = &system.point.spin_orbit {
            matrices.add(0, MatrixSlot::SpinOrbit, soc.clone());
        }
        Ok(())
    }
}

impl<'a, R: PeriodicReal> EnergyTerm<SpinorPoint<'a, R>> for LocalTerm {
    fn matrices(
        &self,
        system: &SpinorPoint<'a, R>,
        state: &Potentials<'a, R>,
        _fields: &(),
        _energies: &mut Energies<R>,
        matrices: &mut Matrices<DMatrix<Complex<R>>>,
    ) -> Result<()> {
        let c = system.c;
        let (m, n) = (c.m, c.grid.index.points());
        let mut workspace = ComplexProjectorWorkspace::<R>::new(&c.context, m, n)?;
        let mut scaled = c.context.allocate::<R>(n)?;
        let dv = R::constant(c.grid.index.dv());
        // Each projected Pauli component acts on its spin blocks, one channel after the other.
        for a in 0..c.field_channels() {
            for k in 0..n {
                scaled.as_mut_slice()[k] = state.local[a * n + k] * dv;
            }
            let values = R::project(&mut workspace, &system.point.psi, scaled.as_slice())?;
            let v = DMatrix::<Complex<R>>::from_fn(m, m, |i, j| values[i + j * m]);
            matrices.add(0, MatrixSlot::Local, channel(a, v, m));
        }
        Ok(())
    }
}

impl<'a, R: PeriodicReal> EnergyTerm<SpinorPoint<'a, R>> for KineticTerm {
    fn matrices(
        &self,
        system: &SpinorPoint<'a, R>,
        state: &Potentials<'a, R>,
        _fields: &(),
        _energies: &mut Energies<R>,
        matrices: &mut Matrices<DMatrix<Complex<R>>>,
    ) -> Result<()> {
        let c = system.c;
        let (m, n) = (c.m, c.grid.index.points());
        let meta = mandacaru_models::functional(&c.functional)?.requires_tau;
        match (meta, state.kinetic) {
            (true, Some(v)) => {
                if v.len() != c.field_channels() * n {
                    return Err(invalid(format!(
                        "one kinetic potential block per spinor field channel: {} values for {} \
                         channels of {n} grid points",
                        v.len(),
                        c.field_channels()
                    )));
                }
                for a in 0..c.field_channels() {
                    let t = super::fields::kinetic_operator_in(
                        c,
                        system.point,
                        &v[a * n..(a + 1) * n],
                    )?;
                    let t = DMatrix::<Complex<R>>::from_fn(m, m, |i, j| t.as_slice()[i + j * m]);
                    matrices.add(0, MatrixSlot::Kinetic, channel(a, t, m));
                }
                Ok(())
            }
            // `None` on a meta-GGA crystal skips the kinetic operator here so the real-time
            // builder can assemble `tau` and `F^j` together from shared Bloch gradients
            // (`spinor::diagonalize` still guards against dropping the kinetic potential).
            (true, None) | (false, _) => Ok(()),
        }
    }
}

impl<'a, R: PeriodicReal> EnergyTerm<SpinorPoint<'a, R>> for ExchangeTerm {
    fn matrices(
        &self,
        system: &SpinorPoint<'a, R>,
        state: &Potentials<'a, R>,
        _fields: &(),
        _energies: &mut Energies<R>,
        matrices: &mut Matrices<DMatrix<Complex<R>>>,
    ) -> Result<()> {
        exchange(system.c, state, matrices)
    }
}

/// The spinor `H(k)` in the `2m x 2m` spin-major Bloch basis (Hermitized).
pub(crate) fn spinor_hamiltonian<R: PeriodicReal>(
    c: &Crystal<R>,
    point: &KPoint<R>,
    potentials: &Potentials<R>,
) -> Result<DMatrix<Complex<R>>> {
    let n = c.grid.index.points();
    if potentials.local.len() != c.field_channels() * n
        || potentials.moments.len() != c.channels
        || point.spin_orbit.is_none()
    {
        return Err(invalid(
            "spinor Hamiltonian needs four local potential fields and all moment potentials",
        ));
    }
    let system = SpinorPoint { c, point };
    let terms: [&dyn EnergyTerm<SpinorPoint<R>>; 7] = [
        &FixedTerm,
        &ProjectorTerm,
        &SpinorHubbardTerm,
        &SpinOrbitTerm,
        &LocalTerm,
        &KineticTerm,
        &ExchangeTerm,
    ];
    hermitian(run(&system, potentials, &terms)?)
}

fn run<R: Real, S: System<Real = R, Fields = (), Matrix = DMatrix<Complex<R>>>>(
    system: &S,
    state: &S::State,
    terms: &[&dyn EnergyTerm<S>],
) -> Result<DMatrix<Complex<R>>> {
    let mut energies = Energies::default();
    let mut matrices = Matrices::new::<S>(1);
    for term in terms {
        term.matrices(system, state, &(), &mut energies, &mut matrices)?;
    }
    matrices
        .sum(0)
        .ok_or_else(|| invalid("a k-point without a Hamiltonian"))
}

fn hermitian<R: Real>(h: DMatrix<Complex<R>>) -> Result<DMatrix<Complex<R>>> {
    Ok((&h + h.adjoint()) * Complex::new(R::constant(0.5), R::ZERO))
}
