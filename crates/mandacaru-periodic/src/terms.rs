//! The crystal Kohn-Sham matrix `H(k)` as two-stage terms (`models::term`). The
//! SCF's mixed potentials are the state the terms read: the local potential, the compensation
//! moments' potentials, a meta-GGA's kinetic potential, the `+U` operator and the exact exchange.
//! [`hamiltonian`] (collinear, one spin channel) and [`spinor_hamiltonian`] (`2m x 2m`) are the
//! one loop every consumer of `H(k)` calls: the SCF's diagonalization, the bare one-body
//! operator, the irreducible representations and the real-time step.
use super::{invalid, Crystal, KPoint};
use mandacaru_math::projection::{ComplexProjector, ComplexProjectorWorkspace};
use mandacaru_math::{Result, C64};
use mandacaru_models::noncollinear::assemble_into;
use mandacaru_models::term::{Energies, EnergyTerm, Matrices, MatrixSlot, System};
use nalgebra::DMatrix;
use std::cell::RefCell;

type Matrix = DMatrix<C64>;

/// The potentials `H(k)` is built from (the SCF's mixed input, or a converged result's).
pub(crate) struct Potentials<'a> {
    /// The local potential of the channel (collinear: one spin, `n`; spinor: the four Pauli
    /// channels, `4 n`).
    pub(crate) local: &'a [f64],
    /// The compensation moments' potentials (`channels`).
    pub(crate) moments: &'a [C64],
    /// A meta-GGA's kinetic potential, laid out as `local`.
    pub(crate) kinetic: Option<&'a [f64]>,
    /// The `+U` operator in the projector space (`p x p`; a spinor's `2p x 2p`).
    pub(crate) hubbard: Option<&'a Matrix>,
    /// The exact exchange operator of the k-point (unscaled).
    pub(crate) exchange: Option<&'a Matrix>,
}

/// One k-point of a collinear crystal: `H(k)` adds the fixed one-body part, the projector-space
/// operator, the local projection, the kinetic potential and the exchange, in that order.
pub(crate) struct Point<'a> {
    pub(crate) c: &'a Crystal,
    pub(crate) point: &'a KPoint,
    pub(crate) workspace: RefCell<Option<&'a mut ComplexProjectorWorkspace>>,
}

impl<'a> System for Point<'a> {
    type Real = f64;
    type State = Potentials<'a>;
    type Fields = ();
    type Matrix = Matrix;
    const MATRIX_ORDER: &'static [MatrixSlot] = &[
        MatrixSlot::OneBody,
        MatrixSlot::Augmentation,
        MatrixSlot::Local,
        MatrixSlot::Kinetic,
        MatrixSlot::Exchange,
    ];
}

/// One k-point of a spinor crystal (`2m x 2m`, spin-major).
pub(crate) struct SpinorPoint<'a> {
    pub(crate) c: &'a Crystal,
    pub(crate) point: &'a KPoint,
}

impl<'a> System for SpinorPoint<'a> {
    type Real = f64;
    type State = Potentials<'a>;
    type Fields = ();
    type Matrix = Matrix;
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
fn projector_operator(c: &Crystal, potentials: &Potentials) -> Result<Matrix> {
    let p = c.p;
    let mut operator = Matrix::from_fn(p, p, |i, j| {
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

/// `blockdiag(x, x)`: a spin-independent `m x m` operator in both spin blocks.
fn both_spins(x: &Matrix, m: usize) -> Matrix {
    let mut out = Matrix::zeros(2 * m, 2 * m);
    for s in 0..2 {
        out.view_mut((s * m, s * m), (m, m)).copy_from(x);
    }
    out
}

/// One Pauli channel's `m x m` matrix as a `2m x 2m` operator (`sigma_a x V`): the channels below
/// `a` are zero and add nothing.
fn channel(a: usize, v: Matrix, m: usize) -> Matrix {
    let mut channels = vec![Matrix::zeros(m, m); a + 1];
    channels[a] = v;
    let mut out = Matrix::zeros(2 * m, 2 * m);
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

impl<'a> EnergyTerm<Point<'a>> for FixedTerm {
    fn matrices(
        &self,
        system: &Point<'a>,
        _state: &Potentials<'a>,
        _fields: &(),
        _energies: &mut Energies,
        matrices: &mut Matrices<Matrix>,
    ) -> Result<()> {
        matrices.add(0, MatrixSlot::OneBody, system.point.fixed.clone());
        Ok(())
    }
}

impl<'a> EnergyTerm<Point<'a>> for ProjectorTerm {
    fn matrices(
        &self,
        system: &Point<'a>,
        state: &Potentials<'a>,
        _fields: &(),
        _energies: &mut Energies,
        matrices: &mut Matrices<Matrix>,
    ) -> Result<()> {
        let operator = projector_operator(system.c, state)?;
        let projections = &system.point.projections;
        matrices.add(
            0,
            MatrixSlot::Augmentation,
            projections * operator * projections.adjoint(),
        );
        Ok(())
    }
}

impl<'a> EnergyTerm<Point<'a>> for LocalTerm {
    fn matrices(
        &self,
        system: &Point<'a>,
        state: &Potentials<'a>,
        _fields: &(),
        _energies: &mut Energies,
        matrices: &mut Matrices<Matrix>,
    ) -> Result<()> {
        let c = system.c;
        let (m, n) = (c.m, c.grid.index.points());
        if state.local.len() != n {
            return Err(invalid("local periodic potential must match the grid"));
        }
        let mut field = c.context.allocate::<f64>(n)?;
        for (to, from) in field.as_mut_slice().iter_mut().zip(state.local) {
            *to = from * c.grid.index.dv();
        }
        // The orbital stack is streamed tile by tile: a stack on disk is never read back whole.
        let mut lent = system.workspace.borrow_mut();
        let mut fallback;
        let ws = match lent.as_deref_mut() {
            Some(ws) => ws,
            None => {
                fallback = ComplexProjectorWorkspace::new(&c.context, m, n)?;
                &mut fallback
            }
        };
        let local = ws.project(&system.point.psi, field.as_slice())?;
        matrices.add(0, MatrixSlot::Local, Matrix::from_column_slice(m, m, local));
        Ok(())
    }
}

impl<'a> EnergyTerm<Point<'a>> for KineticTerm {
    fn matrices(
        &self,
        system: &Point<'a>,
        state: &Potentials<'a>,
        _fields: &(),
        _energies: &mut Energies,
        matrices: &mut Matrices<Matrix>,
    ) -> Result<()> {
        let Some(v) = state.kinetic else {
            return Ok(());
        };
        let m = system.c.m;
        let operator = super::fields::kinetic_operator(system.c, system.point, v)?;
        matrices.add(
            0,
            MatrixSlot::Kinetic,
            Matrix::from_column_slice(m, m, operator.as_slice()),
        );
        Ok(())
    }
}

/// `-(K a)`: added negated, `h - x` is `h + (-x)`.
fn exchange(c: &Crystal, state: &Potentials, matrices: &mut Matrices<Matrix>) -> Result<()> {
    if let Some(k) = state.exchange {
        let fraction = c.require_screened_exchange()?.1;
        matrices.add(0, MatrixSlot::Exchange, -(k * C64::new(fraction, 0.)));
    }
    Ok(())
}

impl<'a> EnergyTerm<Point<'a>> for ExchangeTerm {
    fn matrices(
        &self,
        system: &Point<'a>,
        state: &Potentials<'a>,
        _fields: &(),
        _energies: &mut Energies,
        matrices: &mut Matrices<Matrix>,
    ) -> Result<()> {
        exchange(system.c, state, matrices)
    }
}

/// The collinear `H(k)` of one spin channel in the non-orthogonal Bloch basis (Hermitized).
pub(crate) fn hamiltonian(
    c: &Crystal,
    point: &KPoint,
    potentials: &Potentials,
    workspace: Option<&mut ComplexProjectorWorkspace>,
) -> Result<Matrix> {
    let system = Point {
        c,
        point,
        workspace: RefCell::new(workspace),
    };
    let terms: [&dyn EnergyTerm<Point>; 5] = [
        &FixedTerm,
        &ProjectorTerm,
        &LocalTerm,
        &KineticTerm,
        &ExchangeTerm,
    ];
    hermitian(run(&system, potentials, &terms)?)
}

impl<'a> EnergyTerm<SpinorPoint<'a>> for FixedTerm {
    fn matrices(
        &self,
        system: &SpinorPoint<'a>,
        _state: &Potentials<'a>,
        _fields: &(),
        _energies: &mut Energies,
        matrices: &mut Matrices<Matrix>,
    ) -> Result<()> {
        matrices.add(
            0,
            MatrixSlot::OneBody,
            both_spins(&system.point.fixed, system.c.m),
        );
        Ok(())
    }
}

impl<'a> EnergyTerm<SpinorPoint<'a>> for ProjectorTerm {
    fn matrices(
        &self,
        system: &SpinorPoint<'a>,
        state: &Potentials<'a>,
        _fields: &(),
        _energies: &mut Energies,
        matrices: &mut Matrices<Matrix>,
    ) -> Result<()> {
        let operator = projector_operator(system.c, state)?;
        let projections = &system.point.projections;
        matrices.add(
            0,
            MatrixSlot::Augmentation,
            both_spins(
                &(projections * operator * projections.adjoint()),
                system.c.m,
            ),
        );
        Ok(())
    }
}

impl<'a> EnergyTerm<SpinorPoint<'a>> for SpinorHubbardTerm {
    fn matrices(
        &self,
        system: &SpinorPoint<'a>,
        state: &Potentials<'a>,
        _fields: &(),
        _energies: &mut Energies,
        matrices: &mut Matrices<Matrix>,
    ) -> Result<()> {
        let (c, point) = (system.c, system.point);
        let (m, p) = (c.m, c.p);
        let Some(extra) = state.hubbard.filter(|h| h.shape() == (2 * p, 2 * p)) else {
            return Ok(());
        };
        let c_adj = point.projections.adjoint();
        let mut lifted = Matrix::zeros(2 * m, 2 * m);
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

impl<'a> EnergyTerm<SpinorPoint<'a>> for SpinOrbitTerm {
    fn matrices(
        &self,
        system: &SpinorPoint<'a>,
        _state: &Potentials<'a>,
        _fields: &(),
        _energies: &mut Energies,
        matrices: &mut Matrices<Matrix>,
    ) -> Result<()> {
        if let Some(soc) = &system.point.spin_orbit {
            matrices.add(0, MatrixSlot::SpinOrbit, soc.clone());
        }
        Ok(())
    }
}

impl<'a> EnergyTerm<SpinorPoint<'a>> for LocalTerm {
    fn matrices(
        &self,
        system: &SpinorPoint<'a>,
        state: &Potentials<'a>,
        _fields: &(),
        _energies: &mut Energies,
        matrices: &mut Matrices<Matrix>,
    ) -> Result<()> {
        let c = system.c;
        let (m, n) = (c.m, c.grid.index.points());
        let mut projector = ComplexProjector::streaming(&c.context, &system.point.psi, m, n)?;
        let mut scaled = c.context.allocate::<f64>(n)?;
        // Each projected Pauli component acts on its spin blocks, one channel after the other.
        for a in 0..c.field_channels() {
            for k in 0..n {
                scaled.as_mut_slice()[k] = state.local[a * n + k] * c.grid.index.dv();
            }
            let values = projector.project(scaled.as_slice())?;
            let v = Matrix::from_fn(m, m, |i, j| values[i + j * m]);
            matrices.add(0, MatrixSlot::Local, channel(a, v, m));
        }
        Ok(())
    }
}

impl<'a> EnergyTerm<SpinorPoint<'a>> for KineticTerm {
    fn matrices(
        &self,
        system: &SpinorPoint<'a>,
        state: &Potentials<'a>,
        _fields: &(),
        _energies: &mut Energies,
        matrices: &mut Matrices<Matrix>,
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
                    let t =
                        super::fields::kinetic_operator(c, system.point, &v[a * n..(a + 1) * n])?;
                    let t = Matrix::from_fn(m, m, |i, j| t.as_slice()[i + j * m]);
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

impl<'a> EnergyTerm<SpinorPoint<'a>> for ExchangeTerm {
    fn matrices(
        &self,
        system: &SpinorPoint<'a>,
        state: &Potentials<'a>,
        _fields: &(),
        _energies: &mut Energies,
        matrices: &mut Matrices<Matrix>,
    ) -> Result<()> {
        exchange(system.c, state, matrices)
    }
}

/// The spinor `H(k)` in the `2m x 2m` spin-major Bloch basis (Hermitized).
pub(crate) fn spinor_hamiltonian(
    c: &Crystal,
    point: &KPoint,
    potentials: &Potentials,
) -> Result<Matrix> {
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
    let terms: [&dyn EnergyTerm<SpinorPoint>; 7] = [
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

fn run<S: System<Fields = (), Matrix = Matrix>>(
    system: &S,
    state: &S::State,
    terms: &[&dyn EnergyTerm<S>],
) -> Result<Matrix> {
    let mut energies = Energies::default();
    let mut matrices = Matrices::new::<S>(1);
    for term in terms {
        term.matrices(system, state, &(), &mut energies, &mut matrices)?;
    }
    matrices
        .sum(0)
        .ok_or_else(|| invalid("a k-point without a Hamiltonian"))
}

fn hermitian(h: Matrix) -> Result<Matrix> {
    Ok((&h + h.adjoint()) * C64::new(0.5, 0.))
}
