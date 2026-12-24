//! The double group at a k-point of a spinor crystal: the operations of the space group that keep
//! `k` (modulo a reciprocal vector) act on the spin-blocked Bloch sums as
//! `su2(S) x U(k)`, `U(k)[(p, m'), (a, m)] = D^l[m'][m] exp(-i S k . L_a)` (the function of atom `a`
//! goes to the one of its partner `p`, the harmonics rotated by the Wigner matrix of `S`, the
//! lattice vector `L_a` from the partner to the image of `a`), and the blocks of the spinor Fock
//! matrix are the joint eigenspaces of these operators
//! ([`crate::atom_centered::double_group`]).
use super::super::flip::{cart, fraction, shells};
use super::super::symmetry::wigner;
use super::{Matrix, Solid};
use crate::atom_centered::double_group::{rotation_order, spinor_lift, EigensolveReport, Solver};
use crate::real::MolecularReal;
use mandacaru_basis::Basis;
use nalgebra::Matrix3;
use num_complex::Complex;

/// The shells of the basis and, per k-point, the operations of its little group (the unitary
/// ones that keep `k`), the most rotational first.
pub(in crate::atom_centered::periodic) struct DoubleGroup {
    shells: Vec<Vec<Vec<usize>>>,
    pub(in crate::atom_centered::periodic) little: Vec<Vec<usize>>,
}

impl<R: MolecularReal> Solid<R> {
    /// The double-group data of this solid, or `None` when it has no space group or the basis is
    /// not laid out in shells.
    pub(in crate::atom_centered::periodic) fn double_group(
        &self,
        basis: &Basis,
    ) -> Option<DoubleGroup> {
        let sym = self.sym.as_ref()?;
        if self.operations.len() != sym.len() || sym.len() < 2 {
            return None;
        }
        let shells = shells(basis, self.numbers.len())?;
        let cell = &self.grid.cell;
        let integer = |f: [f64; 3]| f.iter().all(|v| (v - v.round()).abs() < 1e-8);
        let little = self
            .kpoints
            .iter()
            .map(|point| {
                let k = cart(cell, point.fraction);
                let mut keep: Vec<usize> = (1..sym.len())
                    .filter(|&g| {
                        if sym.reversal[g] {
                            return false;
                        }
                        let s = &self.operations[g].rotation;
                        let q: [f64; 3] =
                            std::array::from_fn(|i| (0..3).map(|j| s[i][j] * k[j]).sum());
                        let d: [f64; 3] = std::array::from_fn(|i| q[i] - k[i]);
                        integer(fraction(cell, d))
                    })
                    .collect();
                let keys: Vec<(usize, bool)> = keep
                    .iter()
                    .map(|&g| rotation_order(&rotation(&self.operations[g].rotation)))
                    .collect();
                let mut idx: Vec<usize> = (0..keep.len()).collect();
                idx.sort_by(|&a, &b| keys[b].cmp(&keys[a]));
                keep = idx.into_iter().map(|i| keep[i]).collect();
                keep
            })
            .collect();
        Some(DoubleGroup { shells, little })
    }

    /// The spin-blocked operator of operation `g` on the Bloch sums at k-point `k` (the AO
    /// frame): `su2(S) x U(k)`, or with the adjoint spin part.
    pub(in crate::atom_centered::periodic) fn bloch_lift(
        &self,
        data: &DoubleGroup,
        k: usize,
        g: usize,
        adjoint: bool,
    ) -> Matrix<R> {
        let u = self.orbital_lift(&data.shells, k, g);
        spinor_lift(&rotation(&self.operations[g].rotation), &u, adjoint)
    }

    /// The operator of operation `g` on the Bloch sums at k-point `k` (the orbital part of
    /// [`Self::bloch_lift`]): the one a collinear state is rotated by.
    pub(in crate::atom_centered::periodic) fn orbital_lift(
        &self,
        shells: &[Vec<Vec<usize>>],
        k: usize,
        g: usize,
    ) -> Matrix<R> {
        let op = &self.operations[g];
        let cell = &self.grid.cell;
        let kc = cart(cell, self.kpoints[k].fraction);
        let q: [f64; 3] = std::array::from_fn(|i| (0..3).map(|j| op.rotation[i][j] * kc[j]).sum());
        let m = self.m();
        let mut u = Matrix::<R>::zeros(m, m);
        for (atom, partner) in op.partner.iter().enumerate() {
            let l = &op.offset[atom];
            let x = q[0] * l[0] + q[1] * l[1] + q[2] * l[2];
            let phase = Complex::new(R::constant(x.cos()), R::constant(-x.sin()));
            for (from_shell, to_shell) in shells[atom].iter().zip(&shells[*partner]) {
                let ell = (from_shell.len() - 1) / 2;
                let d = wigner(&op.rotation, ell);
                for (mp, &row) in to_shell.iter().enumerate() {
                    for (mm, &col) in from_shell.iter().enumerate() {
                        u[(row, col)] = phase * Complex::new(R::constant(d[mp][mm]), R::ZERO);
                    }
                }
            }
        }
        u
    }

    /// The summed report of the per-k solvers.
    pub(in crate::atom_centered::periodic) fn eigensolve_report(
        solvers: &[Solver<R>],
    ) -> EigensolveReport {
        let mut out = EigensolveReport::default();
        for solver in solvers {
            let r = solver.report();
            out.whole_calls += r.whole_calls;
            out.whole_seconds += r.whole_seconds;
            out.blocked_calls += r.blocked_calls;
            out.blocked_seconds += r.blocked_seconds;
            if r.dimensions.len() > out.dimensions.len() {
                out.dimensions = r.dimensions;
                out.kramers_blocks = r.kramers_blocks;
            }
            out.generators = out.generators.max(r.generators);
        }
        out
    }
}

pub(in crate::atom_centered::periodic) fn rotation(s: &[[f64; 3]; 3]) -> Matrix3<f64> {
    Matrix3::from_fn(|i, j| s[i][j])
}
