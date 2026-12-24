//! The spin-flip operations of a collinear antiferromagnet. An operation `{S|t}` that maps every
//! atom onto an atom of the opposite start moment (a "color" operation of the magnetic space
//! group, unitary in space and antiunitary in the sense of exchanging the spin channels) relates
//! the two spin channels of a state with equal populations: the down orbitals are the rotated up
//! orbitals, `psi_dn(r) = psi_up(g^-1 r)`. The down block of a k-point is then not diagonalized and
//! its Fock matrix not built: both follow from the up block of another k-point by the unitary
//! `U[(p, m'), (a, m)] = D^l[m'][m] exp(-i q . L_a)` of the operation, with `q = S k`, `p` the
//! partner of atom `a` and `L_a` the lattice vector from the partner to the image of `a`
//! (the Bloch sum of a function at `a` goes into that of its partner at `S k`, with the harmonics
//! rotated by the Wigner matrix of `S`). A `q` equal to `-k` modulo a reciprocal vector is the
//! complex conjugate (time reversal of the real basis).
use super::{
    lattice::{Cell, KPoint},
    symmetry::{wigner, Operation},
};
use crate::real::MolecularReal;
use mandacaru_basis::Basis;
use nalgebra::DMatrix;
use num_complex::Complex;

type Matrix<R> = DMatrix<Complex<R>>;

/// The down-channel data derived from the up channel (see the module note).
pub(super) struct Flip<R: MolecularReal> {
    /// The up k-point each down k-point comes from.
    from: Vec<usize>,
    /// Whether the down block is the complex conjugate of the transformed up block.
    conjugate: Vec<bool>,
    /// The unitary of every down k-point.
    transform: Vec<Matrix<R>>,
    /// The image of every grid point under one flip operation: `rho_dn[perm[p]] = rho_up[p]`.
    pub perm: Vec<u32>,
    /// The rotation of that operation (the gradient of the density turns with it).
    pub rotation: [[f64; 3]; 3],
    /// The number of flip operations of the group.
    pub count: usize,
}

/// The shells of each atom: `shells[a][s]` lists the orbitals of one (atom, l) multiplet in the
/// order `m = -l..=l`. `None` when the basis is not laid out that way.
pub(super) fn shells(basis: &Basis, atoms: usize) -> Option<Vec<Vec<Vec<usize>>>> {
    let mut by_atom: Vec<Vec<usize>> = vec![vec![]; atoms];
    for (i, o) in basis.orbitals.iter().enumerate() {
        by_atom.get_mut(o.atom)?.push(i);
    }
    let mut out = vec![];
    for list in &by_atom {
        let mut atom = vec![];
        let mut i = 0;
        while i < list.len() {
            let l = basis.orbitals[list[i]].l;
            let d = 2 * l + 1;
            if i + d > list.len() {
                return None;
            }
            for k in 0..d {
                let o = &basis.orbitals[list[i + k]];
                if o.l != l || o.m != k as i32 - l as i32 {
                    return None;
                }
            }
            atom.push(list[i..i + d].to_vec());
            i += d;
        }
        out.push(atom);
    }
    Some(out)
}

pub(super) fn cart(cell: &Cell, f: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|k| (0..3).map(|i| f[i] * cell.b[i][k]).sum())
}

/// The fractional coordinates of a Cartesian reciprocal vector.
pub(super) fn fraction(cell: &Cell, c: [f64; 3]) -> [f64; 3] {
    let tau = 2. * std::f64::consts::PI;
    std::array::from_fn(|i| (0..3).map(|k| c[k] * cell.a[i][k]).sum::<f64>() / tau)
}

impl<R: MolecularReal> Flip<R> {
    /// The derivation of the down channel for the irreducible k-points `kpoints`, from the flip
    /// operations `flips` (the group's, with the point permutation of each). `None` when a
    /// down point has no up point to come from or the basis is not laid out in shells.
    pub fn build(
        cell: &Cell,
        basis: &Basis,
        kpoints: &[KPoint],
        flips: &[(&Operation, &[u32])],
    ) -> Option<Self> {
        let first = flips.first()?;
        let atoms = first.0.partner.len();
        let shells = shells(basis, atoms)?;
        let m = basis.orbitals.len();
        let mut from = vec![];
        let mut conjugate = vec![];
        let mut transform = vec![];
        let integer = |f: [f64; 3]| f.iter().all(|v| (v - v.round()).abs() < 1e-8);
        for target in kpoints {
            let kt = cart(cell, target.fraction);
            let mut found = None;
            'search: for (a, source) in kpoints.iter().enumerate() {
                let ks = cart(cell, source.fraction);
                for (op, _) in flips {
                    let q: [f64; 3] =
                        std::array::from_fn(|i| (0..3).map(|j| op.rotation[i][j] * ks[j]).sum());
                    for sign in [1., -1.] {
                        let d: [f64; 3] = std::array::from_fn(|i| q[i] - sign * kt[i]);
                        if integer(fraction(cell, d)) {
                            found = Some((a, *op, q, sign < 0.));
                            break 'search;
                        }
                    }
                }
            }
            let (a, op, q, minus) = found?;
            let mut u = Matrix::<R>::zeros(m, m);
            for (atom, partner) in op.partner.iter().enumerate() {
                let phase = {
                    let l: &[f64; 3] = &op.offset[atom];
                    let x = q[0] * l[0] + q[1] * l[1] + q[2] * l[2];
                    Complex::new(R::constant(x.cos()), R::constant(-x.sin()))
                };
                for (from_shell, to_shell) in shells[atom].iter().zip(&shells[*partner]) {
                    let l = (from_shell.len() - 1) / 2;
                    let d = wigner(&op.rotation, l);
                    for (mp, &row) in to_shell.iter().enumerate() {
                        for (mm, &col) in from_shell.iter().enumerate() {
                            u[(row, col)] = phase * Complex::new(R::constant(d[mp][mm]), R::ZERO);
                        }
                    }
                }
            }
            from.push(a);
            conjugate.push(minus);
            transform.push(u);
        }
        Some(Self {
            from,
            conjugate,
            transform,
            perm: first.1.to_vec(),
            rotation: first.0.rotation,
            count: flips.len(),
        })
    }

    /// The up k-point each down k-point is derived from.
    pub fn source(&self, down: usize) -> usize {
        self.from[down]
    }

    /// The coefficient matrices of the down blocks from those of the up blocks.
    pub fn coefficients(&self, up: &[Matrix<R>]) -> Vec<Matrix<R>> {
        (0..self.from.len())
            .map(|r| {
                let c = &self.transform[r] * &up[self.from[r]];
                if self.conjugate[r] {
                    c.map(|z| z.conj())
                } else {
                    c
                }
            })
            .collect()
    }

    /// The down-channel matrices (Fock) from the up-channel ones.
    pub fn matrices(&self, up: &[Matrix<R>]) -> Vec<Matrix<R>> {
        (0..self.from.len())
            .map(|r| {
                let f = &self.transform[r] * &up[self.from[r]] * self.transform[r].adjoint();
                if self.conjugate[r] {
                    f.map(|z| z.conj())
                } else {
                    f
                }
            })
            .collect()
    }
}
