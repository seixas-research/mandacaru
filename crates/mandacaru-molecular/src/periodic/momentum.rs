//! The two-body tensor of k-space Bloch orbitals without the elements that break crystal-momentum
//! conservation ([`MomentumBlocks`]).
//!
//! A Bloch orbital of the k-space model is built in one momentum block of the Bloch sums and
//! stays in it: the point-group symmetrization rotates a degenerate cluster only among the
//! orbitals of one momentum
//! ([`symmetrize_degenerate_blocks`](super::symmetry::symmetrize_degenerate_blocks)), so the
//! momentum label the pools carry is the orbital's true momentum. The selection is nonetheless
//! read from the orbitals the tensor is built on, not from the labels: the weight of each orbital
//! in each block of the Bloch sums is its support ([`BlochBasis::blocks`]), and an orbital with
//! support on more than one momentum is refused. The tensor is the full transform's on every
//! allowed element, bit for bit, and zero elsewhere.
use crate::real::MolecularReal;
use crate::transform;
use crate::two_body::TwoBody;
use mandacaru_algebra::MomentumBlocks;
#[cfg(test)]
use mandacaru_math::C64;
use mandacaru_math::{Context, Error, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

/// The weight (squared amplitude) in a momentum block at or below which an orbital has none
/// there. An orbital of one momentum leaks about 1e-32 of weight into the other blocks (the
/// roundoff of a unitary rotation); an orbital that mixed two momenta would have weights of order
/// one. A floor far below the weights that matter and above the roundoff keeps the selection
/// exact.
const SUPPORT_FLOOR: f64 = 1e-24;

/// The Bloch sums of a supercell.
pub(crate) struct BlochBasis<'a, R: MolecularReal = f64> {
    /// The mesh extents.
    pub mesh: [usize; 3],
    /// The Bloch sums (columns over the orthonormal frame, unitary).
    pub sums: &'a DMatrix<Complex<R>>,
    /// The mesh point of a column of `sums`, as the flat index
    /// `(q0 * mesh[1] + q1) * mesh[2] + q2`.
    pub momentum_of: &'a dyn Fn(usize) -> usize,
}

impl<R: MolecularReal> BlochBasis<'_, R> {
    /// The selection rule of the Bloch `orbitals` (columns over the orthonormal frame): the
    /// weight of orbital `p` on mesh point `k` is the squared norm of its amplitudes on the
    /// columns of the Bloch sums that belong to `k`. An orbital of two momenta (a rotation
    /// that mixed them) raises: the labels of the pools would not be its momentum.
    pub(crate) fn blocks(&self, orbitals: &DMatrix<Complex<R>>) -> Result<MomentumBlocks> {
        let points = self.mesh.iter().product::<usize>();
        let amplitudes = self.sums.adjoint() * orbitals;
        // The leakage of a unitary rotation is the square of the scalar's rounding: the floor
        // is the one entered at float64, and never below 64 of those squares.
        let floor = R::constant(SUPPORT_FLOOR).larger(R::EPS * R::EPS * R::constant(64.));
        let mut support = Vec::with_capacity(orbitals.ncols());
        for p in 0..orbitals.ncols() {
            let mut weight = vec![R::ZERO; points];
            for (column, amplitude) in amplitudes.column(p).iter().enumerate() {
                if let Some(slot) = weight.get_mut((self.momentum_of)(column)) {
                    *slot += amplitude.norm_sqr();
                }
            }
            let heaviest = weight
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_order(*b.1))
                .map_or(0, |(k, _)| k);
            support.push(
                (0..points)
                    .filter(|&k| k == heaviest || weight[k] > floor)
                    .collect::<Vec<usize>>(),
            );
        }
        if let Some(mixed) = support.iter().position(|s| s.len() > 1) {
            return Err(Error::Invalid(format!(
                "Bloch orbital {mixed} has weight on {} crystal momenta: a k-space orbital must \
                 keep the momentum it was taken at",
                support[mixed].len()
            )));
        }
        // Every support holds its heaviest point, and only that one now.
        MomentumBlocks::new(self.mesh, support.into_iter().map(|s| s[0]).collect())
    }

    /// The two-body tensor of the Bloch `orbitals`, without the elements their momenta forbid.
    pub(crate) fn two_electron(
        &self,
        ctx: &Context,
        eri: &crate::integrals::Eri<R>,
        orbitals: &DMatrix<Complex<R>>,
    ) -> Result<TwoBody<R>> {
        let blocks = self.blocks(orbitals)?;
        transform::two_electron_in_blocks(ctx, eri, orbitals, &blocks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The mesh point of a Bloch sum: column `c` of the sums is mesh point `c`.
    fn own_point(column: usize) -> usize {
        column
    }

    /// The Bloch sums of two mesh points over a two-column frame: each column is one momentum.
    fn two_point_basis(sums: &DMatrix<C64>) -> BlochBasis<'_> {
        BlochBasis {
            mesh: [2, 1, 1],
            sums,
            momentum_of: &own_point,
        }
    }

    /// An orbital with weight on two momenta raises by name, and an orbital of one momentum is
    /// read at that momentum.
    #[test]
    fn an_orbital_on_two_momenta_is_refused_by_name() {
        let sums = DMatrix::<C64>::identity(2, 2);
        let basis = two_point_basis(&sums);
        let h = std::f64::consts::FRAC_1_SQRT_2;
        // Column 0 is the standing wave of both momenta, column 1 the second momentum alone.
        let mixed = DMatrix::from_fn(2, 2, |r, c| {
            let amplitude = if c == 1 { f64::from(r == 1) } else { h };
            C64::new(amplitude, 0.)
        });
        let message = basis.blocks(&mixed).unwrap_err().to_string();
        assert!(
            message.contains("Bloch orbital 0 has weight on 2 crystal momenta"),
            "{message}"
        );
        // Swapping the momenta of the columns is still pure: each column keeps one momentum.
        let pure = DMatrix::from_fn(2, 2, |r, c| C64::new(f64::from(u8::from(r + c == 1)), 0.));
        let blocks = basis.blocks(&pure).unwrap();
        assert_eq!(blocks.orbitals(), 2);
        // Orbital 0 is at k = 1 and orbital 1 at k = 0: `k_0 + k_0 = k_1 + k_1` on a mesh of two.
        assert!(blocks.allows(0, 0, 1, 1) && !blocks.allows(0, 0, 0, 1));
    }
}
