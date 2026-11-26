//! The Pauli components of a spinor matrix, shared by the crystal and molecular spinor engines.
//!
//! A spinor state has four density channels in the Pauli basis: the charge `n` and the
//! magnetization `m = (m_x, m_y, m_z)`. [`component`] gives the component `D_a` of a `2m x 2m`
//! spinor density matrix, whose densities are the four channels, and [`assemble_into`] the
//! `2m x 2m` operator of four channel matrices, its adjoint. The exchange-correlation of the four
//! channels takes no spin frame: the gradient reduction of LDA, PBE, their rVV10 forms and HSE06
//! ([`super::noncollinear_xc`], RD3.24 NC-1 to NC-4 and NC-6), and its four-branch extension for
//! the meta-GGA ([`super::noncollinear_meta`], NC-5), exact for a collinear state and smooth at
//! every node of `m`.
use nalgebra::DMatrix;
use num_complex::Complex64 as C64;

/// The Pauli component `D_a` (`m x m`) of a `2m x 2m` spinor matrix (alpha block first):
/// `D_0 = D_aa + D_bb`, `D_x = D_ab + D_ba`, `D_y = i (D_ab - D_ba)`, `D_z = D_aa - D_bb`.
pub fn component(d: &DMatrix<C64>, m: usize, a: usize) -> DMatrix<C64> {
    DMatrix::from_fn(m, m, |i, j| match a {
        0 => d[(i, j)] + d[(m + i, m + j)],
        1 => d[(i, m + j)] + d[(m + i, j)],
        2 => C64::i() * (d[(i, m + j)] - d[(m + i, j)]),
        _ => d[(i, j)] - d[(m + i, m + j)],
    })
}

/// Adds `sum_a sigma_a x V_a` to the `2m x 2m` operator `h` for the channel matrices `channels`
/// (`m x m`; one channel is the charge alone, four are `0, x, y, z`), the adjoint of
/// [`component`]: `tr(D h) = sum_a tr(D_a V_a)`.
pub fn assemble_into(h: &mut DMatrix<C64>, channels: &[DMatrix<C64>], m: usize) {
    for (a, v) in channels.iter().enumerate() {
        for i in 0..m {
            for j in 0..m {
                let value = v[(i, j)];
                match a {
                    0 => {
                        h[(i, j)] += value;
                        h[(m + i, m + j)] += value;
                    }
                    1 => {
                        h[(i, m + j)] += value;
                        h[(m + i, j)] += value;
                    }
                    2 => {
                        h[(i, m + j)] -= C64::i() * value;
                        h[(m + i, j)] += C64::i() * value;
                    }
                    _ => {
                        h[(i, j)] += value;
                        h[(m + i, m + j)] -= value;
                    }
                }
            }
        }
    }
}
