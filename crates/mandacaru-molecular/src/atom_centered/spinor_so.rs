//! The spin-orbit operator of the scalar-relativistic (ZORA) atom-centered engine.
//!
//! The ZORA Hamiltonian is `H = (sigma . p) K (sigma . p) + V` with `K = c^2 / (2 c^2 - V) = k / 2`
//! and the superposed free-atom potential `V` of the scalar kernel (`Engine::kernel`, `k = 1 / (1 -
//! V / 2 c^2)`). The Dirac identity `(sigma . A)(sigma . B) = A . B + i sigma . (A x B)` splits it
//! into the scalar kinetic operator `p . K p` (the engine's `kinetic`) and
//! `H_so = sigma . (grad K x p)`, with `grad K = k^2 grad V / (4 c^2)`. For a central potential
//! this is `(k^2 / 4 c^2) (V' / r) sigma . L`, the Breit-Pauli spin-orbit term `(1 / 2 c^2)
//! (V' / r) S . L` at `k = 1`. Its matrix is `sigma_c x (-i A_c)` with the real antisymmetric
//! `A_c[a, b] = int phi_a (grad K x grad phi_b)_c`.
use super::engine::{column_scaled, Engine};
use mandacaru_basis::zora_source_hessian;
use mandacaru_math::gemm::real_product;
use mandacaru_models::grid_xc::GridReal;
use nalgebra::DMatrix;
use rayon::prelude::*;

impl<R: GridReal> Engine<R> {
    /// The Hessian `d_i d_j V_b` of each atom's free-atom potential at point `g` (empty when the
    /// basis is nonrelativistic).
    pub fn zora_hessians(&self, g: usize) -> Vec<[[f64; 3]; 3]> {
        if self.kernel.is_empty() {
            return vec![];
        }
        let p = self.grid.points[g];
        self.zora
            .iter()
            .zip(&self.grid.centers)
            .map(|(v, c)| {
                v.as_ref()
                    .map_or([[0.; 3]; 3], |v| zora_source_hessian(v, p, *c))
            })
            .collect()
    }
    /// The real antisymmetric matrices `A_x, A_y, A_z` (atomic orbitals) of the ZORA spin-orbit
    /// operator `sum_c sigma_c x (-i A_c)`, or `None` for a nonrelativistic basis.
    pub fn spin_orbit_channels(&self) -> Option<[DMatrix<R>; 3]> {
        if self.kernel.is_empty() {
            return None;
        }
        let n = self.grid.len();
        let slope: Vec<[R; 3]> = (0..n)
            .into_par_iter()
            .map(|g| {
                let mut v = [0f64; 3];
                for atom in self.zora_gradients(g) {
                    for k in 0..3 {
                        v[k] += atom[k];
                    }
                }
                let k = self.kernel[g];
                let scale = k * k * R::constant(0.5 / mandacaru_basis::TWO_C2);
                v.map(|x| scale * R::constant(x))
            })
            .collect();
        let weighted = |axis: usize| -> Vec<R> {
            slope
                .iter()
                .zip(&self.grid.weight)
                .map(|(s, w)| s[axis] * *w)
                .collect()
        };
        let [wx, wy, wz] = [weighted(0), weighted(1), weighted(2)];
        let phi = self.phi();
        let part = |w: &[R], axis: usize| {
            real_product(&column_scaled(phi, w), &self.dphi()[axis].transpose())
        };
        // (grad K x grad phi)_x = K_y d_z phi - K_z d_y phi, and cyclically.
        let channels = [
            part(&wy, 2) - part(&wz, 1),
            part(&wz, 0) - part(&wx, 2),
            part(&wx, 1) - part(&wy, 0),
        ];
        let half = R::constant(0.5);
        Some(channels.map(|r| (&r - r.transpose()) * half))
    }
}
