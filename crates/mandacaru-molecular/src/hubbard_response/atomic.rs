//! The coupled-perturbed operator of an all-electron atom-centered reference: the orbital-energy
//! gaps plus the exact second derivative of the energy along a change of the density matrix,
//! formed on the grid of the SCF itself. The Hartree matrix of the changed density is the
//! multipole map of the SCF (linear in the density) and the exchange-correlation change is the
//! point kernel of [`crate::atom_centered::kernel`] on the same points and weights, so the
//! operator re-converges every potential the shifted SCF does, with no difference of SCFs and no
//! second (uniform) grid. The `+U` part is the shell kernel of [`crate::excitations::hubbard`].
//!
//! The amplitudes `y` of a channel (index `i * v + a`) rotate the occupied orbitals towards the
//! empty ones; the density change of that spin is `C_o y C_v^T + (.)^T` in the orthonormal frame,
//! `L (.) L^T` in the atomic orbitals (`L` the Loewdin matrix of the SCF), and the Fock change is
//! `L^T (J + K_s) L` projected on the same pairs.
use crate::excitations::hubbard::{HubbardKernel, Mode};
use crate::excitations::response::partition_stationary_real;
use crate::integrals::MolecularIntegrals;
use crate::invalid;
use crate::real::MolecularReal;
use crate::scf::MeanField;
use mandacaru_math::Result;
use mandacaru_models::spin::SpinRep;
use nalgebra::DMatrix;

/// One spin channel: its canonical orbitals (occupied first) and their counts.
struct Channel<R: MolecularReal> {
    orbitals: DMatrix<R>,
    o: usize,
    v: usize,
}

pub(super) struct Atomic<'a, R: MolecularReal> {
    integrals: &'a MolecularIntegrals<R>,
    channels: Vec<Channel<R>>,
    delta: Vec<R>,
    kernel: crate::atom_centered::kernel::XcKernel<R>,
    hubbard: Option<HubbardKernel<R>>,
}

impl<'a, R: MolecularReal> Atomic<'a, R> {
    /// The operator of the converged Kohn-Sham state `ground_state` (restricted closed shell or
    /// unrestricted) of the integrals, which carry an atom-centered engine.
    pub(super) fn new(
        integrals: &'a MolecularIntegrals<R>,
        ground_state: &MeanField<R>,
        functional: &str,
    ) -> Result<Self> {
        let engine = integrals
            .atomic
            .as_ref()
            .ok_or_else(|| invalid("the integrals carry no atom-centered engine"))?;
        let m = integrals.m();
        let restricted = ground_state.method == SpinRep::Restricted;
        let spins = if restricted { 1 } else { 2 };
        let focks = integrals
            .kohn_sham_fock(functional, &ground_state.densities)?
            .0;
        let mut channels = Vec::with_capacity(spins);
        let mut delta = Vec::new();
        for s in 0..spins {
            let o = ground_state.particles[s];
            let density = ground_state.densities[s].map(|z| z.re);
            let fock = focks[s].map(|z| z.re);
            let (energies, orbitals) = partition_stationary_real(&fock, &density, o, "its")?;
            let v = m - o;
            for i in 0..o {
                for a in o..m {
                    delta.push(energies[a] - energies[i]);
                }
            }
            channels.push(Channel { orbitals, o, v });
        }
        let l = &integrals.lowdin;
        let ao: Vec<DMatrix<R>> = ground_state
            .densities
            .iter()
            .map(|d| l * d.map(|z| z.re) * l.transpose())
            .collect();
        let kernel = engine.xc_kernel(functional, &ao)?;
        let hubbard = integrals.hubbard().map(|model| {
            let chans: Vec<(&DMatrix<R>, usize)> =
                channels.iter().map(|c| (&c.orbitals, c.o)).collect();
            HubbardKernel::new(model, &chans)
        });
        Ok(Self {
            integrals,
            channels,
            delta,
            kernel,
            hubbard,
        })
    }

    /// Per spin channel: its orbitals (columns, occupied first) and the counts `(o, v)`.
    pub(super) fn spaces(&self) -> Vec<(DMatrix<R>, usize, usize)> {
        self.channels
            .iter()
            .map(|c| (c.orbitals.clone(), c.o, c.v))
            .collect()
    }

    /// The orbital-energy gaps, one per amplitude, channels in order.
    pub(super) fn delta(&self) -> &[R] {
        &self.delta
    }

    /// `(A + B) y` of the columns of `block`.
    pub(super) fn sum(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        let engine = self
            .integrals
            .atomic
            .as_ref()
            .ok_or_else(|| invalid("the integrals carry no atom-centered engine"))?;
        let l = &self.integrals.lowdin;
        let lt = l.transpose();
        let restricted = self.channels.len() == 1;
        let sizes: Vec<usize> = self.channels.iter().map(|c| c.o * c.v).collect();
        let mut out = DMatrix::<R>::zeros(block.nrows(), block.ncols());
        for column in 0..block.ncols() {
            let mut offset = 0;
            let mut ys = Vec::with_capacity(self.channels.len());
            let mut changes = Vec::with_capacity(self.channels.len());
            for (c, &size) in self.channels.iter().zip(&sizes) {
                let y = DMatrix::from_fn(c.o, c.v, |i, a| block[(offset + i * c.v + a, column)]);
                offset += size;
                let (co, cv) = (c.orbitals.columns(0, c.o), c.orbitals.columns(c.o, c.v));
                let d = co * &y * cv.transpose();
                let orthonormal = &d + d.transpose();
                changes.push(l * orthonormal * &lt);
                ys.push(y);
            }
            let total = if restricted {
                &changes[0] * R::constant(2.)
            } else {
                &changes[0] + &changes[1]
            };
            let hartree = engine.hartree_matrix(&total)?;
            let xc = if restricted {
                self.kernel.apply(engine, [&changes[0], &changes[0]])?
            } else {
                self.kernel.apply(engine, [&changes[0], &changes[1]])?
            };
            let mut parts: Vec<DMatrix<R>> = Vec::with_capacity(self.channels.len());
            for (s, c) in self.channels.iter().enumerate() {
                let fock = &lt * (&hartree + &xc[s]) * l;
                let (co, cv) = (c.orbitals.columns(0, c.o), c.orbitals.columns(c.o, c.v));
                parts.push(co.transpose() * fock * cv);
            }
            if let Some(hubbard) = &self.hubbard {
                let mode = if restricted {
                    Mode::Singlet
                } else {
                    Mode::Unrestricted
                };
                let extra = hubbard.apply(&self.integrals.context, mode, &ys, false)?;
                for (part, add) in parts.iter_mut().zip(&extra) {
                    *part += add;
                }
            }
            let mut offset = 0;
            for ((c, part), y) in self.channels.iter().zip(&parts).zip(&ys) {
                for i in 0..c.o {
                    for a in 0..c.v {
                        let k = offset + i * c.v + a;
                        out[(k, column)] = self.delta[k] * y[(i, a)] + part[(i, a)];
                    }
                }
                offset += c.o * c.v;
            }
        }
        Ok(out)
    }
}
