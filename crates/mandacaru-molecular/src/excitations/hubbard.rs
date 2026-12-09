//! The +U part of the response kernel: the energy is quadratic in the shell occupations
//! `n_s = Q^T D_s Q` (Dudarev and Liechtenstein), so its kernel is the constant linear map of the
//! occupation change to the potential change (`MolecularHubbard::shell_linear`), carried to the
//! occupied-empty blocks by the shell projections of each spin's canonical orbitals. The
//! antisymmetric (`A - B`) channel is the same map at an imaginary Hermitian occupation change.
//!
//! The projections, the shell occupation changes (`shell_linear`, whose real-harmonics algebra is
//! the generic `mandacaru_models::hubbard`) and their products all run in `R`.
use super::invalid;
use crate::hubbard::MolecularHubbard;
use crate::real::MolecularReal;
use mandacaru_math::{Context, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

/// How the spin channels of a trial vector map onto the shell occupations.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    /// A closed shell, equal changes of both spins (one restricted occupation change).
    Singlet,
    /// A closed shell, opposite changes of the two spins.
    Triplet,
    /// Two independent spin channels.
    Unrestricted,
}

/// The shell projections of one spin channel: `C_o^T Q` and `C_v^T Q` per shell.
struct Projections<R: MolecularReal> {
    shells: Vec<(DMatrix<R>, DMatrix<R>)>,
}

pub(super) struct HubbardKernel<R: MolecularReal = f64> {
    model: MolecularHubbard,
    /// One per channel of the trial vector (one for a closed shell, two unrestricted).
    channels: Vec<Projections<R>>,
}

impl<R: MolecularReal> HubbardKernel<R> {
    /// The kernel for the canonical orbitals `orbitals` (orthonormal frame) of each channel, with
    /// `o` occupied orbitals each.
    pub(super) fn new(model: &MolecularHubbard, channels: &[(&DMatrix<R>, usize)]) -> Self {
        let shells: Vec<DMatrix<R>> = model.shells.iter().map(|s| s.q.map(R::constant)).collect();
        let channels = channels
            .iter()
            .map(|(c, o)| {
                let (co, cv) = (c.columns(0, *o), c.columns(*o, c.ncols() - *o));
                Projections {
                    shells: shells
                        .iter()
                        .map(|q| (co.transpose() * q, cv.transpose() * q))
                        .collect(),
                }
            })
            .collect();
        Self {
            model: model.clone(),
            channels,
        }
    }
    /// The +U kernel of the trial blocks `ys` (one per channel), symmetric (`antisymmetric =
    /// false`: the `A + B` channel) or antisymmetric (`A - B`), in `mode`.
    pub(super) fn apply(
        &self,
        ctx: &Context,
        mode: Mode,
        ys: &[DMatrix<R>],
        antisymmetric: bool,
    ) -> Result<Vec<DMatrix<R>>> {
        let wanted = if mode == Mode::Unrestricted { 2 } else { 1 };
        if ys.len() != wanted || self.channels.len() != wanted {
            return Err(invalid("the +U kernel and its trial blocks disagree"));
        }
        let mut out: Vec<DMatrix<R>> = ys
            .iter()
            .map(|y| DMatrix::zeros(y.nrows(), y.ncols()))
            .collect();
        let sign = if antisymmetric { -R::ONE } else { R::ONE };
        let lift = |x: &DMatrix<R>| {
            x.map(|v| {
                if antisymmetric {
                    Complex::new(R::ZERO, v)
                } else {
                    Complex::new(v, R::ZERO)
                }
            })
        };
        for (index, shell) in self.model.shells.iter().enumerate() {
            let change = |c: usize| {
                let (po, pv) = &self.channels[c].shells[index];
                let d = po.transpose() * &ys[c] * pv;
                &d + d.transpose() * sign
            };
            let changes: Vec<DMatrix<Complex<R>>> = match mode {
                Mode::Singlet => vec![lift(&change(0))],
                Mode::Triplet => {
                    let d = change(0);
                    vec![lift(&d), lift(&(-&d))]
                }
                Mode::Unrestricted => vec![lift(&change(0)), lift(&change(1))],
            };
            let potentials = self.model.shell_linear(ctx, shell, &changes)?;
            for (c, block) in out.iter_mut().enumerate() {
                let (po, pv) = &self.channels[c].shells[index];
                let part = potentials[c].map(|z| if antisymmetric { z.im } else { z.re });
                *block += po * part * pv.transpose();
            }
        }
        Ok(out)
    }
}
