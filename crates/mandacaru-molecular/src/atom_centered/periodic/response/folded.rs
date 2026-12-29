//! The response of the whole mesh, for the excited-state gradient, solved on the irreducible
//! points of the space group. The densities of one excited state break the group, but the matrices
//! `A` and `B` of the response do not: their rows are formed on the irreducible transitions of
//! the solid built on the group ([`super::ibz`]), the matrices are carried back to every
//! transition of the mesh and then rotated from the images `Theta^tau g psi_k` to the orbitals the
//! whole-mesh state holds (a unitary within the occupied and within the empty bands of a point).
use super::{ibz, Element, Kept, Matrix, Request, Solid, State};
use crate::atom_centered::periodic::solid::SpinorState;
use crate::real::MolecularReal;
use mandacaru_math::Result;
use num_complex::Complex;

/// `|U^+ U - 1|` of the change of bands, per type: above it the two solids do not hold the same
/// bands (a degenerate level cut by the band window) and the response is solved on the mesh.
fn unitary<R: MolecularReal>(u: &Matrix<R>) -> bool {
    let limit = R::constant(1e-6).larger(R::constant(1e4) * R::EPS);
    let defect = u.adjoint() * u - Matrix::<R>::identity(u.ncols(), u.ncols());
    defect.iter().all(|z| z.re.hyp(z.im) <= limit)
}

impl<R: MolecularReal> Solid<R> {
    /// Whether `sub`, the solid on the space group, solves fewer points than this mesh.
    fn reduces(&self, sub: &Solid<R>) -> bool {
        sub.kpoints.len() < self.kpoints.len() && sub.symmetry_table().is_some()
    }

    /// The index in this solid of the point at `fraction` (modulo the reciprocal lattice).
    fn mesh_point(&self, fraction: [f64; 3]) -> Option<usize> {
        self.kpoints.iter().position(|k| {
            (0..3).all(|i| {
                let d = k.fraction[i] - fraction[i];
                (d - d.round()).abs() < 1e-8
            })
        })
    }

    /// The response of a collinear state on the points of `sub`, as the whole-mesh solution
    /// (`None`: solve it on the mesh).
    pub(super) fn response_on_group(
        &self,
        sub: &Solid<R>,
        state: &State<R>,
        functional: &str,
        request: &Request,
    ) -> Result<Option<Kept<R>>> {
        if !self.reduces(sub) || state.solvation.is_some() {
            return Ok(None);
        }
        let reduced = self.restricted(sub, state)?;
        let mut kept = None;
        sub.response_keeping(&reduced, functional, request, Some(&mut kept))?;
        Ok(kept.and_then(|k| {
            self.in_the_bands(
                sub,
                (&state.coefficients, &reduced.coefficients),
                request,
                k,
            )
        }))
    }

    /// [`Self::response_on_group`] of a spinor state.
    pub(super) fn response_spinor_on_group(
        &self,
        sub: &Solid<R>,
        state: &SpinorState<R>,
        functional: &str,
        request: &Request,
    ) -> Result<Option<Kept<R>>> {
        if !self.reduces(sub) || state.solvation.is_some() {
            return Ok(None);
        }
        let Some(index) = sub
            .kpoints
            .iter()
            .map(|k| self.mesh_point(k.fraction))
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(None);
        };
        // The response reads the bands, their exchange and the pair-sum reach alone.
        let reduced = SpinorState {
            coefficients: index
                .iter()
                .map(|&k| state.coefficients[k].clone())
                .collect(),
            occupations: index
                .iter()
                .map(|&k| state.occupations[k].clone())
                .collect(),
            eigenvalues: index
                .iter()
                .map(|&k| state.eigenvalues[k].clone())
                .collect(),
            hartree: vec![],
            potential: vec![],
            flux: vec![],
            energy_density: vec![],
            adjoint_density: vec![],
            tau: vec![],
            total_gradient: vec![],
            solvation: None,
            ..*state
        };
        let mut kept = None;
        sub.response_spinor_keeping(&reduced, functional, request, Some(&mut kept))?;
        Ok(kept.and_then(|k| {
            self.in_the_bands(
                sub,
                (&state.coefficients, &reduced.coefficients),
                request,
                k,
            )
        }))
    }

    /// The solution `kept` in the images of the bands of `sub`, rotated into the bands
    /// `coefficients.0` of this mesh and ordered as the response of the whole mesh orders its
    /// transitions (channel, point, occupied, empty).
    fn in_the_bands(
        &self,
        sub: &Solid<R>,
        (own, irreducible): (&[Matrix<R>], &[Matrix<R>]),
        request: &Request,
        kept: Kept<R>,
    ) -> Option<Kept<R>> {
        let unfold = ibz::Unfold::new(sub, request.mesh_points)?;
        let (nk, np) = (self.kpoints.len(), unfold.points.len());
        let channels = own.len() / nk;
        let sources = sub.kpoints.len();
        if np != nk {
            return None;
        }
        let nu = kept.elements.len();
        // The images of each point, `(i, a)` in the order of the elements.
        let mut images: Vec<Vec<usize>> = vec![vec![]; channels * np];
        for (e, el) in kept.elements.iter().enumerate() {
            images[el.block].push(e);
        }
        let mut t = Matrix::<R>::zeros(nu, nu);
        let mut elements = Vec::with_capacity(nu);
        let mut taken = vec![false; channels * np];
        for c in 0..channels {
            for k in 0..nk {
                let p = (0..np).find(|&p| self.mesh_point(unfold.fraction_of(p)) == Some(k))?;
                let block = c * np + p;
                if std::mem::replace(&mut taken[block], true) {
                    return None;
                }
                let list = &images[block];
                let at = elements.len();
                if list.is_empty() {
                    continue;
                }
                // The occupied and empty windows of the point: its transitions are their product.
                let o = list.iter().map(|&e| kept.elements[e].i).max()? + 1;
                let top = list.iter().map(|&e| kept.elements[e].a).max()? + 1;
                if list.len() != o * (top - o) {
                    return None;
                }
                let point = &unfold.points[p];
                let w = unfold.carried(
                    point.source,
                    &irreducible[c * sources + point.source],
                    point.op,
                    point.reverse,
                )?;
                let mine = &own[c * nk + k];
                let s = self.overlap_k(k);
                let sw = if mine.nrows() == 2 * self.m() {
                    super::super::spinor_exchange::doubled(s) * &w
                } else {
                    s * &w
                };
                let u = mine.adjoint() * sw;
                let occupied = u.view((0, 0), (o, o)).into_owned();
                let empty = u.view((o, o), (top - o, top - o)).into_owned();
                if !unitary(&occupied) || !unitary(&empty) {
                    return None;
                }
                for i in 0..o {
                    for a in o..top {
                        let row = at + i * (top - o) + (a - o);
                        for &e in list {
                            let el = &kept.elements[e];
                            t[(row, e)] = occupied[(i, el.i)].conj() * empty[(a - o, el.a - o)];
                        }
                        elements.push(Element {
                            block: c * nk + k,
                            i,
                            a,
                            flip: false,
                            channel: c,
                        });
                    }
                }
            }
        }
        if elements.len() != nu {
            return None;
        }
        let conj = |m: &Matrix<R>| m.map(|z: Complex<R>| z.conj());
        Some(Kept {
            elements,
            a: &t * kept.a * t.adjoint(),
            b: &t * kept.b * t.transpose(),
            energies: kept.energies,
            x: &t * kept.x,
            y: conj(&t) * kept.y,
        })
    }
}
