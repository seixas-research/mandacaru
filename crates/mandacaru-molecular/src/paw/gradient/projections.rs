//! The projections `C = <chi | p>` of the basis on the projectors of every atom
//! and the force they carry.
//!
//! `C[a', q]` integrates the basis function `a'` with the projector `q` of atom
//! `a` on a sphere around `a`. The sphere moves with `a` and the function with
//! its own atom, so the translation-invariance (ownership) identity gives
//! `dC[a', q] / dR_X = (delta_{X,a} - delta_{X,atom(a')}) G[a', q]` with
//! `G = <grad chi_a' | p_q>` on the same rule. Every energy term that depends on
//! the geometry through `C` is a matrix `Gamma = dE / dC` contracted with `G`.
use super::{
    super::{projection, projection_points, scalar_spheres, ProjectorSphere, Setup},
    compensation::{Channel, Moments},
    Occupied,
};
use crate::{invalid, real::MolecularReal, MolecularIntegrals};
use mandacaru_basis::RadialMemo;
use mandacaru_math::{product, Error, Result};
use mandacaru_models::grid_xc::chunked_sum;
use nalgebra::{DMatrix, DVector};

/// The symmetric part of a table matrix of the setup (float64), to be rounded once by the caller.
fn sym(m: &DMatrix<f64>) -> DMatrix<f64> {
    (m + m.transpose()) * 0.5
}
/// `C` of every atom (the setup's projections, float64 tables) and `C^T a_i` of every occupied
/// orbital in the calculation's scalar.
pub(super) fn project<R: MolecularReal>(
    setup: &Setup,
    integrals: &MolecularIntegrals<R>,
    occupied: &[Occupied<R>],
) -> Result<(Vec<DMatrix<f64>>, Vec<Vec<DVector<R>>>)> {
    let positions = integrals.geometry.positions();
    let matrices = if let Some(stored) = integrals
        .corrections
        .as_ref()
        .and_then(|c| c.projections.as_ref())
    {
        stored.clone()
    } else {
        let mut matrices = Vec::new();
        for (a, &s) in setup.atoms.iter().enumerate() {
            matrices.push(projection(
                &integrals.context,
                &integrals.basis,
                &setup.species[s],
                &setup.species_terms[s],
                positions[a],
            )?);
        }
        matrices
    };
    let mut projected = Vec::new();
    for c in &matrices {
        let lifted = c.map(R::constant);
        projected.push(
            occupied
                .iter()
                .map(|o| lifted.transpose() * DVector::from_column_slice(&o.ao))
                .collect(),
        );
    }
    Ok((matrices, projected))
}

/// `G^axis[atom][a', q]`, the derivative samples of the projections.
///
/// The unit of work is one projector sphere of one atom. A projector belongs to one sphere, and
/// `G[a', q]` only receives the points of the sphere of `q`, in the order of that sphere's own
/// rule, so a sphere's task gives each element of its columns the sum it always had; the columns
/// are copied into place. The samples are the quadrature of the basis functions' gradients
/// against the projectors (the setup's tables, float64, like `C` itself), rounded once into the
/// matrices.
pub(super) fn derivative_samples<R: MolecularReal>(
    setup: &Setup,
    integrals: &MolecularIntegrals<R>,
) -> Result<Vec<[DMatrix<R>; 3]>> {
    let m = integrals.m();
    let positions = integrals.geometry.positions();
    let n_atoms = setup.atoms.len();
    let spheres: Vec<Vec<ProjectorSphere<'_>>> = setup
        .atoms
        .iter()
        .map(|&s| scalar_spheres(&setup.species[s], &setup.species_terms[s]))
        .collect();
    // The `3 k m` numbers of sphere `sphere` of atom `a` (`k` columns): `[axis][column][a']`.
    let compute_sphere = |a: usize, sphere: usize| -> Result<Vec<f64>> {
        let s = setup.atoms[a];
        let species = &setup.species[s];
        let terms = &setup.species_terms[s];
        let p = terms.projectors.len();
        let entries = &spheres[a][sphere].entries;
        let k = entries.len();
        let mut slot = vec![usize::MAX; p];
        for (j, entry) in entries.iter().enumerate() {
            slot[entry.0] = j;
        }
        let mut samples = vec![0.; 3 * k * m];
        let r_proj_max = species
            .channels
            .iter()
            .map(|ch| ch.radius.max(species.local_radius))
            .fold(0.0f64, f64::max);
        let active_orbitals: Vec<(usize, f64)> = integrals
            .basis
            .orbitals
            .iter()
            .enumerate()
            .filter_map(|(i, orbital)| {
                let r_cut = match &orbital.radial {
                    mandacaru_basis::Radial::Tabulated(table) => {
                        *table.knots.as_slice().last().unwrap_or(&f64::INFINITY)
                    }
                    _ => f64::INFINITY,
                };
                let d = super::super::distance(positions[a], orbital.center);
                if d <= r_proj_max + r_cut {
                    Some((
                        i,
                        if r_cut.is_finite() {
                            r_cut * r_cut
                        } else {
                            f64::INFINITY
                        },
                    ))
                } else {
                    None
                }
            })
            .collect();

        let mut memo = RadialMemo::default();
        projection_points(
            std::slice::from_ref(&spheres[a][sphere]),
            terms.projectors.len(),
            |offset, target| {
                // `projection_points` zero-fills `target` at every point and sets only the
                // entries of the one sphere it is given, which are the entries `slot` numbers
                // (`scalar_spheres` gives a sphere the projectors of its channel, each once and
                // below `p`), so a nonzero target always has a column here. The check turns a
                // broken invariant into an error instead of an index past the samples.
                let mut active_targets: Vec<(usize, f64)> = Vec::new();
                for (q, &t) in target.iter().enumerate() {
                    if t != 0. {
                        if slot[q] == usize::MAX {
                            return Err(invalid(format!(
                                "projector {q} has a nonzero target outside its sphere"
                            )));
                        }
                        active_targets.push((slot[q], t));
                    }
                }
                if active_targets.is_empty() {
                    return Ok(());
                }
                let point = std::array::from_fn(|i| positions[a][i] + offset[i]);
                for &(i, support2) in &active_orbitals {
                    let orbital = &integrals.basis.orbitals[i];
                    let r2 = (point[0] - orbital.center[0]).powi(2)
                        + (point[1] - orbital.center[1]).powi(2)
                        + (point[2] - orbital.center[2]).powi(2);
                    if r2 > support2 {
                        continue;
                    }
                    let gradient = orbital.gradient_with(point, &mut memo);
                    for &(column, t) in &active_targets {
                        for axis in 0..3 {
                            samples[(axis * k + column) * m + i] += gradient[axis] * t;
                        }
                    }
                }
                Ok(())
            },
        )?;
        Ok(samples)
    };

    // Reserved before the tasks allocate: every sphere's samples are held until they are copied,
    // and an atom's three matrices are built while the later spheres' samples still wait, so the
    // most the function holds at once is all the samples and the widest atom's matrices.
    let (mut samples_bytes, mut widest) = (0usize, 0usize);
    for (around, &s) in spheres.iter().zip(&setup.atoms) {
        let columns: usize = around.iter().map(|sphere| sphere.entries.len()).sum();
        samples_bytes = samples_bytes
            .checked_add(product(&[3, m, columns, 8])?)
            .ok_or(Error::Overflow)?;
        let projectors = setup.species_terms[s].projectors.len();
        widest = widest.max(product(&[3, m, projectors, 8])?);
    }
    let _held = integrals
        .context
        .reserve(samples_bytes.checked_add(widest).ok_or(Error::Overflow)?)?;
    let tasks: Vec<(usize, usize)> = (0..n_atoms)
        .flat_map(|a| (0..spheres[a].len()).map(move |sphere| (a, sphere)))
        .collect();
    let compute_sphere = &compute_sphere;
    let parts = integrals.context.run(|| {
        mandacaru_kernels::runtime::run_tasks(
            tasks
                .iter()
                .map(|&(a, sphere)| move || compute_sphere(a, sphere)),
        )
        .into_iter()
        .collect::<Result<Vec<_>>>()
    })?;
    // The tasks are in atom order, sphere after sphere: an atom's matrices are made when its first
    // sphere is reached and each sphere's samples are freed once copied.
    let mut parts = parts.into_iter();
    let mut out: Vec<[DMatrix<R>; 3]> = Vec::with_capacity(n_atoms);
    for (around, &s) in spheres.iter().zip(&setup.atoms) {
        let p = setup.species_terms[s].projectors.len();
        let mut matrices = [(); 3].map(|_| DMatrix::<R>::zeros(m, p));
        for sphere in around {
            let part = parts
                .next()
                .ok_or_else(|| invalid("a sphere of the projections has no samples"))?;
            let k = sphere.entries.len();
            for (axis, matrix) in matrices.iter_mut().enumerate() {
                for (j, entry) in sphere.entries.iter().enumerate() {
                    for i in 0..m {
                        matrix[(i, entry.0)] = R::constant(part[(axis * k + j) * m + i]);
                    }
                }
            }
        }
        out.push(matrices);
    }
    Ok(out)
}

/// `Pi[atom][orbital]`, the derivative of the energy with respect to the
/// projection of one orbital, for each of the energy terms that depend on `C`.
pub(super) struct Pi<R: MolecularReal = f64> {
    pub potential: Vec<Vec<DVector<R>>>,
    pub overlap: Vec<Vec<DVector<R>>>,
    pub coulomb: Vec<Vec<DVector<R>>>,
    pub exchange: Vec<Vec<DVector<R>>>,
}
pub(super) fn derivatives<R: MolecularReal>(
    setup: &Setup,
    channels: &[Channel<'_, R>],
    moments: &Moments<R>,
    occupied: &[Occupied<R>],
    projected: &[Vec<DVector<R>>],
    hf: bool,
    pair_exchange: bool,
) -> Pi<R> {
    let nocc = occupied.len();
    let nch = channels.len();
    let mut pi = Pi {
        potential: vec![],
        overlap: vec![],
        coulomb: vec![],
        exchange: vec![],
    };
    // Coulomb coefficient of a multipole's moment, and its exchange partner
    // for the orbital pair (i, j).
    let coulomb_coefficient = |a: usize| {
        moments.w[a] + chunked_sum((0..nch).map(|b| moments.usym[(a, b)] * moments.q[b]))
    };
    for (atom, &s) in setup.atoms.iter().enumerate() {
        let terms = &setup.species_terms[s];
        let p = terms.projectors.len();
        let own: Vec<usize> = (0..nch).filter(|&a| channels[a].atom == atom).collect();
        let hp: DMatrix<R> = sym(&if hf {
            terms.coupling.clone()
        } else {
            &terms.coupling + &terms.ks_difference
        })
        .map(R::constant);
        let overlap: DMatrix<R> = sym(&terms.overlap).map(R::constant);
        let blocks: Vec<DMatrix<R>> = own
            .iter()
            .map(|&a| sym(channels[a].block).map(R::constant))
            .collect();
        // One-center Coulomb and exchange factors exist for the Hartree-Fock
        // model only; the Kohn-Sham model has them frozen in its one-body part.
        let factors: Vec<DMatrix<R>> = if hf {
            terms.factors.iter().map(|f| f.map(R::constant)).collect()
        } else {
            vec![]
        };
        let moment: Vec<R> = factors
            .iter()
            .map(|f| {
                chunked_sum((0..nocc).map(|o| {
                    occupied[o].weight * projected[atom][o].dot(&(f * &projected[atom][o]))
                }))
            })
            .collect();
        let (mut potential, mut over, mut coulomb) = (vec![], vec![], vec![]);
        for o in 0..nocc {
            let f = occupied[o].weight;
            let x = &projected[atom][o];
            let mut vp = &hp * x;
            let mut vj = DVector::<R>::zeros(p);
            for (slot, &a) in own.iter().enumerate() {
                vp += &blocks[slot] * x * moments.ionic[a];
                vj += &blocks[slot] * x * coulomb_coefficient(a);
            }
            for (k, factor) in factors.iter().enumerate() {
                vj += factor * x * (R::constant(terms.weights[k]) * moment[k]);
            }
            potential.push(vp * (R::constant(2.) * f));
            over.push((&overlap * x) * (R::constant(-2.) * occupied[o].w_weight));
            coulomb.push(vj * (R::constant(2.) * f));
        }
        pi.potential.push(potential);
        pi.overlap.push(over);
        pi.coulomb.push(coulomb);
    }
    if pair_exchange {
        pi.exchange = exchange_derivatives(setup, channels, moments, occupied, projected, &|s| {
            (
                setup.species_terms[s].factors.clone(),
                setup.species_terms[s].weights.clone(),
            )
        });
    }
    pi
}
/// `Pi` of the exchange form `-1/2 sum_ij [sum_AB K_AB X_A,ij X_B,ij + sum_k w_k X_k,ij^2]`
/// over the occupied pairs of one spin, with the Coulomb coupling `usym` and the grid
/// moments `xw` of `moments` and the one-center factors and weights `one_center(species)`.
pub(super) fn exchange_derivatives<R: MolecularReal>(
    setup: &Setup,
    channels: &[Channel<'_, R>],
    moments: &Moments<R>,
    occupied: &[Occupied<R>],
    projected: &[Vec<DVector<R>>],
    one_center: &dyn Fn(usize) -> (Vec<DMatrix<f64>>, Vec<f64>),
) -> Vec<Vec<DVector<R>>> {
    let nocc = occupied.len();
    let nch = channels.len();
    let coefficient = |a: usize, i: usize, j: usize| {
        chunked_sum((0..nch).map(|b| moments.usym[(a, b)] * moments.xq[(b * nocc + i) * nocc + j]))
            + moments.xw[(a * nocc + i) * nocc + j]
    };
    let mut out = Vec::new();
    for (atom, &s) in setup.atoms.iter().enumerate() {
        let p = projected[atom].first().map_or(0, |x| x.len());
        let own: Vec<usize> = (0..nch).filter(|&a| channels[a].atom == atom).collect();
        let blocks: Vec<DMatrix<R>> = own
            .iter()
            .map(|&a| sym(channels[a].block).map(R::constant))
            .collect();
        let (factors, weights) = one_center(s);
        let factors: Vec<DMatrix<R>> = factors.iter().map(|f| f.map(R::constant)).collect();
        let mut rows = Vec::new();
        for o in 0..nocc {
            let mut vk = DVector::<R>::zeros(p);
            for j in (0..nocc).filter(|&j| occupied[j].spin == occupied[o].spin) {
                for (slot, &a) in own.iter().enumerate() {
                    vk += &blocks[slot] * &projected[atom][j] * coefficient(a, o, j);
                }
                for (k, factor) in factors.iter().enumerate() {
                    let element = projected[atom][o].dot(&(factor * &projected[atom][j]));
                    vk += factor * &projected[atom][j] * (R::constant(weights[k]) * element);
                }
            }
            rows.push(vk * (R::constant(-2.) * occupied[o].weight));
        }
        out.push(rows);
    }
    out
}

/// The force on every atom from the energy's dependence on `C`, given
/// `Pi` of one energy term.
pub(super) fn force<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    occupied: &[Occupied<R>],
    samples: &[[DMatrix<R>; 3]],
    pi: &[Vec<DVector<R>>],
) -> Vec<R> {
    let m = integrals.m();
    let atoms = integrals.geometry.numbers().len();
    let mut out = vec![R::ZERO; 3 * atoms];
    for (a, sample) in samples.iter().enumerate() {
        let p = sample[0].ncols();
        let gamma = DMatrix::from_fn(m, p, |i, q| {
            chunked_sum(occupied.iter().zip(&pi[a]).map(|(o, pi)| o.ao[i] * pi[q]))
        });
        for axis in 0..3 {
            for (i, orbital) in integrals.basis.orbitals.iter().enumerate() {
                let value: R = chunked_sum((0..p).map(|q| gamma[(i, q)] * sample[axis][(i, q)]));
                out[3 * a + axis] += value;
                out[3 * orbital.atom + axis] -= value;
            }
        }
    }
    out
}
