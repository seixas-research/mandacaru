//! The double-group labels of the spinors of a molecule: which character of an Abelian subgroup of
//! the double group each spinor of a generalized Hartree-Fock reference carries, so that the point
//! group prunes the ADAPT pool of a spin-orbit model as it does that of a spin-free one
//! ([`super::irreps`]).
//!
//! A spinor transforms under the lift `U(R) x D(R)` of a rotation: the SU(2) matrix of
//! [`mandacaru_periodic::space_group::double_group::su2`] on the spin, the harmonics' matrix on the
//! functions, and a rotation and its `-R` partner are two elements of the double group that differ
//! by `bar_E = (E, -1)`, the turn by `2 pi`. The lifts of two perpendicular half turns anticommute,
//! so most of the spin-free subgroups of exponent two are not Abelian once lifted; the labels use
//! the Abelian ones that remain: one half turn or one mirror, with the inversion when the point
//! group has it (`C2`, `Cs`, `Ci`, `C2h`). [`DoubleGroup`] confirms it on the chosen subgroup: every
//! spinor irrep of it is one-dimensional, one per element of the point subgroup. The character of
//! a spinor under a lifted half turn or mirror (whose square is `bar_E`) is `+-i`, under the
//! inversion `+-1`.
//!
//! Only the unitary double subgroup is used. Time reversal pairs a spinor with a partner of the
//! complex conjugate character (`+i` with `-i` under a half turn), so a Kramers pair carries
//! opposite characters and a closed shell is totally symmetric; it is not itself a pruning
//! symmetry (its co-representation would need the antiunitary part of the group).
//!
//! The reference's frame is not adapted: a Kramers pair is fixed by the spin along a generic axis
//! ([`super::kramers_frame`]), which is no eigenvector of any generator. A model built with
//! symmetry on therefore turns each exactly degenerate cluster of spinors that lies whole inside
//! the occupied or the empty spinors into eigenvectors of the generators (the same routine the
//! crystal's bands go through). A cluster that mixes an occupied and an empty spinor (an odd
//! electron count) is left alone, its spinors have no signature, and the problem keeps its whole
//! pool, with the reason. The turn leaves the occupied and the virtual spaces, hence the reference
//! determinant and every exact energy, unchanged.
use super::irreps::{detect_group, OrbitalIrreps, Signature, SIGNATURE_TOLERANCE};
use super::point_group::PointGroup;
use super::symmetry::ao_representations_of;
use super::{invalid, MeanField, MolecularIntegrals};
use crate::frame::clusters;
use crate::periodic::symmetry::symmetrize_degenerate_blocks;
use crate::real::MolecularReal;
use mandacaru_math::{product, raised_tolerance, Result};
use mandacaru_periodic::description::Operations;
use mandacaru_periodic::space_group::double_group::{su2, DoubleGroup};
use nalgebra::{DMatrix, Matrix3};
use num_complex::Complex;

/// The multiples of the rounding unit of the scalar the signature tolerance is never under
/// (float64: the tolerance as entered).
const SIGNATURE_UNITS: u32 = 64;

/// The kind of a generator, from its matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    HalfTurn,
    Mirror,
    Inversion,
}

impl Kind {
    fn of(r: &Matrix3<f64>) -> Option<Self> {
        let (det, trace) = (r.determinant(), r.trace());
        let tolerance = 1e-3;
        if (r + Matrix3::identity()).amax() < tolerance {
            Some(Self::Inversion)
        } else if det > 0. && (trace + 1.).abs() < tolerance {
            Some(Self::HalfTurn)
        } else if det < 0. && (trace - 1.).abs() < tolerance {
            Some(Self::Mirror)
        } else {
            None
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::HalfTurn => "C2",
            Self::Mirror => "sigma",
            Self::Inversion => "i",
        }
    }

    /// Whether the lift of the element squares to `bar_E`.
    fn double_valued(self) -> bool {
        self != Self::Inversion
    }
}

/// The Abelian double subgroup the spinors are labeled in: its generators (the half turn or the
/// mirror first, the inversion after it when the group has it).
struct Subgroup {
    /// Indices into [`PointGroup::operations`].
    generators: Vec<usize>,
    kinds: Vec<Kind>,
    /// The type of the point subgroup (`C2`, `Cs`, `Ci`, `C2h`).
    name: &'static str,
    elements: Vec<String>,
}

/// The first Abelian double subgroup of `group` (the first half turn, else the first mirror, of
/// the first maximal subgroup of exponent two that has one, with its inversion), or `None` for a
/// group that has none of the three. The subgroup is checked against [`DoubleGroup`]: its spinor
/// irreps must be one-dimensional and as many as its point elements.
fn double_subgroup(group: &PointGroup) -> Result<Option<Subgroup>> {
    for candidate in group.abelian_subgroups() {
        let kind_of = |e: usize| Kind::of(&group.operations[e]);
        let find = |wanted: Kind| {
            candidate
                .elements
                .iter()
                .copied()
                .find(|&e| kind_of(e) == Some(wanted))
        };
        let axis = find(Kind::HalfTurn).or_else(|| find(Kind::Mirror));
        let inversion = find(Kind::Inversion);
        let generators: Vec<usize> = axis.into_iter().chain(inversion).collect();
        if generators.is_empty() {
            continue;
        }
        let kinds: Vec<Kind> = generators.iter().filter_map(|&g| kind_of(g)).collect();
        // The subgroup in its own axes: diagonal matrices of signs, the integer rotations of a
        // double group on a cubic lattice of unit length.
        let mut elements = vec![Matrix3::identity()];
        for &g in &generators {
            let count = elements.len();
            for k in 0..count {
                elements.push(elements[k] * group.operations[g]);
            }
        }
        let in_axes = |r: &Matrix3<f64>| candidate.axes.transpose() * r * candidate.axes;
        let operations = Operations {
            rotations: elements
                .iter()
                .map(|r| {
                    let d = in_axes(r);
                    std::array::from_fn(|k| d[(k / 3, k % 3)].round() as i32)
                })
                .collect(),
            translations: vec![[0.; 3]; elements.len()],
            atom_maps: vec![Vec::new(); elements.len()],
            anti_unitary: None,
        };
        let double = DoubleGroup::from_description(&operations, &Matrix3::identity(), None)?;
        let spinor_irreps: Vec<usize> = double
            .irreps
            .iter()
            .filter(|irrep| irrep.spinor)
            .map(|irrep| irrep.dimension)
            .collect();
        if spinor_irreps.len() != elements.len() || spinor_irreps.iter().any(|&d| d != 1) {
            return Err(invalid(format!(
                "the double group of the subgroup of {} operations has spinor irreps of \
                 dimensions {spinor_irreps:?}, not {} one-dimensional ones: it is not Abelian",
                elements.len(),
                elements.len()
            )));
        }
        let name = match (axis.and_then(kind_of), inversion) {
            (Some(_), Some(_)) => "C2h",
            (Some(Kind::Mirror), None) => "Cs",
            (Some(_), None) => "C2",
            (None, _) => "Ci",
        };
        let product_name = |k: Kind| if k == Kind::HalfTurn { "sigma_h" } else { "C2" };
        let mut names = vec!["E".to_string()];
        match kinds.as_slice() {
            [first, Kind::Inversion] => {
                names.extend([first.name().into(), "i".into(), product_name(*first).into()])
            }
            others => names.extend(others.iter().map(|k| k.name().to_string())),
        }
        return Ok(Some(Subgroup {
            generators,
            kinds,
            name,
            elements: names,
        }));
    }
    Ok(None)
}

/// The lift of each generator on the spin-blocked Loewdin functions, `u_st x U`: the spin
/// matrices and the operations are float64 tables, rounded once into `R`.
fn generator_lifts<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    group: &PointGroup,
    subgroup: &Subgroup,
) -> Result<Vec<DMatrix<Complex<R>>>> {
    let m = integrals.m();
    let n = 2 * m;
    let lowdin = integrals.lowdin.map(|v| Complex::new(v, R::ZERO));
    let sampler = ao_representations_of(integrals, lowdin)?;
    let center = group.center.map(R::constant);
    Ok(subgroup
        .generators
        .iter()
        .map(|&g| {
            let operation = &group.operations[g];
            let spatial = sampler.representation(&center, &operation.map(R::constant));
            let spin = su2(operation);
            DMatrix::from_fn(n, n, |r, c| {
                let s = spin[r / m][c / m];
                Complex::new(R::constant(s.re), R::constant(s.im)) * spatial[(r % m, c % m)]
            })
        })
        .collect())
}

/// The Abelian double subgroup a molecule's spinor excitations are labeled in, with the lifts of
/// its generators on the `2m` spin-blocked orthonormal functions.
pub(crate) struct DoubleGenerators<R: MolecularReal> {
    /// The subgroup (`"C2h double group"`).
    pub subgroup: String,
    /// Whether a lift squares to the turn by `2 pi` (its characters are `+-i`), per generator.
    pub double_valued: Vec<bool>,
    /// The names of the single-group irreps of a transition (a product of two spinors, of
    /// characters `+-1`) by the signs of the generators, bit `j` set for `-1`
    /// ([`excitation_name`]).
    pub irrep_names: Vec<String>,
    pub lifts: Vec<DMatrix<Complex<R>>>,
}

/// The generators of the molecule's double subgroup, or the reason there are none (a molecule
/// whose symmetry operations are not a group, or with no half turn, mirror or inversion).
pub(crate) fn double_generators<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
) -> Result<std::result::Result<DoubleGenerators<R>, String>> {
    let group = match detect_group(integrals)? {
        Ok(group) => group,
        Err(reason) => return Ok(Err(reason)),
    };
    let Some(subgroup) = double_subgroup(&group)? else {
        return Ok(Err(
            "the point group of the molecule has no half turn, mirror or inversion".into(),
        ));
    };
    let lifts = generator_lifts(integrals, &group, &subgroup)?;
    let irrep_names = (0..1usize << subgroup.generators.len())
        .map(|bits| excitation_name(&subgroup.kinds, bits))
        .collect();
    Ok(Ok(DoubleGenerators {
        subgroup: format!("{} double group", subgroup.name),
        double_valued: subgroup.kinds.iter().map(|k| k.double_valued()).collect(),
        irrep_names,
        lifts,
    }))
}

/// The single-group (vector) irrep of the signature `bits` of an excitation (bit `j` set:
/// generator `j` has the character `-1`): `C2` has `A`, `B`; `Cs` `A'`, `A''`; `Ci` `Ag`, `Au`;
/// `C2h` `Ag`, `Bg`, `Au`, `Bu`.
fn excitation_name(kinds: &[Kind], bits: usize) -> String {
    let odd = |j: usize| bits >> j & 1 == 1;
    let parity = |j: usize| if odd(j) { "u" } else { "g" };
    let axis = if odd(0) { "B" } else { "A" };
    match kinds {
        [Kind::Inversion] => format!("A{}", parity(0)),
        [_, Kind::Inversion] => format!("{axis}{}", parity(1)),
        [Kind::Mirror] => (if odd(0) { "A''" } else { "A'" }).to_string(),
        _ => axis.to_string(),
    }
}

/// The name of the spinor irrep of the signature `bits` (bit `j` set: generator `j` has the sign
/// `-1`, of its imaginary part for a double-valued generator).
fn irrep_name(kinds: &[Kind], bits: usize) -> String {
    let parity = |j: usize| bits >> j & 1 == 1;
    match kinds {
        [Kind::Inversion] => format!("E1/2{}", if parity(0) { "u" } else { "g" }),
        [_, Kind::Inversion] => format!(
            "{}E1/2{}",
            if parity(0) { "2" } else { "1" },
            if parity(1) { "u" } else { "g" }
        ),
        _ => format!("{}E1/2", if parity(0) { "2" } else { "1" }),
    }
}

impl<R: MolecularReal> MeanField<R> {
    /// The double-group irreps of the spinors of this generalized Hartree-Fock reference, with the
    /// frame they were found in (returned beside the record, in the scalar of the calculation, and
    /// `None` when the record is [`OrbitalIrreps::unavailable`]): each exactly degenerate cluster
    /// of occupied or of empty spinors turned into eigenvectors of the generators of the Abelian
    /// double subgroup ([`double_subgroup`]). The record is [`OrbitalIrreps::unavailable`],
    /// carrying the reason, for a molecule whose symmetry operations are not a group and for one
    /// with no half turn, mirror or inversion.
    pub(crate) fn spinor_irreps(
        &self,
        integrals: &MolecularIntegrals<R>,
    ) -> Result<(OrbitalIrreps, Option<DMatrix<Complex<R>>>)> {
        let m = integrals.m();
        let n = 2 * m;
        if self.model_orbitals.shape() != (n, n)
            || self.energies.first().is_none_or(|levels| levels.len() != n)
        {
            return Err(invalid("the spinor reference has no model frame"));
        }
        let group = match detect_group(integrals)? {
            Ok(group) => group,
            Err(reason) => return Ok((OrbitalIrreps::unavailable(reason), None)),
        };
        let Some(subgroup) = double_subgroup(&group)? else {
            return Ok((
                OrbitalIrreps::unavailable(
                    "the point group of the molecule has no half turn, mirror or inversion",
                ),
                None,
            ));
        };
        let _memory = integrals.context.reserve(product(&[
            2 * subgroup.generators.len() + 2,
            n,
            n,
            std::mem::size_of::<Complex<R>>(),
        ])?)?;
        let lifts = generator_lifts(integrals, &group, &subgroup)?;
        let in_frame = |frame: &DMatrix<Complex<R>>| -> Vec<DMatrix<Complex<R>>> {
            lifts.iter().map(|u| frame.adjoint() * u * frame).collect()
        };

        // The reference's columns in the order of their energies: spinor `2k` is column `k` and
        // spinor `2k + 1` column `m + k` (a Kramers pair is `(k, m + k)`).
        let electrons = self.particles[0] + self.particles[1];
        let energies = &self.energies[0];
        let order: Vec<usize> = (0..n)
            .map(|s| if s % 2 == 0 { s / 2 } else { m + s / 2 })
            .collect();
        let domains = vec![
            (0..electrons.min(n)).collect(),
            (electrons.min(n)..n).collect(),
        ];
        let groups = clusters(energies, &domains)?;
        // One label per cluster (and per spinor outside every cluster), so that the rotation of
        // the crystal's bands, which turns runs of equal labels, turns exactly these clusters.
        let mut label: Vec<f64> = (0..n).map(|s| 100. * s as f64).collect();
        for cluster in &groups {
            for &s in cluster {
                label[s] = 100. * cluster[0] as f64;
            }
        }
        let reference = &self.model_orbitals;
        let mut sorted = DMatrix::from_fn(n, n, |r, c| reference[(r, order[c])]);
        let matrices: Vec<DMatrix<Complex<R>>> = in_frame(reference)
            .iter()
            .map(|u| DMatrix::from_fn(n, n, |a, b| u[(order[a], order[b])]))
            .collect();
        symmetrize_degenerate_blocks(&label, None, &mut sorted, &matrices)?;
        let mut frame = DMatrix::<Complex<R>>::zeros(n, n);
        for (a, &c) in order.iter().enumerate() {
            frame.set_column(c, &sorted.column(a));
        }

        // The signatures: a spinor has one when it is an eigenvector of every generator.
        let reps = in_frame(&frame);
        let double_valued: Vec<bool> = subgroup.kinds.iter().map(|k| k.double_valued()).collect();
        let signature_tolerance = raised_tolerance::<R>(SIGNATURE_TOLERANCE, SIGNATURE_UNITS);
        let mut orbital = Vec::with_capacity(n);
        for p in 0..n {
            let mut signs = Vec::with_capacity(reps.len());
            for (rep, &double) in reps.iter().zip(&double_valued) {
                let eigenvalue = rep[(p, p)];
                let sign = if double { eigenvalue.im } else { eigenvalue.re };
                let sign = if sign >= R::ZERO { R::ONE } else { -R::ONE };
                let target = if double {
                    Complex::new(R::ZERO, sign)
                } else {
                    Complex::new(sign, R::ZERO)
                };
                let defect = (0..n)
                    .map(|q| {
                        let expected = if q == p {
                            target
                        } else {
                            Complex::new(R::ZERO, R::ZERO)
                        };
                        (rep[(q, p)] - expected).norm_sqr()
                    })
                    .sum::<R>()
                    .root();
                if defect > signature_tolerance {
                    break;
                }
                signs.push(if sign > R::ZERO { 1i8 } else { -1i8 });
            }
            orbital.push((signs.len() == reps.len()).then_some(Signature(signs)));
        }
        let violation = reps
            .iter()
            .map(|u| {
                (u * u.adjoint() - DMatrix::<Complex<R>>::identity(n, n))
                    .iter()
                    .map(|v| v.re.hyp(v.im))
                    .fold(R::ZERO, R::larger)
            })
            .fold(R::ZERO, R::larger)
            .report();

        let mut sets: Vec<Vec<usize>> = Vec::new();
        let mut set_of = vec![usize::MAX; n];
        for s in 0..n {
            if set_of[order[s]] != usize::MAX {
                continue;
            }
            let members = groups
                .iter()
                .find(|g| g.contains(&s))
                .cloned()
                .unwrap_or_else(|| vec![s]);
            let mut columns: Vec<usize> = members.iter().map(|&t| order[t]).collect();
            columns.sort_unstable();
            for &c in &columns {
                set_of[c] = sets.len();
            }
            sets.push(columns);
        }
        let k = subgroup.generators.len();
        let irrep_names: Vec<String> = (0..1usize << k)
            .map(|bits| irrep_name(&subgroup.kinds, bits))
            .collect();
        let labels = (0..n)
            .map(|p| match &orbital[p] {
                Some(signature) => irrep_names[signature.bits()].clone(),
                None => format!("{}-fold, no signature", sets[set_of[p]].len()),
            })
            .collect();
        let record = OrbitalIrreps {
            group: group.label.clone(),
            subgroup: format!("{} double group", subgroup.name),
            generators: subgroup
                .kinds
                .iter()
                .map(|kind| kind.name().to_string())
                .collect(),
            elements: subgroup.elements.clone(),
            order: 1 << k,
            decomposition: vec![Vec::new(); sets.len()],
            sets,
            orbital,
            labels,
            irrep_names,
            violation,
            axes: Matrix3::identity(),
            center: group.center,
            generator_operations: subgroup
                .generators
                .iter()
                .map(|&g| group.operations[g])
                .collect(),
            reason: None,
            double_valued,
            spinors: true,
        };
        Ok((record, Some(frame)))
    }
}
