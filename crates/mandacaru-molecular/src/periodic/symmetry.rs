//! The crystal point-group representations of a Born-von Karman supercell: the space-group
//! operations acting on the orthonormal supercell orbitals, the degenerate-block rotation that
//! makes each orbital an eigenmode of them, and the Abelian characters a quantum model keeps.
use crate::real::MolecularReal;
use crate::symmetry::{finalize_orbital_symmetry, OrbitalSymmetry};
use crate::{invalid, MolecularIntegrals};
use mandacaru_algebra::CrystalPointSymmetry;
use mandacaru_math::{angular, product, raised_tolerance, Error, Result, C64};
use mandacaru_periodic::space_group::{
    detect, double_group::su2, Detection, Magnetism, Structure, Tolerances,
};
use nalgebra::{DMatrix, Matrix3, Vector3};
use num_complex::Complex;

/// The multiples of the rounding unit of the scalar the unitarity bound of a representation is
/// never under (float64: the bound as entered).
const UNITARITY_UNITS: u32 = 64;

pub struct PeriodicRepresentations<R = f64> {
    pub labels: Vec<String>,
    pub matrices: Vec<DMatrix<Complex<R>>>,
    pub orbital_symmetry: OrbitalSymmetry,
    /// Operations the detection found.
    pub found: usize,
    /// Operations kept as representations (the identity alone when none passed).
    pub kept: usize,
}

/// The tolerances of the supercell's detection: the one pair (`space_group::detect`).
const TOLERANCES: Tolerances = Tolerances::DEFAULT;

/// The supercell's structure (Bohr), read from the integrals' geometry: the one place the
/// geometry's row lattice enters the detection.
fn supercell_structure<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
) -> Result<Structure<'static>> {
    let geom = &integrals.geometry;
    let species: Vec<u32> = geom.numbers().iter().map(|&z| u32::from(z)).collect();
    Structure::from_positions(*geom.cell(), geom.positions(), &species)
}

/// The operations of the supercell as a spin-free Bloch model sees them (no moments), by the one
/// detection.
///
/// A supercell with no symmetry is not an error: the search returns the identity alone, which is
/// `Ok`. Every error the search can raise is a defect of the input or of the search itself (atoms
/// closer than the tolerance, a non-finite coordinate, a singular lattice, no closed group at any
/// tolerance), so none is turned into "no symmetry": a refused structure raises, naming the
/// supercell, as the crystal setup's own detection does for the same structure. A memory budget
/// error propagates as it is.
pub fn supercell_detection<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
) -> Result<Detection> {
    let structure = supercell_structure(integrals)?;
    match detect(&integrals.context, &structure, &Magnetism::None, TOLERANCES) {
        Ok(detection) => Ok(detection),
        Err(Error::Invalid(message)) => Err(invalid(format!(
            "the supercell's symmetry detection failed: {message}"
        ))),
        Err(error) => Err(error),
    }
}
fn operation_label(r: &Matrix3<f64>) -> String {
    let det = r.determinant();
    let tr = r.trace();
    if (det - 1.).abs() < 1e-2 {
        if (tr - 3.).abs() < 1e-2 {
            "E".into()
        } else if (tr + 1.).abs() < 1e-2 {
            "C2".into()
        } else if tr.abs() < 1e-2 {
            "C3".into()
        } else if (tr - 1.).abs() < 1e-2 {
            "C4".into()
        } else if (tr - 2.).abs() < 1e-2 {
            "C6".into()
        } else {
            "R".into()
        }
    } else if (tr + 3.).abs() < 1e-2 {
        "I".into()
    } else if (tr - 1.).abs() < 1e-2 {
        "sigma".into()
    } else {
        "S".into()
    }
}
fn harmonic_rotation_block(
    l: usize,
    src_m: &[i32],
    dst_m: &[i32],
    r_cart: &Matrix3<f64>,
) -> DMatrix<f64> {
    let k = src_m.len();
    if l == 0 && k == 1 {
        return DMatrix::from_element(1, 1, 1.);
    }
    let n_dirs = (2 * l + 7).max(18);
    let golden = std::f64::consts::PI * (3. - 5.0_f64.sqrt());
    let dirs: Vec<[f64; 3]> = (0..n_dirs)
        .map(|i| {
            let y = 1. - (2. * i as f64 + 1.) / n_dirs as f64;
            let radius = (1. - y * y).max(0.).sqrt();
            let theta = golden * i as f64;
            [radius * theta.cos(), y, radius * theta.sin()]
        })
        .collect();
    let mut b = DMatrix::<f64>::zeros(n_dirs, k);
    let mut a = DMatrix::<f64>::zeros(n_dirs, k);
    let rt = r_cart.transpose();
    for (p, &u) in dirs.iter().enumerate() {
        let ru_v = rt * Vector3::from(u);
        let ru = [ru_v[0], ru_v[1], ru_v[2]];
        for c in 0..k {
            b[(p, c)] = angular::normalized(l, dst_m[c], u);
            a[(p, c)] = angular::normalized(l, src_m[c], ru);
        }
    }
    let btb = b.transpose() * &b;
    btb.try_inverse()
        .map_or_else(|| DMatrix::identity(k, k), |inv| inv * b.transpose() * a)
}
fn group_atom_shells<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    n_atoms: usize,
) -> Vec<Vec<(usize, Vec<(usize, i32)>)>> {
    let mut by_atom: Vec<Vec<(usize, Vec<(usize, i32)>)>> = vec![Vec::new(); n_atoms];
    let mut per_atom: Vec<Vec<usize>> = vec![Vec::new(); n_atoms];
    for (idx, orb) in integrals.basis.orbitals.iter().enumerate() {
        per_atom[orb.atom].push(idx);
    }
    for (atom, indices) in per_atom.into_iter().enumerate() {
        let mut i = 0;
        while i < indices.len() {
            let l = integrals.basis.orbitals[indices[i]].l;
            let width = 2 * l + 1;
            let take = if i + width <= indices.len()
                && indices[i..i + width]
                    .iter()
                    .all(|&idx| integrals.basis.orbitals[idx].l == l)
            {
                width
            } else {
                1
            };
            let members: Vec<_> = indices[i..i + take]
                .iter()
                .map(|&idx| (idx, integrals.basis.orbitals[idx].m))
                .collect();
            by_atom[atom].push((l, members));
            i += take;
        }
    }
    by_atom
}
fn match_supercell_atoms(
    lattice: &Matrix3<f64>,
    lattice_inv: &Matrix3<f64>,
    positions: &[[f64; 3]],
    numbers: &[u8],
    pbc: [bool; 3],
    w: &Matrix3<i32>,
    tau: [f64; 3],
    r_cart: &Matrix3<f64>,
    tolerance: f64,
) -> Option<Vec<usize>> {
    let n_atoms = positions.len();
    let frac: Vec<Vector3<f64>> = positions
        .iter()
        .map(|&p| lattice_inv * Vector3::from(p))
        .collect();
    let w_f = w.map(|v| v as f64);
    let mut best_shifts: Vec<Vec<i32>> = vec![vec![0]; 3];
    for axis in 0..3 {
        if !pbc[axis] {
            best_shifts[axis] = vec![-1, 0, 1];
        }
    }
    for &s0 in &best_shifts[0] {
        for &s1 in &best_shifts[1] {
            for &s2 in &best_shifts[2] {
                let shift = Vector3::new(s0 as f64, s1 as f64, s2 as f64);
                let t_vec = Vector3::from(tau) + shift;
                let mut map = vec![0usize; n_atoms];
                let mut used = vec![false; n_atoms];
                let mut ok = true;
                for a in 0..n_atoms {
                    let img_f = w_f * frac[a] + t_vec;
                    let mut best = None;
                    let mut best_d2 = f64::INFINITY;
                    for b in 0..n_atoms {
                        if used[b] || numbers[b] != numbers[a] {
                            continue;
                        }
                        let mut df = img_f - frac[b];
                        for ax in 0..3 {
                            if pbc[ax] {
                                df[ax] -= df[ax].round();
                            }
                        }
                        let dc = lattice * df;
                        let d2 = dc.norm_squared();
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best = Some(b);
                        }
                    }
                    if let Some(b) = best.filter(|_| best_d2 < tolerance * tolerance) {
                        map[a] = b;
                        used[b] = true;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    let t_cart = lattice * t_vec;
                    let _ = (r_cart, t_cart);
                    return Some(map);
                }
            }
        }
    }
    None
}
/// An operation of the supercell's space group that maps its atoms onto atoms and its basis onto
/// itself: its label, its Cartesian rotation and its matrix on the raw atomic orbitals.
struct SupercellOperation {
    label: String,
    r_cart: Matrix3<f64>,
    d_ao: DMatrix<f64>,
}

/// The operations of `detection` the supercell's atoms and atomic orbitals are closed under, and
/// how many the detection found: the one place a spin-free or a spinor representation takes
/// them from.
fn supercell_operations<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    detection: &Detection,
) -> Result<(Vec<SupercellOperation>, usize)> {
    let supercell = integrals
        .supercell
        .as_ref()
        .ok_or_else(|| invalid("periodic orbital symmetry requires a supercell"))?;
    let m = integrals.m();
    let geom = &integrals.geometry;
    let structure = supercell_structure(integrals)?;
    let lattice = *structure.lattice();
    let lattice_inv = lattice
        .try_inverse()
        .ok_or_else(|| invalid("singular supercell lattice matrix"))?;
    let n_atoms = geom.positions().len();
    let pbc = supercell.primitive.pbc();
    let shells = group_atom_shells(integrals, n_atoms);
    // The operation tables are float64 geometry tables; the overlap they are checked against is
    // the state's, reported once.
    let overlap_f = DMatrix::from_fn(m, m, |i, j| {
        integrals.overlap.as_slice()[i * m + j].report()
    });
    let mut operations = Vec::new();
    let ops = &detection.operations;
    let found = ops.len();
    for (w, &tau) in ops.rotations.iter().zip(&ops.translations) {
        let mut axes_ok = true;
        for i in 0..3 {
            for j in 0..3 {
                if pbc[i] != pbc[j] && w[(i, j)] != 0 {
                    axes_ok = false;
                }
            }
        }
        if !axes_ok {
            continue;
        }
        let r_cart = lattice * w.map(|v| v as f64) * lattice_inv;
        if (r_cart.transpose() * r_cart - Matrix3::identity()).amax() > 1e-4 {
            continue;
        }
        let Some(atom_map) = match_supercell_atoms(
            &lattice,
            &lattice_inv,
            geom.positions(),
            geom.numbers(),
            pbc,
            w,
            tau,
            &r_cart,
            // Ten times the position tolerance, as the check had it: the operations are held as
            // matrices and the image of an atom off by the tolerance must still match.
            10. * TOLERANCES.position,
        ) else {
            continue;
        };
        let mut d_ao = DMatrix::<f64>::zeros(m, m);
        let mut shell_ok = true;
        for (a, &b) in atom_map.iter().enumerate() {
            if shells[a].len() != shells[b].len() {
                shell_ok = false;
                break;
            }
            for ((l_a, src), (l_b, dst)) in shells[a].iter().zip(&shells[b]) {
                if l_a != l_b || src.len() != dst.len() {
                    shell_ok = false;
                    break;
                }
                let src_m: Vec<i32> = src.iter().map(|x| x.1).collect();
                let dst_m: Vec<i32> = dst.iter().map(|x| x.1).collect();
                let block = harmonic_rotation_block(*l_a, &src_m, &dst_m, &r_cart);
                for r in 0..dst.len() {
                    for c in 0..src.len() {
                        d_ao[(dst[r].0, src[c].0)] = block[(r, c)];
                    }
                }
            }
            if !shell_ok {
                break;
            }
        }
        if !shell_ok || (d_ao.transpose() * &overlap_f * &d_ao - &overlap_f).amax() > 1e-3 {
            continue;
        }
        operations.push(SupercellOperation {
            label: operation_label(&r_cart),
            r_cart,
            d_ao,
        });
    }
    Ok((operations, found))
}

/// Compute space-group representation matrices in the orthonormal supercell MO basis `coefficients`
/// (`m x ncols`, Lowdin AO representation) for periodic crystals (`integrals.supercell.is_some()`).
pub fn periodic_representations<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    detection: &Detection,
    coefficients: &DMatrix<Complex<R>>,
) -> Result<PeriodicRepresentations<R>> {
    let m = integrals.m();
    if coefficients.nrows() != m {
        return Err(invalid(
            "MO coefficients disagree with supercell orbital dimension",
        ));
    }
    let overlap = DMatrix::from_fn(m, m, |i, j| {
        Complex::new(integrals.overlap.as_slice()[i * m + j], R::ZERO)
    });
    let lowdin = integrals.lowdin.map(|v| Complex::new(v, R::ZERO));
    let ao_coeffs = &lowdin * coefficients;
    // The operation tables are float64, rounded once into the scalar of the orbitals.
    representations_of(integrals, detection, coefficients.ncols(), |operation| {
        ao_coeffs.adjoint()
            * &overlap
            * operation
                .d_ao
                .map(|v| Complex::new(R::constant(v), R::ZERO))
            * &ao_coeffs
    })
}

/// [`periodic_representations`] of a spinor basis: `coefficients` is `2m x ncols` over the
/// spin-blocked Loewdin functions (up over the first `m`, down over the second), and an operation
/// acts as `U(R) x D`, the SU(2) lift of its rotation on the spin and its matrix on the
/// functions ([`mandacaru_periodic::space_group::double_group::su2`]). A half turn squares to
/// `-1` on it: the matrices are those of the double group.
pub fn spinor_periodic_representations<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    detection: &Detection,
    coefficients: &DMatrix<Complex<R>>,
) -> Result<PeriodicRepresentations<R>> {
    let m = integrals.m();
    if coefficients.nrows() != 2 * m {
        return Err(invalid(
            "spinor coefficients disagree with the doubled supercell orbital dimension",
        ));
    }
    let zero = Complex::new(R::ZERO, R::ZERO);
    let overlap = DMatrix::from_fn(m, m, |i, j| {
        Complex::new(integrals.overlap.as_slice()[i * m + j], R::ZERO)
    });
    let lowdin = integrals.lowdin.map(|v| Complex::new(v, R::ZERO));
    let frame = DMatrix::from_fn(2 * m, 2 * m, |r, c| {
        if r / m == c / m {
            lowdin[(r % m, c % m)]
        } else {
            zero
        }
    });
    let ao_coeffs = &frame * coefficients;
    let doubled_overlap = DMatrix::from_fn(2 * m, 2 * m, |r, c| {
        if r / m == c / m {
            overlap[(r % m, c % m)]
        } else {
            zero
        }
    });
    representations_of(integrals, detection, coefficients.ncols(), |operation| {
        // The spin lift and the operation are float64 tables, rounded once into `R`.
        let spin = su2(&operation.r_cart);
        let lifted = DMatrix::from_fn(2 * m, 2 * m, |r, c| {
            let s = spin[r / m][c / m];
            Complex::new(R::constant(s.re), R::constant(s.im))
                * R::constant(operation.d_ao[(r % m, c % m)])
        });
        ao_coeffs.adjoint() * &doubled_overlap * lifted * &ao_coeffs
    })
}

/// The matrices `project` gives for each operation of the supercell, those that stay unitary in
/// the `ncols` orbitals, with their labels and the multiplets they make.
fn representations_of<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    detection: &Detection,
    ncols: usize,
    project: impl Fn(&SupercellOperation) -> DMatrix<Complex<R>>,
) -> Result<PeriodicRepresentations<R>> {
    let ctx = &integrals.context;
    let (operations, found) = supercell_operations(integrals, detection)?;
    let mut matrices = Vec::new();
    let mut sym_labels = Vec::new();
    let unitary = raised_tolerance::<R>(1e-3, UNITARITY_UNITS);
    for operation in &operations {
        let u = project(operation);
        if (&u * u.adjoint() - DMatrix::<Complex<R>>::identity(ncols, ncols))
            .iter()
            .map(|c| c.re.hyp(c.im))
            .fold(R::ZERO, R::larger)
            <= unitary
        {
            sym_labels.push(operation.label.clone());
            matrices.push(u);
        }
    }
    if matrices.is_empty() {
        sym_labels.push("E".into());
        matrices.push(DMatrix::<Complex<R>>::identity(ncols, ncols));
    }
    let memory = ctx.reserve(product(&[
        matrices.len(),
        ncols,
        ncols,
        std::mem::size_of::<Complex<R>>(),
    ])?)?;
    let orbital_symmetry = finalize_orbital_symmetry(ncols, &matrices, memory);
    Ok(PeriodicRepresentations {
        labels: sym_labels,
        found,
        kept: matrices.len(),
        matrices,
        orbital_symmetry,
    })
}
/// The `matrices` that send no orbital to an orbital of another momentum: the operations of the
/// little group of every momentum of `momenta` at once.
///
/// A degenerate cluster is rotated with the operations of its own momenta that commute, taken in
/// the order of `matrices`. An operation that moves one momentum (the inversion, a mirror across
/// the chain) is left out of the clusters of that momentum and used in those of a momentum it
/// keeps (Gamma), so two clusters could choose different spin axes among operations that
/// anticommute, and no character would be diagonal on all of them. Offering every cluster the same
/// operations, those that keep all momenta, makes each cluster take the same first of them.
pub(crate) fn operations_keeping_every_momentum<R: MolecularReal>(
    matrices: &[DMatrix<Complex<R>>],
    momenta: &[[i64; 3]],
) -> Vec<DMatrix<Complex<R>>> {
    // A block of 1e-4 as entered, never below the rounding of the scalar that formed it.
    let coupling = raised_tolerance::<R>(1e-4, UNITARITY_UNITS);
    matrices
        .iter()
        .filter(|matrix| {
            (0..momenta.len()).all(|r| {
                (0..momenta.len()).all(|c| {
                    momenta[r] == momenta[c]
                        || nalgebra::ComplexField::modulus(matrix[(r, c)]) <= coupling
                })
            })
        })
        .cloned()
        .collect()
}
/// Whether the unitary `b` is a unit phase times the unitary `a` (to the 1e-4 the commutation of
/// the operations is held to): the same operation up to a phase, as a mirror and its image by a
/// second mirror (`-1`), or an operation and its copy composed with a translation (a phase on one
/// momentum).
fn is_phase_multiple<R: MolecularReal>(a: &DMatrix<Complex<R>>, b: &DMatrix<Complex<R>>) -> bool {
    let commutation = raised_tolerance::<R>(1e-4, UNITARITY_UNITS);
    let overlap = (a.adjoint() * b).trace() / R::constant(a.nrows() as f64);
    let norm = overlap.re.hyp(overlap.im);
    if (norm - R::ONE).mag() > commutation {
        return false;
    }
    let phase = overlap / norm;
    (b - a.map(|v| v * phase))
        .iter()
        .map(|c| c.re.hyp(c.im))
        .fold(R::ZERO, R::larger)
        < commutation
}

/// The Hermitian matrix whose eigenvectors are the common eigenvectors of the commuting unitary
/// `blocks` of one momentum: a sum of their Hermitian and anti-Hermitian parts, each with its own
/// weight (that of its position in `blocks`, so that a cluster without repeated operations keeps
/// the sum it always had).
///
/// An operation that is a phase times one already summed is left out: it carries the same
/// eigenvectors, and its weight can only cancel theirs. A mirror `M` and its image `-M` by a
/// second mirror, each with the three phases of its translation copies, sum to a multiple of the
/// identity, and the eigenvectors of that are the round-off of the operations, not the
/// eigenvectors of `M`.
fn splitting_operator<R: MolecularReal>(blocks: &[DMatrix<Complex<R>>]) -> DMatrix<Complex<R>> {
    let d = blocks[0].nrows();
    let mut comb = DMatrix::<Complex<R>>::zeros(d, d);
    let mut summed: Vec<&DMatrix<Complex<R>>> = Vec::new();
    for (k, op) in blocks.iter().enumerate() {
        if summed.iter().any(|earlier| is_phase_multiple(earlier, op)) {
            continue;
        }
        summed.push(op);
        // The weights are float64 constants of the position, rounded once.
        let w1 = ((k + 1) as f64) * 0.618_033_988_7 + 0.13;
        let w2 = ((k + 1) as f64) * 0.381_966_011_3 + 0.07;
        let herm = (op + op.adjoint()) * Complex::new(R::constant(0.5 * w1), R::ZERO);
        let skew = (op - op.adjoint()) * Complex::new(R::ZERO, R::constant(0.5 * w2));
        comb += herm + skew;
    }
    (&comb + comb.adjoint()) * Complex::new(R::constant(0.5), R::ZERO)
}
/// Resolve degeneracies among MOs in `coefficients` (grouped by equal energy/value clusters) so
/// each orbital becomes an eigenmode of commuting unitary symmetry operators in `matrices`.
///
/// `momenta` is the crystal momentum of each column, or `None` for orbitals that have none
/// (a molecule, a single k-point). A degenerate cluster is then rotated one momentum at a time,
/// with the operations that keep every momentum of the cluster (the little group of `k`: their
/// matrix has no element between two momenta). An operation that sends `k` to another momentum,
/// such as the inversion on a `+k`, `-k` pair, is left out: turning it into eigenvectors would
/// make standing waves of both momenta, whose label names one of the two. Every orbital keeps
/// the momentum it was taken at, so its label is true, and the characters it can carry are those
/// of the little group.
pub fn symmetrize_degenerate_blocks<R: MolecularReal>(
    values: &[f64],
    momenta: Option<&[[i64; 3]]>,
    coefficients: &mut DMatrix<Complex<R>>,
    matrices: &[DMatrix<Complex<R>>],
) -> Result<()> {
    let commutation = raised_tolerance::<R>(1e-4, UNITARITY_UNITS);
    // Two values are one cluster within 1e-8 as entered, and never within less than the rounding
    // of the scalar that made them.
    let same_value = raised_tolerance::<R>(1e-8, UNITARITY_UNITS).report();
    let m = values.len();
    if m == 0 || coefficients.ncols() != m || matrices.is_empty() {
        return Ok(());
    }
    if momenta.is_some_and(|k| k.len() != m) {
        return Err(invalid("one crystal momentum per orbital is needed"));
    }
    let momentum_of = |column: usize| momenta.map_or([0; 3], |k| k[column]);
    let mut start = 0;
    while start < m {
        let mut end = start + 1;
        while end < m && (values[end] - values[start]).abs() <= same_value {
            end += 1;
        }
        let d = end - start;
        if d > 1 {
            let mut sub_ops: Vec<DMatrix<Complex<R>>> = Vec::new();
            for op in matrices {
                let block = op.view((start, start), (d, d)).into_owned();
                let leak: R = (0..m)
                    .flat_map(|r| (start..end).map(move |c| (r, c)))
                    .filter(|&(r, _)| r < start || r >= end)
                    .map(|(r, c)| op[(r, c)].re.hyp(op[(r, c)].im))
                    .fold(R::ZERO, R::larger);
                if leak > commutation {
                    continue;
                }
                let moves_momentum = (0..d).any(|r| {
                    (0..d).any(|c| {
                        momentum_of(start + r) != momentum_of(start + c)
                            && block[(r, c)].re.hyp(block[(r, c)].im) > commutation
                    })
                });
                if moves_momentum {
                    continue;
                }
                let commutes = sub_ops.iter().all(|prev| {
                    let diff = prev * &block - &block * prev;
                    diff.iter().map(|c| c.re.hyp(c.im)).fold(R::ZERO, R::larger) < commutation
                });
                if commutes {
                    sub_ops.push(block);
                }
            }
            if !sub_ops.is_empty() {
                // The kept operations send each momentum to itself, so a combination of them has
                // no element between two momenta: each momentum is diagonalized in its own block.
                // (One matrix for all of them could mix two momenta of equal eigenvalues.) The
                // columns of one momentum need not be adjacent: the cluster is sorted by energy.
                let mut groups: Vec<([i64; 3], Vec<usize>)> = Vec::new();
                for c in 0..d {
                    let key = momentum_of(start + c);
                    match groups.iter_mut().find(|(known, _)| *known == key) {
                        Some((_, columns)) => columns.push(c),
                        None => groups.push((key, vec![c])),
                    }
                }
                for (_, columns) in groups.iter().filter(|(_, columns)| columns.len() > 1) {
                    let blocks: Vec<DMatrix<Complex<R>>> = sub_ops
                        .iter()
                        .map(|op| op.select_rows(columns).select_columns(columns))
                        .collect();
                    let (_, vecs) = mandacaru_math::linalg::eigen(splitting_operator(&blocks))?;
                    let old_block =
                        DMatrix::from_fn(coefficients.nrows(), columns.len(), |r, c| {
                            coefficients[(r, start + columns[c])]
                        });
                    let new_block = old_block * vecs;
                    for (c, &column) in columns.iter().enumerate() {
                        for r in 0..coefficients.nrows() {
                            coefficients[(r, start + column)] = new_block[(r, c)];
                        }
                    }
                }
            }
        }
        start = end;
    }
    Ok(())
}
/// The scope of the double-group labels of a spinor Bloch model (`symmetry` in the active space):
/// the dense two-body tensor, on any mesh (a double-factorized spinor model has no tensor to test
/// the characters on, so it raises `Unsupported` by name).
pub(crate) fn require_dense_spinor_labels(dense: bool) -> Result<()> {
    if !dense {
        return Err(mandacaru_math::Error::Unsupported(
            "the double-group labels of a spinor Bloch model need the dense two-body \
             representation: a double-factorized spinor model has no tensor to test the \
             characters on"
                .into(),
        ));
    }
    Ok(())
}
/// Extract non-trivial diagonal unit-modulus [`CrystalPointSymmetry`] characters verified against `model`.
///
/// The diagonal characters are found and compared in the scalar of the representation matrices;
/// the table that is kept (and the model's check of it) takes each character exactly into the
/// `f64` the label table of [`CrystalPointSymmetry`] holds.
pub fn verified_point_symmetry<R: MolecularReal>(
    labels: &[String],
    matrices: &[DMatrix<Complex<R>>],
    active: &[usize],
    model: &crate::transform::Model<R>,
) -> Result<Option<CrystalPointSymmetry>> {
    let n = active.len();
    // A spinor model lists its `2m` spinors.
    let width = if model.spinor { 2 * model.m } else { model.m };
    if n == 0 || width != n {
        return Ok(None);
    }
    // The characters are unit phases to 1e-4 as entered, never below the rounding of the scalar.
    let tolerance = raised_tolerance::<R>(1e-4, UNITARITY_UNITS);
    let modulus = |v: Complex<R>| nalgebra::ComplexField::modulus(v);
    let mut kept_labels: Vec<String> = Vec::new();
    let mut kept_chars: Vec<Vec<Complex<R>>> = Vec::new();
    for (label, mat) in labels.iter().zip(matrices) {
        let mut is_diag = true;
        let mut row = Vec::with_capacity(n);
        for (a, &pa) in active.iter().enumerate() {
            let d = mat[(pa, pa)];
            if (modulus(d) - R::ONE).mag() > tolerance {
                is_diag = false;
                break;
            }
            for (b, &pb) in active.iter().enumerate() {
                if a != b && modulus(mat[(pa, pb)]) > tolerance {
                    is_diag = false;
                    break;
                }
            }
            if !is_diag {
                break;
            }
            row.push(d / modulus(d));
        }
        if !is_diag {
            continue;
        }
        let non_trivial = row.iter().any(|c| modulus(*c - row[0]) > tolerance);
        let table: Vec<C64> = row
            .iter()
            .map(|c| C64::new(c.re.report(), c.im.report()))
            .collect();
        if !non_trivial || !model.conserves_point_characters(&table) {
            continue;
        }
        let dup = kept_chars.iter().any(|existing: &Vec<Complex<R>>| {
            let same = existing
                .iter()
                .zip(&row)
                .all(|(x, y)| modulus(x * y.conj() - existing[0] * row[0].conj()) < tolerance);
            let conj = existing
                .iter()
                .zip(&row)
                .all(|(x, y)| modulus(x * y - existing[0] * row[0]) < tolerance);
            same || conj
        });
        if !dup {
            kept_labels.push(label.clone());
            kept_chars.push(row);
        }
    }
    if kept_chars.is_empty() {
        Ok(None)
    } else {
        let table = kept_chars
            .iter()
            .map(|row| {
                row.iter()
                    .map(|c| C64::new(c.re.report(), c.im.report()))
                    .collect()
            })
            .collect();
        Ok(Some(CrystalPointSymmetry::new(kept_labels, table)?))
    }
}
