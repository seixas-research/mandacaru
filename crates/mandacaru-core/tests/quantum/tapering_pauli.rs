//! The commuting Pauli group of a Hamiltonian against its Z kernel (the symmetry search beyond
//! Z-type stabilizers, spin flip and complex conjugation).
//!
//! The Pauli strings that commute with every term of `H` are the symplectic complement `C` of the
//! span `S` of the terms' `(x|z)` vectors over GF(2). The most any set of commuting symmetries can
//! taper is the dimension of a maximal isotropic subspace of `C`, which is `n - rank(G) / 2` for
//! `G` the commutation (Gram) matrix of a basis of `S`. The Z kernel of `Taper::find` is one
//! isotropic subspace of `C`, so the two agree exactly when `C` holds no string with an X part.
//! That is forced whenever the terms with no X part span all `n` single-qubit Z strings: a
//! commuting string commutes with every `Z_j`, so it has no X or Y.
//!
//! * Every molecular and Bloch Hamiltonian built here, under every encoding, has diagonal terms
//!   (the orbital energies and the Coulomb terms) that span the register, so there is nothing
//!   beyond the Z kernel to find.
//! * A Hamiltonian with no site term (a lattice model at half filling) does have non-Z
//!   symmetries; the tests build one to show the counter sees them.
//! * The spin flip is a permutation of modes, a Clifford and not a Pauli string. It does not add
//!   to the commuting group (it does not commute with either spin parity alone), and in the basis
//!   where it is a Z string the Z kernel is no larger. It commutes with `H` and splits the number
//!   sector, so it is a sector symmetry.
//! * Complex conjugation is antiunitary. The count of terms with an odd number of Y says whether
//!   `H` is a real matrix.
use super::{
    sector::{c2v, chain, LIH, WATER},
    tapering::molecule,
};
use mandacaru_algebra::{Encoding, Operator};
use mandacaru_math::{Context, C64};
use mandacaru_quantum::{
    tapering::{Taper, TAPER_CUT},
    QuantumProblem,
};
use nalgebra::DMatrix;

/// A GF(2) basis of `rows`, reduced by the highest set bit.
fn basis(rows: impl IntoIterator<Item = u128>) -> Vec<u128> {
    let mut out: Vec<u128> = Vec::new();
    for mut v in rows {
        for b in &out {
            if v ^ b < v {
                v ^= b;
            }
        }
        if v != 0 {
            out.push(v);
            out.sort_unstable_by(|a, b| b.cmp(a));
        }
    }
    out
}

fn pack(x: u64, z: u64) -> u128 {
    ((x as u128) << 64) | z as u128
}

/// What the terms of a Hamiltonian at or above the cut say about its commuting Pauli group.
struct Counts {
    n: usize,
    /// The most commuting Pauli symmetries any choice can taper.
    general: usize,
    /// The Z kernel: the Z-type symmetries.
    z_kernel: usize,
    /// The rank of the Z masks of the terms with no X part.
    diagonal_rank: usize,
    /// The terms with an odd number of Y: an imaginary matrix element.
    odd_y: usize,
}

fn counts(h: &Operator) -> Counts {
    let kept: Vec<_> = h
        .terms
        .iter()
        .filter(|t| t.coefficient.norm() >= TAPER_CUT)
        .collect();
    let span = basis(kept.iter().map(|t| pack(t.x, t.z)));
    let gram: Vec<u128> = span
        .iter()
        .map(|a| {
            span.iter().enumerate().fold(0u128, |row, (j, b)| {
                let form = (((a >> 64) & (b & u64::MAX as u128)).count_ones()
                    + ((a & u64::MAX as u128) & (b >> 64)).count_ones())
                    % 2;
                row | ((form as u128) << j)
            })
        })
        .collect();
    Counts {
        n: h.n,
        general: h.n - basis(gram).len() / 2,
        z_kernel: h.n - basis(kept.iter().map(|t| t.x as u128)).len(),
        diagonal_rank: basis(kept.iter().filter(|t| t.x == 0).map(|t| t.z as u128)).len(),
        odd_y: kept
            .iter()
            .filter(|t| (t.x & t.z).count_ones() % 2 == 1)
            .count(),
    }
}

type Ladders = Vec<(Vec<(usize, bool)>, C64)>;

/// Two orbitals (modes 0, 1 up and 2, 3 down) with a complex spin-orbit hopping between the
/// spin species, on-site energies and an interaction: a spinor model.
fn spinor_terms() -> Ladders {
    let mut terms = Vec::new();
    for mode in 0..4 {
        terms.push((
            vec![(mode, true), (mode, false)],
            C64::new(-1. + 0.3 * mode as f64, 0.),
        ));
    }
    for (a, b, c) in [
        (0, 1, C64::new(-0.4, 0.)),
        (2, 3, C64::new(-0.4, 0.)),
        (0, 3, C64::new(0., 0.15)),
        (1, 2, C64::new(0., -0.15)),
        (0, 2, C64::new(0.05, 0.02)),
    ] {
        terms.push((vec![(a, true), (b, false)], c));
        terms.push((vec![(b, true), (a, false)], c.conj()));
    }
    for (p, u) in [(0, 0.6), (1, 0.5)] {
        terms.push((
            vec![(p, true), (p + 2, true), (p + 2, false), (p, false)],
            C64::new(u, 0.),
        ));
    }
    terms
}

/// A spin-free three-orbital toy with one spatial Z2 (orbital 1 odd) over the modes `p` (alpha)
/// and `3 + p` (beta).
fn spin_free_terms() -> Ladders {
    let m = 3;
    let odd = [false, true, false];
    let mut terms = Vec::new();
    for p in 0..m {
        for spin in [0, m] {
            terms.push((
                vec![(spin + p, true), (spin + p, false)],
                C64::new(-1. + 0.3 * p as f64, 0.),
            ));
        }
    }
    for spin in [0, m] {
        terms.push((vec![(spin, true), (spin + 2, false)], C64::new(-0.2, 0.)));
        terms.push((vec![(spin + 2, true), (spin, false)], C64::new(-0.2, 0.)));
    }
    for p in 0..m {
        for q in 0..m {
            for r in 0..m {
                for s in 0..m {
                    if [p, q, r, s].iter().filter(|&&o| odd[o]).count() % 2 == 0 {
                        let u = 0.5 / (1 + p.abs_diff(r) + q.abs_diff(s)) as f64;
                        terms.push((
                            vec![(p, true), (m + q, true), (m + s, false), (r, false)],
                            C64::new(u, 0.),
                        ));
                    }
                }
            }
        }
    }
    terms
}

/// The same terms with the alpha and beta modes of each orbital replaced by their plus and minus
/// combinations, `a_p = (b_p + b_{m+p}) / sqrt 2` and `a_{m+p} = (b_p - b_{m+p}) / sqrt 2`: the
/// spin flip is then a Z string on the minus modes.
fn flip_basis(terms: &Ladders, m: usize) -> Ladders {
    let root = std::f64::consts::FRAC_1_SQRT_2;
    let mut out = Vec::new();
    for (ladders, c) in terms {
        let mut partial: Vec<(Vec<(usize, bool)>, f64)> = vec![(Vec::new(), 1.)];
        for &(mode, dagger) in ladders {
            let (p, beta) = (mode % m, mode >= m);
            let mut next = Vec::new();
            for (string, weight) in &partial {
                for (target, sign) in [(p, 1.), (m + p, if beta { -1. } else { 1. })] {
                    let mut s = string.clone();
                    s.push((target, dagger));
                    next.push((s, weight * root * sign));
                }
            }
            partial = next;
        }
        out.extend(partial.into_iter().map(|(s, w)| (s, *c * w)));
    }
    out
}

/// The half-filled Hubbard dimer, `-t sum c+ c + U sum (n_up - 1/2)(n_dn - 1/2)`: no site term.
fn hubbard_dimer(ctx: &Context) -> Operator {
    let (t, u) = (1., 2.);
    let mut terms: Ladders = Vec::new();
    for (a, b) in [(0, 1), (2, 3)] {
        terms.push((vec![(a, true), (b, false)], C64::new(-t, 0.)));
        terms.push((vec![(b, true), (a, false)], C64::new(-t, 0.)));
    }
    for site in 0..2 {
        let (up, down) = (site, site + 2);
        terms.push((
            vec![(up, true), (down, true), (down, false), (up, false)],
            C64::new(u, 0.),
        ));
        for mode in [up, down] {
            terms.push((vec![(mode, true), (mode, false)], C64::new(-u / 2., 0.)));
        }
    }
    Encoding::new("jordan_wigner", 4, [1, 1])
        .unwrap()
        .map_fermion(ctx, &terms)
        .unwrap()
}

#[test]
fn the_commuting_pauli_group_of_a_molecular_hamiltonian_is_its_z_kernel() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let mut cases: Vec<(String, Operator, Encoding)> = Vec::new();
    for (name, mapping) in [
        ("H2", "jordan_wigner"),
        ("H2", "parity"),
        ("H2", "parity_reduced"),
        ("H2", "bravyi_kitaev"),
        ("LiH", "jordan_wigner"),
        ("LiH", "parity_reduced"),
        ("LiH", "bravyi_kitaev"),
        ("H2O", "jordan_wigner"),
        ("H2O", "parity_reduced"),
        ("H2O", "bravyi_kitaev"),
    ] {
        let (h, e) = molecule(&ctx, name, mapping);
        cases.push((format!("{name} {mapping}"), h, e));
    }
    // A hand-built model whose reduced parity register has no Z symmetry at all (the toy with a
    // hopping between orbitals of different parity), the empty-kernel case beside the
    // parity-reduced LiH above; and the two models whose classes are known by hand.
    let mut broken = spin_free_terms();
    for spin in [0, 3] {
        broken.push((vec![(spin, true), (spin + 1, false)], C64::new(-0.1, 0.)));
        broken.push((vec![(spin + 1, true), (spin, false)], C64::new(-0.1, 0.)));
    }
    let e = Encoding::new("parity_reduced", 6, [1, 1]).unwrap();
    let h = e.map_fermion(&ctx, &broken).unwrap();
    assert_eq!(counts(&h).z_kernel, 0, "the broken toy has no Z symmetry");
    cases.push(("broken toy parity_reduced".into(), h, e));
    for (name, characters, particles) in [
        ("C2v water", &WATER[..], [4, 4]),
        ("C2v LiH", &LIH[..], [1, 1]),
    ] {
        let (number, _) = c2v(&ctx, characters, particles);
        let e = Encoding::new("jordan_wigner", 2 * characters.len(), particles).unwrap();
        cases.push((
            name.to_string(),
            number.hamiltonian.copy_into(&ctx).unwrap(),
            e,
        ));
    }
    for (mesh, momenta) in [([4, 1, 1], [0, 1, 2, 3]), ([2, 1, 1], [0, 1, 0, 1])] {
        let orbital_k: Vec<[i64; 3]> = momenta.iter().map(|&k| [k, 0, 0]).collect();
        let (e, h) = chain(&ctx, mesh, &orbital_k);
        cases.push((format!("Bloch chain {mesh:?}"), h, e));
    }
    for (name, h, encoding) in cases {
        let c = counts(&h);
        let found = Taper::find(&ctx, &h, encoding.reference())
            .unwrap()
            .map_or(0, |t| t.generators.len());
        println!(
            "{name}: {} qubits, Z kernel {}, commuting Pauli group {}, diagonal rank {}, odd-Y terms {}",
            c.n, c.z_kernel, c.general, c.diagonal_rank, c.odd_y
        );
        // The reason, and the consequence: no Pauli with an X part commutes with the terms.
        assert_eq!(
            c.diagonal_rank, c.n,
            "{name}: the diagonal spans the register"
        );
        assert_eq!(c.general, c.z_kernel, "{name}: nothing beyond the Z kernel");
        assert_eq!(found, c.z_kernel, "{name}: the search finds the kernel");
        // Complex conjugation: the matrix is real, in every encoding (a real orbital basis).
        assert_eq!(c.odd_y, 0, "{name}: a real Hamiltonian");
    }
}

#[test]
fn a_spinor_hamiltonian_is_complex_and_has_no_more_than_its_z_kernel() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    for mapping in ["jordan_wigner", "parity", "bravyi_kitaev"] {
        let encoding = Encoding::new(mapping, 4, [1, 1]).unwrap();
        let h = encoding.map_fermion(&ctx, &spinor_terms()).unwrap();
        let c = counts(&h);
        println!(
            "spinor {mapping}: Z kernel {}, commuting Pauli group {}, odd-Y terms {}",
            c.z_kernel, c.general, c.odd_y
        );
        // The total parity alone, and the matrix is not real (so no antiunitary restriction of
        // the state to real amplitudes either).
        assert_eq!((c.z_kernel, c.general), (1, 1), "spinor {mapping}");
        assert!(c.odd_y > 0, "spinor {mapping}: a complex Hamiltonian");
    }
}

#[test]
fn a_hamiltonian_with_no_site_term_has_symmetries_beyond_its_z_kernel() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    // XX + ZZ: ZZ and XX commute with both terms, and the diagonal (ZZ) spans one of two Zs.
    // The reference |00> has <XX> = 0, so it does not say which XX sector to keep: such a
    // symmetry cannot be tapered with a determinant reference.
    let one = C64::new(1., 0.);
    let h = Operator::new(&ctx, 2, &[("XX".into(), one), ("ZZ".into(), one)]).unwrap();
    let c = counts(&h);
    assert_eq!((c.z_kernel, c.general, c.diagonal_rank), (1, 2, 1));
    // The half-filled Hubbard dimer has no diagonal term that spans the register, and its
    // commuting group is larger than its Z kernel (the extra strings are the model's
    // particle-hole and pseudospin symmetries; the test counts them and does not identify them).
    let dimer = hubbard_dimer(&ctx);
    let c = counts(&dimer);
    println!(
        "Hubbard dimer: Z kernel {}, commuting Pauli group {}, diagonal rank {}",
        c.z_kernel, c.general, c.diagonal_rank
    );
    assert!(c.diagonal_rank < c.n);
    assert!(
        c.general > c.z_kernel,
        "{} against {}",
        c.general,
        c.z_kernel
    );
}

#[test]
fn a_tapered_register_has_no_commuting_pauli_symmetry_left() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    for (name, mapping) in [
        ("H2", "jordan_wigner"),
        ("LiH", "jordan_wigner"),
        ("H2O", "jordan_wigner"),
    ] {
        let (h, encoding) = molecule(&ctx, name, mapping);
        let taper = Taper::find(&ctx, &h, encoding.reference())
            .unwrap()
            .unwrap();
        let tapered = taper.hamiltonian(&ctx, &h).unwrap();
        let c = counts(&tapered);
        println!(
            "{name} {mapping}: tapered to {} qubits, commuting Pauli group {}",
            c.n, c.general
        );
        assert_eq!(c.general, 0, "{name}: a symmetry the Clifford left behind");
    }
}

/// The kets of `problem`'s basis with the alpha and beta strings exchanged, as rows: the
/// fermionic spin flip `a+_(i alpha) <-> a+_(i beta)` on a determinant basis with equal alpha and
/// beta numbers (otherwise the flip leaves the sector, and this refuses). A determinant
/// `a+_(alpha string) a+_(beta string) |0>` becomes the beta-labeled string followed by the
/// alpha-labeled one; putting the alpha block back in front exchanges two blocks of `N_alpha` and
/// `N_beta` creation operators, which is the sign `(-1)^(N_alpha N_beta)` returned. It applies to
/// every determinant, a fixed one (alpha string equal to the beta string) included: a fixed
/// determinant has the flip eigenvalue `sign`, not `+1`.
fn flip_rows(problem: &QuantumProblem, particles: [usize; 2], m: usize) -> (Vec<usize>, f64) {
    assert_eq!(
        particles[0], particles[1],
        "the spin flip leaves a sector of unequal spin numbers"
    );
    let kets = problem.basis.as_ref().unwrap().indices.as_slice();
    let rows = kets
        .iter()
        .map(|&ket| {
            let occupation = problem.encoding.decode(ket);
            let (alpha, beta) = (occupation >> m, occupation & ((1 << m) - 1));
            let flipped = problem.encoding.encode((beta << m) | alpha);
            kets.binary_search(&flipped)
                .expect("the flip stays in the sector")
        })
        .collect();
    let sign = if particles[0] * particles[1] % 2 == 1 {
        -1.
    } else {
        1.
    };
    (rows, sign)
}

#[test]
fn the_spin_flip_commutes_with_the_hamiltonian_and_splits_the_sector_but_adds_no_qubit() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    // In the basis where the flip is a Z string on the minus modes, the commuting Pauli group is
    // the same size as in the spin basis: the flip trades the two spin parities for the total
    // parity and itself.
    let toy = spin_free_terms();
    let encoding = Encoding::new("jordan_wigner", 6, [1, 1]).unwrap();
    let spin = counts(&encoding.map_fermion(&ctx, &toy).unwrap());
    let flip = counts(&encoding.map_fermion(&ctx, &flip_basis(&toy, 3)).unwrap());
    println!(
        "toy: spin basis {} / {}, flip basis {} / {} (Z kernel / commuting group)",
        spin.z_kernel, spin.general, flip.z_kernel, flip.general
    );
    assert_eq!((spin.z_kernel, spin.general), (3, 3));
    assert_eq!((flip.z_kernel, flip.general), (3, 3));
    // On the C2v water model (4 + 4 electrons in six orbitals) the flip maps the number sector
    // and the symmetry sector onto themselves, commutes with `H`, and halves each: its +1 block
    // holds the diagonal determinants and one of each flipped pair.
    let (number, restricted) = c2v(&ctx, &WATER, [4, 4]);
    for (name, problem, expected) in [
        ("number sector", &number, (120, 105)),
        ("symmetry sector", &restricted, (40, 25)),
    ] {
        let flip = flip_blocks(&ctx, problem, [4, 4], 6);
        println!(
            "{name}: {} determinants, flip commutator {:.2e}, +1 block {}, -1 block {}",
            flip.dimension, flip.commutator, flip.plus, flip.minus
        );
        assert!(
            flip.commutator < 1e-12,
            "{name}: [H, F] = {}",
            flip.commutator
        );
        assert_eq!((flip.plus, flip.minus), expected, "{name}");
        // The ground state is a flip singlet: it lies in the +1 block.
        assert!(
            flip.ground_gap < 1e-10,
            "{name}: the ground state is in the +1 block"
        );
    }
}

/// The spin flip of a sector, split into its eigenvalue blocks.
struct FlipBlocks {
    dimension: usize,
    /// The largest element of `[H, F]`.
    commutator: f64,
    /// The sizes of the `+1` and `-1` eigenspaces of `F`.
    plus: usize,
    minus: usize,
    /// The lowest eigenvalue of `H` restricted to the `+1` block, minus that of `H`.
    ground_gap: f64,
}

/// The flip `F` of `problem`'s sector (`particles` electrons, equal in the two spins, over `m`
/// spatial orbitals) against its Hamiltonian. `F` maps a determinant to `sign` times its exchanged
/// image: a fixed determinant is an eigenvector with eigenvalue `sign`, a pair `i != j` gives
/// `(|i> + sign |j>) / sqrt 2` (eigenvalue `+1`) and `(|i> - sign |j>) / sqrt 2` (eigenvalue `-1`).
fn flip_blocks(
    ctx: &Context,
    problem: &QuantumProblem,
    particles: [usize; 2],
    m: usize,
) -> FlipBlocks {
    let (rows, sign) = flip_rows(problem, particles, m);
    let d = rows.len();
    let basis = problem.basis.as_ref().unwrap();
    let dense = problem.hamiltonian.dense(ctx, basis).unwrap();
    let h = DMatrix::from_fn(d, d, |i, j| dense.as_slice()[i * d + j].re);
    let flip = DMatrix::from_fn(d, d, |i, j| if rows[j] == i { sign } else { 0. });
    let commutator = (&h * &flip - &flip * &h).amax();
    let fixed = rows.iter().enumerate().filter(|&(i, &j)| i == j).count();
    let pairs = (d - fixed) / 2;
    let (plus, minus) = if sign > 0. {
        (fixed + pairs, pairs)
    } else {
        (pairs, fixed + pairs)
    };
    let lowest = |m: &DMatrix<f64>| {
        m.clone()
            .symmetric_eigen()
            .eigenvalues
            .iter()
            .fold(f64::INFINITY, |a, &b| a.min(b))
    };
    // One column of the +1 block per orbit of the flip: a fixed determinant only when its
    // eigenvalue is +1.
    let orbits: Vec<(usize, usize)> = rows
        .iter()
        .copied()
        .enumerate()
        .filter(|&(i, j)| i < j || (i == j && sign > 0.))
        .collect();
    assert_eq!(orbits.len(), plus, "one column per orbit");
    let mut v = DMatrix::zeros(d, plus);
    for (column, &(i, j)) in orbits.iter().enumerate() {
        if i == j {
            v[(i, column)] = 1.;
        } else {
            v[(i, column)] = std::f64::consts::FRAC_1_SQRT_2;
            v[(j, column)] = sign * std::f64::consts::FRAC_1_SQRT_2;
        }
    }
    let ground_gap = (lowest(&(v.transpose() * &h * &v)) - lowest(&h)).abs();
    FlipBlocks {
        dimension: d,
        commutator,
        plus,
        minus,
        ground_gap,
    }
}

/// With an odd number of electrons per spin the flip has `sign = -1`: a fixed determinant is in
/// the `-1` block, and the `+1` block is the pairs alone. Three alpha and three beta electrons in
/// the six orbitals of the water model: 400 determinants, 20 of them fixed.
#[test]
fn the_spin_flip_with_odd_spin_numbers_puts_the_fixed_determinants_in_the_minus_block() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let (number, _) = c2v(&ctx, &WATER, [3, 3]);
    let flip = flip_blocks(&ctx, &number, [3, 3], 6);
    println!(
        "number sector 3 + 3: {} determinants, flip commutator {:.2e}, +1 block {}, -1 block {}",
        flip.dimension, flip.commutator, flip.plus, flip.minus
    );
    assert_eq!(flip.dimension, 400);
    assert!(flip.commutator < 1e-12, "[H, F] = {}", flip.commutator);
    assert_eq!((flip.plus, flip.minus), (190, 210));
}
