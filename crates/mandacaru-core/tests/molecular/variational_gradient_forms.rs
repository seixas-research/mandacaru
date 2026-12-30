//! The structured pieces of the variational gradient (`molecular::variational_gradient`) against
//! the dense `m^4` objects they replace, on a small synthetic Coulomb pair matrix.
//!
//! * every piece of the two-body density (the model block, the Fock-type response, an
//!   occupied-virtual block of one spin, an alpha-beta block) rebuilds the symmetrized pair matrix of
//!   the dense density to roundoff, and `sum_k lambda_k J(x_k) x_k` is the generalized Fock of the
//!   symmetrized density;
//! * the factor kernels (`(ia|jb)`, the model block, the Fock response) equal the dense
//!   `transform::four` contractions;
//! * the orbital Hessian built from blocks of the factors, applied matrix-free, and solved by
//!   conjugate gradients equals the dense one and its LU solve, for both spin structures.
use mandacaru_math::{Context, Result, C64};
use mandacaru_molecular::{
    integrals::cholesky_from_columns, integrals::Eri, transform, variational_gradient::cphf,
    variational_gradient::cphf::Hessian, variational_gradient::forms::cross_forms,
    variational_gradient::forms::exchange_forms, variational_gradient::forms::model_forms,
    variational_gradient::forms::pair_forms, variational_gradient::forms::FormSet,
    variational_gradient::kernels::fock_response, variational_gradient::kernels::Factors,
    variational_gradient::Form,
};
use mandacaru_paw::pair_leaves::PairColumns;
use nalgebra::{DMatrix, DVector};

/// Deterministic pseudo-random numbers in `[-1, 1]`.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2. - 1.
    }
    fn matrix(&mut self, rows: usize, cols: usize) -> DMatrix<f64> {
        DMatrix::from_fn(rows, cols, |_, _| self.next())
    }
    /// An orthogonal `m x m` matrix.
    fn orthogonal(&mut self, m: usize) -> DMatrix<f64> {
        self.matrix(m, m).qr().q()
    }
}

/// A positive semi-definite pair matrix `F F^T` of rank `r`, read column by column.
struct Columns {
    m: usize,
    f: DMatrix<f64>,
}
impl PairColumns for Columns {
    fn m(&self) -> usize {
        self.m
    }
    fn diagonal(&self) -> Result<Vec<f64>> {
        Ok((0..self.f.nrows())
            .map(|a| self.f.row(a).norm_squared())
            .collect())
    }
    fn column(&self, pivot: usize) -> Result<Vec<f64>> {
        let row = self.f.row(pivot).transpose();
        Ok((&self.f * row).as_slice().to_vec())
    }
    fn departures(&self) -> (f64, f64) {
        (0., 0.)
    }
}

fn synthetic(ctx: &Context, m: usize, rank: usize, rng: &mut Rng) -> Eri {
    let pairs = m * (m + 1) / 2;
    let f = rng.matrix(pairs, rank) * 0.3;
    cholesky_from_columns(ctx, &Columns { m, f }, 1e-13, None).unwrap()
}

/// `<pq|rs>` of the orbital sets (columns), row-major `[p][q][r][s]`.
fn dense(ctx: &Context, eri: &Eri, sets: [&DMatrix<f64>; 4]) -> Vec<f64> {
    let complex = sets.map(|c| c.map(|v| C64::new(v, 0.)));
    let g = transform::four(
        ctx,
        eri,
        [&complex[0], &complex[1], &complex[2], &complex[3]],
    )
    .unwrap();
    g.as_slice().iter().map(|v| v.re).collect()
}

/// The symmetrized pair matrix `G[(p r), (q s)]` of a physicists'-order density.
fn pair_matrix(gamma: &[f64], m: usize) -> DMatrix<f64> {
    let at = |p: usize, q: usize, r: usize, s: usize| gamma[((p * m + q) * m + r) * m + s];
    let raw = DMatrix::from_fn(m * m, m * m, |a, b| {
        let (p, r, q, s) = (a / m, a % m, b / m, b % m);
        0.25 * (at(p, q, r, s) + at(r, q, p, s) + at(p, s, r, q) + at(r, s, p, q))
    });
    (&raw + raw.transpose()) * 0.5
}

fn forms_matrix(forms: &[Form], m: usize) -> DMatrix<f64> {
    let mut g = DMatrix::zeros(m * m, m * m);
    for form in forms {
        let x = form.dense();
        let v = DVector::from_fn(m * m, |a, _| x[(a / m, a % m)]);
        g += &v * v.transpose() * form.lambda;
    }
    g
}

fn assert_close(a: &DMatrix<f64>, b: &DMatrix<f64>, what: &str) {
    let worst = (a - b).abs().max();
    println!("{what}: max difference {worst:.3e}");
    assert!(worst < 1e-10, "{what}: {worst:.3e}");
}

#[test]
fn every_piece_of_the_two_body_density_rebuilds_its_symmetrized_pair_matrix() {
    let (m, t, o) = (6, 4, 2);
    let v = m - o;
    let mut rng = Rng(1);
    let at = |p: usize, q: usize, r: usize, s: usize| ((p * m + q) * m + r) * m + s;

    // The model block: a raw (unsymmetrized) density over t orbitals, carried by a rotation.
    let rt = rng.orthogonal(m).columns(0, t).into_owned();
    let raw: Vec<f64> = (0..t.pow(4)).map(|_| rng.next()).collect();
    let mut lifted = vec![0.; m.pow(4)];
    for p in 0..m {
        for q in 0..m {
            for r in 0..m {
                for s in 0..m {
                    let mut sum = 0.;
                    for a in 0..t {
                        for b in 0..t {
                            for c in 0..t {
                                for d in 0..t {
                                    sum += rt[(p, a)]
                                        * rt[(q, b)]
                                        * rt[(r, c)]
                                        * rt[(s, d)]
                                        * raw[((a * t + b) * t + c) * t + d];
                                }
                            }
                        }
                    }
                    lifted[at(p, q, r, s)] = sum;
                }
            }
        }
    }
    let mut set = FormSet::new();
    model_forms(&mut set, &raw, t, &rt).unwrap();
    assert_close(
        &forms_matrix(&set.finish().unwrap(), m),
        &pair_matrix(&lifted, m),
        "model block",
    );

    // The Fock-type response sum_pq L_pq [2 (pq|kk) - (pk|kq)] over k < o.
    let l = {
        let x = rng.matrix(m, m);
        (&x + x.transpose()) * 0.5
    };
    let mut gamma = vec![0.; m.pow(4)];
    for p in 0..m {
        for q in 0..m {
            for k in 0..o {
                gamma[at(p, k, q, k)] += 4. * l[(p, q)];
                gamma[at(p, k, k, q)] -= 2. * l[(p, q)];
            }
        }
    }
    let mut set = FormSet::new();
    let doubly = DMatrix::from_fn(m, m, |p, q| if p == q && p < o { 2. } else { 0. });
    cross_forms(&mut set, &l, &doubly, 1.);
    exchange_forms(&mut set, &l, &DMatrix::identity(m, o), -1.).unwrap();
    println!("Fock-type response: {} forms", set.len());
    let fock_forms = set.finish().unwrap();
    assert_close(
        &forms_matrix(&fock_forms, m),
        &pair_matrix(&gamma, m),
        "Fock-type response",
    );

    // An occupied-virtual block of one spin: Gamma_{i j a b} += 2 c over (co, co, cv, cv).
    let q_frame = rng.orthogonal(m);
    let (co, cv) = (
        q_frame.columns(0, o).into_owned(),
        q_frame.columns(o, v).into_owned(),
    );
    let c = rng.matrix(o * v, o * v);
    let mut gamma = vec![0.; m.pow(4)];
    for p in 0..m {
        for q in 0..m {
            for r in 0..m {
                for s in 0..m {
                    let mut sum = 0.;
                    for i in 0..o {
                        for a in 0..v {
                            for j in 0..o {
                                for b in 0..v {
                                    sum += 2.
                                        * c[(i * v + a, j * v + b)]
                                        * co[(p, i)]
                                        * co[(q, j)]
                                        * cv[(r, a)]
                                        * cv[(s, b)];
                                }
                            }
                        }
                    }
                    gamma[at(p, q, r, s)] = sum;
                }
            }
        }
    }
    let mut set = FormSet::new();
    pair_forms(&mut set, &[(&co, &cv)], &c, 0.5).unwrap();
    let block_forms = set.finish().unwrap();
    // The symmetrized pair matrix of this raw density is the eight-fold average; the pieces
    // are exactly that matrix, so the generalized Fock below is the one of the dense density.
    let reference = pair_matrix(&gamma, m);
    assert_close(
        &forms_matrix(&block_forms, m),
        &reference,
        "occupied-virtual block",
    );

    // An alpha-beta block over two different orbital sets.
    let (qa, qb) = (rng.orthogonal(m), rng.orthogonal(m));
    let (oa, ob) = (2, 1);
    let (va, vb) = (m - oa, m - ob);
    let (coa, cva) = (
        qa.columns(0, oa).into_owned(),
        qa.columns(oa, va).into_owned(),
    );
    let (cob, cvb) = (
        qb.columns(0, ob).into_owned(),
        qb.columns(ob, vb).into_owned(),
    );
    let cross = rng.matrix(oa * va, ob * vb);
    let mut gamma = vec![0.; m.pow(4)];
    for p in 0..m {
        for q in 0..m {
            for r in 0..m {
                for s in 0..m {
                    let mut sum = 0.;
                    for i in 0..oa {
                        for a in 0..va {
                            for j in 0..ob {
                                for b in 0..vb {
                                    sum += 2.
                                        * cross[(i * va + a, j * vb + b)]
                                        * coa[(p, i)]
                                        * cob[(q, j)]
                                        * cva[(r, a)]
                                        * cvb[(s, b)];
                                }
                            }
                        }
                    }
                    gamma[at(p, q, r, s)] = sum;
                }
            }
        }
    }
    let n = oa * va + ob * vb;
    let mut joined = DMatrix::zeros(n, n);
    joined
        .view_mut((0, oa * va), (oa * va, ob * vb))
        .copy_from(&cross);
    joined
        .view_mut((oa * va, 0), (ob * vb, oa * va))
        .copy_from(&cross.transpose());
    let mut set = FormSet::new();
    pair_forms(&mut set, &[(&coa, &cva), (&cob, &cvb)], &joined, 0.25).unwrap();
    assert_close(
        &forms_matrix(&set.finish().unwrap(), m),
        &pair_matrix(&gamma, m),
        "alpha-beta block",
    );

    // The generalized Fock of a symmetrized density: F_rp = sum_k lambda_k (J(x_k) x_k)_rp.
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let eri = synthetic(&ctx, m, 9, &mut rng);
    let identity = DMatrix::<f64>::identity(m, m);
    let phys = dense(&ctx, &eri, [&identity, &identity, &identity, &identity]);
    let factors = Factors::new(&eri).unwrap();
    let symmetrized: Vec<f64> = (0..m.pow(4))
        .map(|f| {
            let (p, q, r, s) = (f / m.pow(3), (f / m.pow(2)) % m, (f / m) % m, f % m);
            // the eight-fold average of the dense MP2-like density `gamma`.
            let g = |a, b, c, d| reference[(a * m + c, b * m + d)];
            g(p, q, r, s)
        })
        .collect();
    let mut expected = DMatrix::zeros(m, m);
    for r in 0..m {
        for p in 0..m {
            let mut sum = 0.;
            for q in 0..m {
                for s in 0..m {
                    for u in 0..m {
                        sum += phys[at(r, q, s, u)] * symmetrized[at(p, q, s, u)];
                    }
                }
            }
            expected[(r, p)] = sum;
        }
    }
    let mut got = DMatrix::zeros(m, m);
    for form in &block_forms {
        let x = form.dense();
        got += factors.coulomb(&x) * &x * form.lambda;
    }
    assert_close(
        &got,
        &expected,
        "generalized Fock of the symmetrized density",
    );
}

#[test]
fn the_factor_kernels_equal_the_dense_contractions() {
    let (m, o, t) = (7, 2, 3);
    let v = m - o;
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let mut rng = Rng(2);
    let eri = synthetic(&ctx, m, 11, &mut rng);
    let c = rng.orthogonal(m);
    let rt = rng.orthogonal(m).columns(0, t).into_owned();
    let ct = &c * &rt;
    let phys = dense(&ctx, &eri, [&c, &c, &c, &c]);
    let chem = |p: usize, q: usize, r: usize, s: usize| phys[((p * m + r) * m + q) * m + s];
    let factors = Factors::new(&eri).unwrap();
    let (co, cv) = (c.columns(0, o).into_owned(), c.columns(o, v).into_owned());
    let ov = factors.ov_matrix(&co, &cv);
    let mut worst = 0f64;
    for i in 0..o {
        for a in 0..v {
            for j in 0..o {
                for b in 0..v {
                    worst =
                        worst.max((ov[(i * v + a, j * v + b)] - chem(i, o + a, j, o + b)).abs());
                }
            }
        }
    }
    println!("(ia|jb): max difference {worst:.3e}");
    assert!(worst < 1e-12);

    // (r c | b d), r a canonical orbital and the others model orbitals.
    let block = factors.model_block(&c, &ct);
    let mixed = dense(&ctx, &eri, [&c, &ct, &ct, &ct]);
    let mut worst = 0f64;
    for r in 0..m {
        for k in 0..t {
            for b in 0..t {
                for d in 0..t {
                    // mixed[r][b][k][d] = <r b| k d> = (r k | b d).
                    let reference = mixed[((r * t + b) * t + k) * t + d];
                    worst = worst.max((block[((r * t + k) * t + b) * t + d] - reference).abs());
                }
            }
        }
    }
    println!("model block: max difference {worst:.3e}");
    assert!(worst < 1e-12);

    // (J - K/2)(x) in the orbital basis.
    let x = {
        let y = rng.matrix(m, m);
        (&y + y.transpose()) * 0.5
    };
    let got = fock_response(&eri, &c, &x);
    let expected = DMatrix::from_fn(m, m, |p, q| {
        let mut sum = 0.;
        for r in 0..m {
            for s in 0..m {
                sum += x[(r, s)] * (chem(p, q, r, s) - 0.5 * chem(p, r, s, q));
            }
        }
        sum
    });
    assert_close(&got, &expected, "Fock response");
}

/// A Hessian that is positive definite: the orbital-energy gaps dominate the coupling.
fn energies(m: usize, o: usize) -> Vec<f64> {
    (0..m)
        .map(|p| {
            if p < o {
                -1. + 0.1 * p as f64
            } else {
                2. + 0.2 * p as f64
            }
        })
        .collect()
}

fn check_hessian(hessian: &dyn Hessian, what: &str) {
    let size = hessian.dimension();
    let dense = hessian.dense().unwrap();
    let mut worst = 0f64;
    for column in 0..size {
        let mut unit = DVector::zeros(size);
        unit[column] = 1.;
        let applied = hessian.apply(&unit).unwrap();
        worst = worst.max((applied - dense.column(column)).abs().max());
    }
    println!("{what}: operator against dense Hessian, max difference {worst:.3e}");
    assert!(worst < 1e-12, "{what}: {worst:.3e}");
    let asymmetry = (&dense - dense.transpose()).abs().max();
    assert!(asymmetry < 1e-12, "{what}: asymmetry {asymmetry:.3e}");
    let mut rng = Rng(7);
    let rhs = DVector::from_fn(size, |_, _| rng.next());
    let (direct, direct_residual) = cphf::solve(hessian, &rhs, usize::MAX).unwrap();
    let (iterative, iterative_residual) = cphf::solve(hessian, &rhs, 0).unwrap();
    let difference = (&direct - &iterative).abs().max();
    println!(
        "{what}: LU residual {direct_residual:.2e}, conjugate gradients residual {iterative_residual:.2e}, solutions differ by {difference:.3e}"
    );
    assert!(difference < 1e-10 && iterative_residual < 1e-10);
}

#[test]
fn the_orbital_hessian_is_the_same_dense_blockwise_and_matrix_free() {
    let m = 7;
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let mut rng = Rng(3);
    let eri = synthetic(&ctx, m, 11, &mut rng);
    let c = rng.orthogonal(m);
    let o = 2;
    let eps = energies(m, o);
    let closed = cphf::Closed {
        eri: &eri,
        c: &c,
        o,
        energies: &eps,
        reaction: None,
    };
    check_hessian(&closed, "closed shell");
    // The dense Hessian is the response of unit rotations: H e_(b j) = [(J - K/2)(unit)]_(a i).
    let dense_closed = closed.dense().unwrap();
    let v = m - o;
    for b in 0..v {
        for j in 0..o {
            let mut unit = DMatrix::zeros(m, m);
            unit[(o + b, j)] = 2.;
            unit[(j, o + b)] = 2.;
            let response = fock_response(&eri, &c, &unit);
            for a in 0..v {
                for i in 0..o {
                    let mut value = response[(o + a, i)];
                    if (a, i) == (b, j) {
                        value += eps[o + b] - eps[j];
                    }
                    assert!((dense_closed[(a * o + i, b * o + j)] - value).abs() < 1e-12);
                }
            }
        }
    }
    let c_beta = rng.orthogonal(m);
    let eps_beta = energies(m, 1);
    let open = cphf::Open {
        eri: &eri,
        c: [&c, &c_beta],
        nocc: [o, 1],
        energies: [&eps, &eps_beta],
        reaction: None,
    };
    check_hessian(&open, "unrestricted");
}

#[test]
fn a_fock_response_far_larger_than_the_density_it_couples_to_keeps_its_precision() {
    // A near-degenerate pair of orbital energies makes the response L orders of magnitude larger
    // than the occupied density; the Coulomb cross density must not be the difference of two huge
    // nearly equal forms.
    let (m, o) = (6, 2);
    let mut rng = Rng(9);
    let at = |p: usize, q: usize, r: usize, s: usize| ((p * m + q) * m + r) * m + s;
    let l = {
        let x = rng.matrix(m, m);
        (&x + x.transpose()) * 0.5e4
    };
    let mut gamma = vec![0.; m.pow(4)];
    for p in 0..m {
        for q in 0..m {
            for k in 0..o {
                gamma[at(p, k, q, k)] += 4. * l[(p, q)];
                gamma[at(p, k, k, q)] -= 2. * l[(p, q)];
            }
        }
    }
    let mut set = FormSet::new();
    let doubly = DMatrix::from_fn(m, m, |p, q| if p == q && p < o { 2. } else { 0. });
    cross_forms(&mut set, &l, &doubly, 1.);
    exchange_forms(&mut set, &l, &DMatrix::identity(m, o), -1.).unwrap();
    let rebuilt = forms_matrix(&set.finish().unwrap(), m);
    let reference = pair_matrix(&gamma, m);
    let relative = (&rebuilt - &reference).abs().max() / reference.abs().max();
    println!("large Fock response: relative difference {relative:.3e}");
    assert!(relative < 1e-13, "{relative:.3e}");
}

#[test]
fn a_rank_deficient_occupied_virtual_block_is_carried_exactly() {
    // Y = u w^T has one vanishing singular value: a singular-value split of the block is wrong by
    // 1e-5 on such blocks (nalgebra's SVD of a wide matrix), so the forms never factor it.
    let (m, o) = (16, 2);
    let v = m - o;
    let mut rng = Rng(13);
    let q_frame = rng.orthogonal(m);
    let (co, cv) = (
        q_frame.columns(0, o).into_owned(),
        q_frame.columns(o, v).into_owned(),
    );
    let mut matrix = DMatrix::zeros(o * v, o * v);
    for _ in 0..3 {
        let (a, b) = (rng.matrix(o, 1), rng.matrix(1, v));
        let block = a * b;
        let y = DVector::from_fn(o * v, |f, _| block[(f / v, f % v)]);
        matrix += &y * y.transpose() * rng.next();
    }
    let mut set = FormSet::new();
    pair_forms(&mut set, &[(&co, &cv)], &matrix, 0.5).unwrap();
    let rebuilt = forms_matrix(&set.finish().unwrap(), m);
    // The pair matrix of 0.5 sum M w w^T symmetrized by hand: w_ia = co_i cv_a^T + cv_a co_i^T.
    let mut expected = DMatrix::zeros(m * m, m * m);
    for i in 0..o {
        for a in 0..v {
            let w = DMatrix::from_fn(m, m, |p, r| {
                co[(p, i)] * cv[(r, a)] + cv[(p, a)] * co[(r, i)]
            });
            let wv = DVector::from_fn(m * m, |f, _| w[(f / m, f % m)]);
            for j in 0..o {
                for b in 0..v {
                    let w2 = DMatrix::from_fn(m, m, |p, r| {
                        co[(p, j)] * cv[(r, b)] + cv[(p, b)] * co[(r, j)]
                    });
                    let w2v = DVector::from_fn(m * m, |f, _| w2[(f / m, f % m)]);
                    expected += &wv
                        * w2v.transpose()
                        * (0.5
                            * 0.5
                            * (matrix[(i * v + a, j * v + b)] + matrix[(j * v + b, i * v + a)]));
                }
            }
        }
    }
    assert_close(&rebuilt, &expected, "rank-deficient blocks");
}
