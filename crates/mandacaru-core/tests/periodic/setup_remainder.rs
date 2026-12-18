//! The augmentation remainder of a crystal atom (`periodic::setup::remainder`): the transforms
//! of the remainder densities of its projector pairs and the on-site Coulomb remainder (Si, Al2
//! and Al, raw projectors), and the identities they obey (Hermiticity, translation with the
//! atom, the pair symmetry of the quadrature, the phase of the atom and the basis as controls).
//! The transform is a table that ends at 12.025 Bohr^-1: a vector past its end raises. Needs
//! `MANDACARU_PAW_PATH`.
use crate::setup_gradients_support;
use crate::setup_shells_support;

use mandacaru_paw::{
    onecenter::Basis,
    onecenter::Projector,
    onecenter_dataset::{onsite_remainder, onsite_remainder_in},
};
use mandacaru_periodic::{
    setup::remainder::projector_columns, setup::remainder::Remainder, setup::shapes::Shapes,
};
use num_complex::{Complex32, Complex64};
use setup_gradients_support::*;

/// The end of the table, `(points - 1) * step`.
const TABLE_END: f64 = 12.025;

/// Vectors of the reciprocal space, short and long (up to the end of the table), and a few past it.
fn vectors() -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let inside = (0..48)
        .map(|i| {
            let t = i as f64;
            let r = 0.2 + 0.24 * t;
            let (theta, phi) = (0.37 * t + 0.1, 1.13 * t + 0.4);
            [
                r * theta.sin() * phi.cos(),
                r * theta.sin() * phi.sin(),
                r * theta.cos(),
            ]
        })
        .collect();
    let past = vec![[12.717, 0., 0.], [0., 9., 9.], [7., 7., 7.]];
    (inside, past)
}

/// `(owners, layout)` of every projector in crystal order, from the datasets of the atoms.
fn layout(case: &Case) -> (Vec<usize>, Vec<Projector>) {
    let ctx = context();
    let cell = case.cell();
    let (mut owners, mut projectors) = (Vec::new(), Vec::new());
    for (atom, a) in cell.atoms.iter().enumerate() {
        let ds = case.dataset(&ctx, atom);
        for p in setup_shells_support::projector_list(&ctx, &ds, &[a.center], true) {
            owners.push(atom);
            projectors.push(Projector {
                l: p.l,
                m: p.m,
                index: p.index,
                real: false,
            });
        }
    }
    (owners, projectors)
}

fn of_atom(case: &Case, atom: usize) -> Vec<Projector> {
    let (owners, all) = layout(case);
    projector_columns(&owners, atom)
        .into_iter()
        .map(|p| all[p])
        .collect()
}

#[test]
fn the_projector_columns_are_the_ones_of_each_atom() {
    for name in ["si", "al2", "al"] {
        let case = Case::load(name);
        let (owners, _) = layout(&case);
        for atom in 0..case.atoms() {
            let want: Vec<usize> = (0..owners.len()).filter(|&p| owners[p] == atom).collect();
            let got = projector_columns(&owners, atom);
            assert_eq!(got, want, "{name} atom {atom}");
            assert!(!got.is_empty());
        }
        assert!(projector_columns(&owners, 99).is_empty());
    }
}

#[test]
fn the_remainder_transforms_obey_their_identities() {
    for name in ["si", "al2", "al"] {
        let case = Case::load(name);
        let ctx = context();
        let cell = case.cell();
        let sites = cell.sites();
        let shapes = Shapes::new(&ctx, &sites, 20.).unwrap();
        let (g, past) = vectors();
        let norm = |v: &[f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        assert!(g.iter().all(|v| norm(v) <= TABLE_END));
        assert!(past.iter().all(|v| norm(v) > TABLE_END));
        let mut first: Option<Vec<Complex64>> = None;
        for atom in 0..case.atoms() {
            let ds = case.dataset(&ctx, atom);
            let projectors = of_atom(&case, atom);
            let n = projectors.len();
            let center = cell.atoms[atom].center;
            let remainder =
                Remainder::new(&ctx, &ds, &shapes, Basis::Raw, &projectors, center).unwrap();
            let mut got = vec![Complex64::default(); n * n * g.len()];
            remainder.transforms(&g, &mut got).unwrap();
            assert!(got.iter().any(|x| x.norm() > 1e-6), "{name} atom {atom}");
            let mut beyond = vec![Complex64::default(); n * n * past.len()];
            assert!(remainder.transforms(&past, &mut beyond).is_err());
            // Hermiticity: E_ab(g) = conj(E_ba(-g)).
            let minus: Vec<[f64; 3]> = g.iter().map(|v| [-v[0], -v[1], -v[2]]).collect();
            let mut flipped = vec![Complex64::default(); got.len()];
            remainder.transforms(&minus, &mut flipped).unwrap();
            let count = g.len();
            let mut hermitian = 0.0f64;
            for a in 0..n {
                for b in 0..n {
                    for v in 0..count {
                        hermitian = hermitian.max(
                            (got[(a * n + b) * count + v]
                                - flipped[(b * n + a) * count + v].conj())
                            .norm(),
                        );
                    }
                }
            }
            println!("{name} atom {atom}: hermiticity {hermitian:.1e}");
            assert!(hermitian < 1e-9, "{hermitian}");
            // The atom carries its transform: the same table times exp(-i g.(R1 - R0)).
            match &first {
                None => first = Some(got.clone()),
                Some(base) if projectors.len() * projectors.len() * count == base.len() => {
                    let shift = cell.atoms[atom].center;
                    let d = [
                        shift[0] - cell.atoms[0].center[0],
                        shift[1] - cell.atoms[0].center[1],
                        shift[2] - cell.atoms[0].center[2],
                    ];
                    let mut worst = 0.0f64;
                    for ab in 0..n * n {
                        for v in 0..count {
                            let angle = -(g[v][0] * d[0] + g[v][1] * d[1] + g[v][2] * d[2]);
                            let phase = Complex64::new(angle.cos(), angle.sin());
                            worst = worst
                                .max((got[ab * count + v] - base[ab * count + v] * phase).norm());
                        }
                    }
                    assert!(worst < 1e-9, "{worst}");
                }
                Some(_) => {}
            }
            // Controls: the phase of the atom dropped, and the unit coefficients of the dual basis.
            let bare =
                Remainder::new(&ctx, &ds, &shapes, Basis::Raw, &projectors, [0.; 3]).unwrap();
            let mut dropped = vec![Complex64::default(); got.len()];
            bare.transforms(&g, &mut dropped).unwrap();
            let moved = center.iter().any(|x| x.abs() > 1e-6);
            if moved {
                assert!(relative(&dropped, &got) > 1e-3);
            }
            let dual =
                Remainder::new(&ctx, &ds, &shapes, Basis::Dual, &projectors, center).unwrap();
            let mut other = vec![Complex64::default(); got.len()];
            dual.transforms(&g, &mut other).unwrap();
            assert!(relative(&other, &got) > 1e-3);
        }
    }
}

/// A vector past the end of the table raises instead of reading the last entry; the last point of
/// the table is still read.
#[test]
fn a_vector_past_the_table_end_raises() {
    let case = Case::load("si");
    let ctx = context();
    let cell = case.cell();
    let sites = cell.sites();
    let shapes = Shapes::new(&ctx, &sites, 20.).unwrap();
    let ds = case.dataset(&ctx, 0);
    let projectors = of_atom(&case, 0);
    let n = projectors.len();
    let center = cell.atoms[0].center;
    let remainder = Remainder::new(&ctx, &ds, &shapes, Basis::Raw, &projectors, center).unwrap();
    let mut out = vec![Complex64::default(); n * n];
    // The table ends at 12.025: 12.02 reads, 12.03 and 40 raise.
    remainder.transforms(&[[12.02, 0., 0.]], &mut out).unwrap();
    for far in [12.03, 40.] {
        let err = remainder.transforms(&[[0., far, 0.]], &mut out);
        assert!(err.is_err(), "|g| = {far}");
    }
}

#[test]
fn the_onsite_remainder_is_a_hermitian_pair_tensor() {
    for name in ["si", "al2", "al"] {
        let case = Case::load(name);
        let ctx = context();
        for atom in 0..case.atoms() {
            let ds = case.dataset(&ctx, atom);
            let projectors = of_atom(&case, atom);
            let n = projectors.len();
            let tensor = onsite_remainder(&ctx, &ds, Basis::Raw, &projectors).unwrap();
            let index = |a: usize, b: usize, c: usize, d: usize| ((a * n + b) * n + c) * n + d;
            let (mut hermitian, mut exchange, mut scale) = (0.0f64, 0.0f64, 0.0f64);
            for a in 0..n {
                for b in 0..n {
                    for c in 0..n {
                        for d in 0..n {
                            let w = tensor.data[index(a, b, c, d)];
                            hermitian =
                                hermitian.max((w - tensor.data[index(b, a, d, c)].conj()).norm());
                            exchange = exchange.max((w - tensor.data[index(c, d, a, b)]).norm());
                            scale = scale.max(w.norm());
                        }
                    }
                }
            }
            println!("{name} atom {atom}: onsite remainder hermitian {hermitian:.1e}, pair exchange {:.1e} of max {scale:.1e}", exchange / scale);
            assert!(scale > 1e-6 && hermitian < 1e-10 && exchange <= 5e-5 * scale);
            // Control: the pair convention (a, c, b, d) is another tensor.
            let wrong: Vec<Complex64> = (0..n * n * n * n)
                .map(|i| {
                    let (a, b, c, d) = (i / (n * n * n), i / (n * n) % n, i / n % n, i % n);
                    tensor.data[index(a, c, b, d)]
                })
                .collect();
            assert!(relative(&wrong, &tensor.data) > 1e-3);
        }
    }
}

/// The remainder tables and the on-site tensor of a float32 calculation are formed in float32 (the
/// partial waves, the radial moments, the radial Coulomb integrals and the angular couplings) and
/// follow the float64 ones to what float32 resolves.
#[test]
fn the_float32_remainder_and_onsite_tensor_follow_float64() {
    let case = Case::load("si");
    let ctx = context();
    let cell = case.cell();
    let shapes = Shapes::new(&ctx, &cell.sites(), 20.).unwrap();
    let ds = case.dataset(&ctx, 0);
    let projectors = of_atom(&case, 0);
    let n = projectors.len();
    let center = cell.atoms[0].center;
    let (g, _) = vectors();
    let g32: Vec<[f32; 3]> = g.iter().map(|v| v.map(|x| x as f32)).collect();
    let wide = Remainder::<f64>::new(&ctx, &ds, &shapes, Basis::Raw, &projectors, center).unwrap();
    let narrow =
        Remainder::<f32>::new(&ctx, &ds, &shapes, Basis::Raw, &projectors, center).unwrap();
    let mut a = vec![Complex64::default(); n * n * g.len()];
    wide.transforms(&g, &mut a).unwrap();
    let mut b = vec![Complex32::default(); a.len()];
    narrow.transforms(&g32, &mut b).unwrap();
    let scale = a.iter().fold(0f64, |m, z| m.max(z.norm()));
    let miss = a.iter().zip(&b).fold(0f64, |m, (x, y)| {
        m.max((x - Complex64::new(f64::from(y.re), f64::from(y.im))).norm())
    });
    println!("float32 remainder transform off by {miss:.1e} of {scale:.1e}");
    assert!(scale > 1e-6 && miss < 2e-4 * scale, "{miss} of {scale}");
    let tensor = onsite_remainder(&ctx, &ds, Basis::Raw, &projectors).unwrap();
    let low = onsite_remainder_in::<f32>(&ctx, &ds, Basis::Raw, &projectors).unwrap();
    let top = tensor.data.iter().fold(0f64, |m, z| m.max(z.norm()));
    let off = tensor.data.iter().zip(&low.data).fold(0f64, |m, (x, y)| {
        m.max((x - Complex64::new(f64::from(y.re), f64::from(y.im))).norm())
    });
    println!("float32 on-site tensor off by {off:.1e} of {top:.1e}");
    assert!(top > 1e-6 && off < 5e-3 * top, "{off} of {top}");
}
