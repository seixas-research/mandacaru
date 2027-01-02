//! Octahedral ($O_h$) Lebedev quadratures on the unit sphere, stored as exact orbit
//! generators `(seed, weight)` with `0 <= seed[0] <= seed[1] <= seed[2]`. Four rules are kept, of
//! degree 17, 23, 29 and 47 (110, 194, 302 and 770 points): the degrees that
//! `local_split::invariant_angular_rule` asks for. The unit test holds each of them to a
//! harmonic-integration error below 1e-14. The atom-centered crystal grids also read degrees 59
//! and 95 ([`sphere_rule`], tables in `fine`).
// The tables are the stored orbit generators digit for digit: their
// 1/sqrt(2) entries are quadrature data, not approximated constants.
#![allow(clippy::approx_constant)]
use nalgebra::{Matrix3, Vector3};

mod fine;
mod pruned;

type OrbitTable = &'static [([f64; 3], f64)];

// Degree 17 (110 points).
const LEBEDEV_17: OrbitTable = &[
    (
        [
            0.00000000000000000e+00,
            0.00000000000000000e+00,
            1.00000000000000000e+00,
        ],
        4.81074658513965872e-02,
    ),
    (
        [
            0.00000000000000000e+00,
            4.78369028812150210e-01,
            8.78158910604066256e-01,
        ],
        1.21830917385521376e-01,
    ),
    (
        [
            1.85115635344736240e-01,
            1.85115635344736240e-01,
            9.65124035086594168e-01,
        ],
        1.03191734088330420e-01,
    ),
    (
        [
            2.15957291845848443e-01,
            6.90421048382292235e-01,
            6.90421048382292235e-01,
        ],
        1.24945096872513303e-01,
    ),
    (
        [
            3.95689473055941876e-01,
            3.95689473055941876e-01,
            8.28769981252592269e-01,
        ],
        1.20580249028527889e-01,
    ),
    (
        [
            5.77350269189625731e-01,
            5.77350269189625731e-01,
            5.77350269189625731e-01,
        ],
        1.23071735281670175e-01,
    ),
];

// Degree 23 (194 points).
const LEBEDEV_23: OrbitTable = &[
    (
        [
            0.00000000000000000e+00,
            0.00000000000000000e+00,
            1.00000000000000000e+00,
        ],
        2.23975506210384624e-02,
    ),
    (
        [
            0.00000000000000000e+00,
            3.45770219761128317e-01,
            9.38319218137591560e-01,
        ],
        6.34833699346415564e-02,
    ),
    (
        [
            0.00000000000000000e+00,
            7.07106781186547573e-01,
            7.07106781186547573e-01,
        ],
        7.18407589348473430e-02,
    ),
    (
        [
            1.29933544765006737e-01,
            1.29933544765006737e-01,
            9.82972302707253331e-01,
        ],
        5.16072821665131617e-02,
    ),
    (
        [
            1.59041710538353032e-01,
            5.25118572443642018e-01,
            8.36036015482458983e-01,
        ],
        6.94951574710432202e-02,
    ),
    (
        [
            2.89246562757543901e-01,
            2.89246562757543901e-01,
            9.12509096867473724e-01,
        ],
        6.48203268035104641e-02,
    ),
    (
        [
            3.14196994182586287e-01,
            6.71297344269522589e-01,
            6.71297344269522589e-01,
        ],
        7.04810541680701286e-02,
    ),
    (
        [
            4.44693317871743765e-01,
            4.44693317871743765e-01,
            7.77493219314767114e-01,
        ],
        6.93509275937110037e-02,
    ),
    (
        [
            5.77350269189625731e-01,
            5.77350269189625731e-01,
            5.77350269189625731e-01,
        ],
        7.00371986012484904e-02,
    ),
];

// Degree 29 (302 points).
const LEBEDEV_29: OrbitTable = &[
    (
        [
            0.00000000000000000e+00,
            0.00000000000000000e+00,
            1.00000000000000000e+00,
        ],
        1.07391093975557888e-02,
    ),
    (
        [
            0.00000000000000000e+00,
            2.64415288706066287e-01,
            9.64408914879205992e-01,
        ],
        3.74772521070842468e-02,
    ),
    (
        [
            0.00000000000000000e+00,
            5.71895589187896070e-01,
            8.20326419827759334e-01,
        ],
        4.52492503501743248e-02,
    ),
    (
        [
            9.61830852261478519e-02,
            9.61830852261478519e-02,
            9.90705621379408208e-01,
        ],
        2.95573780869761819e-02,
    ),
    (
        [
            1.23354853258332717e-01,
            4.12772408316853079e-01,
            9.02442529533000415e-01,
        ],
        4.26290524077215030e-02,
    ),
    (
        [
            1.29238672710514424e-01,
            7.01176641608954543e-01,
            7.01176641608954543e-01,
        ],
        4.58678283786603525e-02,
    ),
    (
        [
            2.21964523629417793e-01,
            2.21964523629417793e-01,
            9.49454317226443134e-01,
        ],
        3.90682571589194005e-02,
    ),
    (
        [
            2.51003475177046576e-01,
            5.44867737258077467e-01,
            8.00072749407395256e-01,
        ],
        4.48813022692131636e-02,
    ),
    (
        [
            3.51564034557010519e-01,
            3.51564034557010519e-01,
            8.67643624544083392e-01,
        ],
        4.33513198809538855e-02,
    ),
    (
        [
            3.71034178384820945e-01,
            6.56632941021961236e-01,
            6.56632941021961236e-01,
        ],
        4.52995368084605846e-02,
    ),
    (
        [
            4.72905413258100482e-01,
            4.72905413258100482e-01,
            7.43452042987555739e-01,
        ],
        4.49465105168386711e-02,
    ),
    (
        [
            5.77350269189625731e-01,
            5.77350269189625731e-01,
            5.77350269189625731e-01,
        ],
        4.52278668209187273e-02,
    ),
];

// Degree 47 (770 points).
const LEBEDEV_47: OrbitTable = &[
    (
        [
            0.00000000000000000e+00,
            0.00000000000000000e+00,
            1.00000000000000000e+00,
        ],
        2.75573230159114778e-03,
    ),
    (
        [
            0.00000000000000000e+00,
            1.44686567419530898e-01,
            9.89477537495598525e-01,
        ],
        1.16294239061389606e-02,
    ),
    (
        [
            0.00000000000000000e+00,
            3.39026347541121598e-01,
            9.40776878793758820e-01,
        ],
        1.57109791347369715e-02,
    ),
    (
        [
            0.00000000000000000e+00,
            5.33580465126350600e-01,
            8.45749305193653433e-01,
        ],
        1.75221179592785839e-02,
    ),
    (
        [
            0.00000000000000000e+00,
            7.07106781186547573e-01,
            7.07106781186547573e-01,
        ],
        1.80507571981561345e-02,
    ),
    (
        [
            5.08720441050235991e-02,
            5.08720441050235991e-02,
            9.97408677652823150e-01,
        ],
        8.54277395220492258e-03,
    ),
    (
        [
            6.94402439334941279e-02,
            2.35518789424232572e-01,
            9.69385863498432143e-01,
        ],
        1.41634192790477485e-02,
    ),
    (
        [
            7.71481586676573267e-02,
            4.34657551614116289e-01,
            8.97285336132833344e-01,
        ],
        1.68184117750811817e-02,
    ),
    (
        [
            8.02557460777534037e-02,
            6.21430241748160528e-01,
            7.79348105702660998e-01,
        ],
        1.79065413317890977e-02,
    ),
    (
        [
            1.22819879017883105e-01,
            1.22819879017883105e-01,
            9.84799753572301206e-01,
        ],
        1.24572747069138581e-02,
    ),
    (
        [
            1.46799952789657240e-01,
            3.24528434571739466e-01,
            9.34414827052402197e-01,
        ],
        1.58527698446582592e-02,
    ),
    (
        [
            1.57150776982472734e-01,
            5.22448218969663092e-01,
            8.38064133458312543e-01,
        ],
        1.74992630326115083e-02,
    ),
    (
        [
            1.60155803498828991e-01,
            6.97979268533688080e-01,
            6.97979268533688080e-01,
        ],
        1.79894386484998371e-02,
    ),
    (
        [
            2.02689081440878632e-01,
            2.02689081440878632e-01,
            9.58036675983391484e-01,
        ],
        1.48309290344504404e-02,
    ),
    (
        [
            2.26900410952945997e-01,
            4.10218247404572967e-01,
            8.83310360522112759e-01,
        ],
        1.69112405152711844e-02,
    ),
    (
        [
            2.36570299315724597e-01,
            6.01754663408955781e-01,
            7.62840624604669837e-01,
        ],
        1.78286850576606926e-02,
    ),
    (
        [
            2.84774515646429471e-01,
            2.84774515646429471e-01,
            9.15317950483154896e-01,
        ],
        1.62935511381794816e-02,
    ),
    (
        [
            3.06293666621072991e-01,
            4.90882658903761648e-01,
            8.15609223203975442e-01,
        ],
        1.75137615659403632e-02,
    ),
    (
        [
            3.12521305001653205e-01,
            6.71688333202261179e-01,
            6.71688333202261179e-01,
        ],
        1.78944674645606580e-02,
    ),
    (
        [
            3.65671907897802573e-01,
            3.65671907897802573e-01,
            8.55901928697886505e-01,
        ],
        1.71640465686280080e-02,
    ),
    (
        [
            3.82247737952478739e-01,
            5.64876814909950120e-01,
            7.31300793659765747e-01,
        ],
        1.77929096006699504e-02,
    ),
    (
        [
            4.42826488671346885e-01,
            4.42826488671346885e-01,
            7.79621319527635137e-01,
        ],
        1.76304747753294189e-02,
    ),
    (
        [
            4.52311920313658355e-01,
            6.30640121916680285e-01,
            6.30640121916680285e-01,
        ],
        1.78615469207383075e-02,
    ),
    (
        [
            5.14061962724973509e-01,
            5.14061962724973509e-01,
            6.86644447264154301e-01,
        ],
        1.78272259225588682e-02,
    ),
    (
        [
            5.77350269189625731e-01,
            5.77350269189625731e-01,
            5.77350269189625731e-01,
        ],
        1.78686293584341301e-02,
    ),
];

fn expand_seed(seed: [f64; 3]) -> Vec<Vector3<f64>> {
    let [a, b, c] = seed;
    let raw = [
        [a, b, c],
        [a, c, b],
        [b, a, c],
        [b, c, a],
        [c, a, b],
        [c, b, a],
    ];
    let mut perms: Vec<[f64; 3]> = Vec::with_capacity(6);
    for p in raw {
        if !perms.contains(&p) {
            perms.push(p);
        }
    }
    let signs = |v: f64| -> &'static [f64] {
        if v == 0.0 {
            &[0.0]
        } else {
            &[-1.0, 1.0]
        }
    };
    let mut points = Vec::new();
    for p in perms {
        for &sx in signs(p[0]) {
            let x = sx * p[0];
            for &sy in signs(p[1]) {
                let y = sy * p[1];
                for &sz in signs(p[2]) {
                    points.push(Vector3::new(x, y, sz * p[2]));
                }
            }
        }
    }
    points
}

fn is_signed_permutation(m: &Matrix3<f64>) -> bool {
    let mut row_used = [false; 3];
    for col in 0..3 {
        let mut best_row = 0;
        let mut best_abs = -1.0;
        let mut rest = 0.0;
        for row in 0..3 {
            let a = m[(row, col)].abs();
            if a > best_abs {
                if best_abs > 0.0 {
                    rest += best_abs;
                }
                best_abs = a;
                best_row = row;
            } else {
                rest += a;
            }
        }
        if (best_abs - 1.0).abs() > 0.05 || rest > 0.05 || row_used[best_row] {
            return false;
        }
        row_used[best_row] = true;
    }
    true
}

/// If `operations` is an octahedral ($O_h$, order 48) group, returns its smooth orthonormal
/// cubic frame `[u1, u2, u3]` matching the operation set; returns `None` otherwise.
pub(super) fn octahedral_frame(operations: &[Matrix3<f64>]) -> Option<Matrix3<f64>> {
    if operations.len() != 48 {
        return None;
    }
    // In O_h, the 6 proper C_4 rotations are uniquely identified by det > 0 and trace = 1.
    let mut axes: Vec<Vector3<f64>> = Vec::with_capacity(6);
    for g in operations {
        if g.determinant() > 0.5 && (g.trace() - 1.0).abs() < 0.5 {
            let axis = Vector3::new(
                g[(2, 1)] - g[(1, 2)],
                g[(0, 2)] - g[(2, 0)],
                g[(1, 0)] - g[(0, 1)],
            );
            let norm = axis.norm();
            if norm < 0.5 {
                return None;
            }
            axes.push(axis / norm);
        }
    }
    if axes.len() != 6 {
        return None;
    }
    let u1 = axes.iter().copied().max_by(|a, b| a[0].total_cmp(&b[0]))?;
    let u2 = axes
        .iter()
        .copied()
        .filter(|v| v.dot(&u1).abs() < 0.5)
        .max_by(|a, b| a[1].total_cmp(&b[1]))?;
    let u3 = axes
        .iter()
        .copied()
        .filter(|v| v.dot(&u1).abs() < 0.5 && v.dot(&u2).abs() < 0.5)
        .max_by(|a, b| a[2].total_cmp(&b[2]))?;
    let triad = Matrix3::from_columns(&[u1, u2, u3]);
    let svd = triad.svd(true, true);
    if svd.singular_values.iter().any(|&s| (s - 1.0).abs() > 0.05) {
        return None;
    }
    let (u, v_t) = (svd.u?, svd.v_t?);
    let frame = u * v_t;
    let ft = frame.transpose();
    if !operations
        .iter()
        .all(|g| is_signed_permutation(&(ft * g * frame)))
    {
        return None;
    }
    Some(frame)
}

/// Generates an $O_h$-invariant Lebedev angular quadrature exact up to spherical harmonic degree
/// at least `degree` (up to degree 47), aligned with `frame`. The rule is the smallest of the kept
/// degrees 17, 23, 29 and 47 that reaches `degree`, so a request between 30 and 46 gets degree 47.
pub(super) fn octahedral_rule(
    degree: usize,
    frame: &Matrix3<f64>,
) -> Option<([Vec<f64>; 3], Vec<f64>)> {
    let table = match degree {
        0..=17 => LEBEDEV_17,
        18..=23 => LEBEDEV_23,
        24..=29 => LEBEDEV_29,
        30..=47 => LEBEDEV_47,
        _ => return None,
    };
    Some(expand(table, frame))
}

/// Every point of the orbits of `table`, turned by `frame`.
fn expand(table: OrbitTable, frame: &Matrix3<f64>) -> ([Vec<f64>; 3], Vec<f64>) {
    let mut directions = [Vec::new(), Vec::new(), Vec::new()];
    let mut weights = Vec::new();
    for &(seed, w) in table {
        for v in expand_seed(seed) {
            let rotated = frame * v;
            directions[0].push(rotated[0]);
            directions[1].push(rotated[1]);
            directions[2].push(rotated[2]);
            weights.push(w);
        }
    }
    (directions, weights)
}

/// The Lebedev rule of degree at least `degree` on the unit sphere in the Cartesian frame:
/// the directions and the weights, which sum to `4 pi`. Stored degrees: 3 (6), 5 (14), 7 (26),
/// 9 (38), 11 (50), 15 (86), 17 (110), 23 (194), 29 (302), 35 (434), 41 (590), 47 (770),
/// 59 (1202), and 95 (3074). Any degree above 95 is `None`.
pub fn sphere_rule(degree: usize) -> Option<(Vec<[f64; 3]>, Vec<f64>)> {
    let table: OrbitTable = match degree {
        0..=3 => pruned::LEBEDEV_3,
        4..=5 => pruned::LEBEDEV_5,
        6..=7 => pruned::LEBEDEV_7,
        8..=9 => pruned::LEBEDEV_9,
        10..=11 => pruned::LEBEDEV_11,
        12..=15 => pruned::LEBEDEV_15,
        16..=17 => LEBEDEV_17,
        18..=23 => LEBEDEV_23,
        24..=29 => LEBEDEV_29,
        30..=35 => pruned::LEBEDEV_35,
        36..=41 => pruned::LEBEDEV_41,
        42..=47 => LEBEDEV_47,
        48..=59 => fine::LEBEDEV_59,
        60..=95 => fine::LEBEDEV_95,
        _ => return None,
    };
    let (directions, weights) = expand(table, &Matrix3::identity());
    let points = (0..weights.len())
        .map(|k| [directions[0][k], directions[1][k], directions[2][k]])
        .collect();
    Some((points, weights))
}

#[cfg(test)]
mod tests {
    use super::{octahedral_frame, octahedral_rule};
    use mandacaru_math::angular;
    use nalgebra::{Matrix3, Rotation3, Vector3};
    use std::f64::consts::PI;

    /// The crystal-grid rules against the exact integrals of even monomials,
    /// `4 pi (a-1)!! (b-1)!! (c-1)!! / (a+b+c+1)!!`, up to their degree.
    #[test]
    fn the_fine_rules_integrate_monomials_up_to_their_degree() {
        let odd_factorial = |n: u32| (1..=n).step_by(2).map(f64::from).product::<f64>();
        let cases = [
            (59, 1202, [[58, 0, 0], [20, 20, 18], [30, 28, 0]]),
            (95, 3074, [[94, 0, 0], [32, 32, 30], [48, 46, 0]]),
        ];
        for (degree, points, monomials) in cases {
            let (directions, weights) = super::sphere_rule(degree).unwrap();
            assert_eq!(weights.len(), points);
            for [a, b, c] in monomials {
                let sum: f64 = directions
                    .iter()
                    .zip(&weights)
                    .map(|(u, w)| w * u[0].powi(a) * u[1].powi(b) * u[2].powi(c))
                    .sum();
                let below = |n: i32| odd_factorial((n - 1).max(0) as u32);
                let exact = 4.0 * PI * below(a) * below(b) * below(c)
                    / odd_factorial((a + b + c + 1) as u32);
                assert!(
                    (sum / exact - 1.0).abs() < 1e-11,
                    "degree {degree} monomial {a} {b} {c}: {sum:e} against {exact:e}"
                );
            }
        }
    }

    #[test]
    fn pruned_sphere_rules_integrate_harmonics_and_stay_octahedral() {
        let cases = [
            (3, 6),
            (5, 14),
            (7, 26),
            (9, 38),
            (11, 50),
            (15, 86),
            (35, 434),
            (41, 590),
        ];
        for (degree, expected_len) in cases {
            let (pts, weights) = super::sphere_rule(degree).unwrap();
            assert_eq!(weights.len(), expected_len, "degree {degree}");
            let sum_err = (weights.iter().sum::<f64>() - 4.0 * PI).abs() / (4.0 * PI);
            assert!(
                sum_err < 1e-13,
                "degree {degree}: weight sum err {sum_err:e}"
            );
            let mut max_err = 0.0f64;
            for l in 0..=degree {
                for m in -(l as i32)..=(l as i32) {
                    let sum: f64 = pts
                        .iter()
                        .zip(&weights)
                        .map(|(&pt, &w)| w * angular::cartesian(l, m, pt))
                        .sum();
                    let exact = if l == 0 { (4.0 * PI).sqrt() } else { 0.0 };
                    max_err = max_err.max((sum - exact).abs());
                }
            }
            assert!(
                max_err < 1e-13,
                "degree {degree}: harmonic error {max_err:e}"
            );
        }
    }

    #[test]
    fn lebedev_tables_integrate_harmonics_and_stay_octahedral() {
        let signs = [-1.0, 1.0];
        let mut oh = Vec::with_capacity(48);
        for p in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            for &s0 in &signs {
                for &s1 in &signs {
                    for &s2 in &signs {
                        let mut m = Matrix3::zeros();
                        m[(0, p[0])] = s0;
                        m[(1, p[1])] = s1;
                        m[(2, p[2])] = s2;
                        oh.push(m);
                    }
                }
            }
        }
        let frame = octahedral_frame(&oh).expect("O_h frame");
        assert!((frame - Matrix3::identity()).norm() < 1e-14);

        let rot = Rotation3::from_euler_angles(0.37, -0.81, 1.19).into_inner();
        let rotated_oh: Vec<_> = oh.iter().map(|g| rot * g * rot.transpose()).collect();
        let rotated_frame = octahedral_frame(&rotated_oh).expect("rotated O_h frame");
        for g in &rotated_oh {
            let back = rotated_frame.transpose() * g * rotated_frame;
            assert!(super::is_signed_permutation(&back));
        }

        // Every degree prints its measured errors before any bound is checked.
        let mut misses = Vec::new();
        for (degree, expected_len) in [(17, 110), (23, 194), (29, 302), (47, 770)] {
            let (dirs, weights) = octahedral_rule(degree, &frame).unwrap();
            assert_eq!(weights.len(), expected_len);
            // Relative to the sphere's area 4 pi: a sum of 110 to 770 weights carries a few ulp of
            // 4 pi (1.8e-15 each); the l = 0 harmonic below checks the same sum to 1e-14.
            let sum_err = (weights.iter().sum::<f64>() - 4.0 * PI).abs() / (4.0 * PI);
            eprintln!("degree {degree}: relative weight sum error {sum_err:e}");
            if sum_err >= 1e-14 {
                misses.push(format!(
                    "degree {degree} relative weight sum error {sum_err:e}"
                ));
            }
            let mut max_err = 0.0f64;
            for l in 0..=degree {
                for m in -(l as i32)..=(l as i32) {
                    let sum: f64 = (0..weights.len())
                        .map(|i| {
                            let pt = [dirs[0][i], dirs[1][i], dirs[2][i]];
                            weights[i] * angular::cartesian(l, m, pt)
                        })
                        .sum();
                    let exact = if l == 0 { (4.0 * PI).sqrt() } else { 0.0 };
                    max_err = max_err.max((sum - exact).abs());
                }
            }
            eprintln!("degree {degree}: max harmonic integration error {max_err:e}");
            if max_err >= 1e-14 {
                misses.push(format!(
                    "degree {degree} spherical harmonic integration error {max_err:e}"
                ));
            }
            // Check rotated O_h invariance of an off-axis high-order function.
            let (rdirs, rw) = octahedral_rule(degree, &rotated_frame).unwrap();
            let f = |x: Vector3<f64>| (10.0 * (0.31 * x[0] + 0.52 * x[1] + 0.79 * x[2])).exp();
            let ref_val: f64 = (0..rw.len())
                .map(|i| rw[i] * f(Vector3::new(rdirs[0][i], rdirs[1][i], rdirs[2][i])))
                .sum();
            let mut max_rel = 0.0f64;
            for g in &rotated_oh {
                let moved: f64 = (0..rw.len())
                    .map(|i| rw[i] * f(g * Vector3::new(rdirs[0][i], rdirs[1][i], rdirs[2][i])))
                    .sum();
                max_rel = max_rel.max((moved - ref_val).abs() / ref_val.abs());
            }
            eprintln!("degree {degree}: max rotated-invariance relative error {max_rel:e}");
            if max_rel >= 1e-14 {
                misses.push(format!("degree {degree} rotated invariance {max_rel:e}"));
            }
        }
        assert!(misses.is_empty(), "{misses:#?}");
    }
}
