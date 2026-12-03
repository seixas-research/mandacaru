//! The named high-symmetry points of a lattice and the default band path through them.
//!
//! The lattice class is read from the Gram matrix of the periodic primitive vectors alone, so
//! the vacuum axes of a slab or a chain play no part, and the fractional coordinates of every
//! point refer to the periodic axes in the order the cell lists them. The conventions are the
//! standard ones of Setyawan and Curtarolo (Comput. Mater. Sci. 49, 299 (2010)) where that paper
//! defines the lattice, and, in one and two dimensions, ASE's (its square X lies along the second
//! reciprocal vector and its square and rectangular paths are `MGXM` and `GXSYGS`), so a band
//! path through the engine is the one ASE's `cell.bandpath` gives:
//!
//! | lattice | points (fractional, reciprocal basis) | default path |
//! | --- | --- | --- |
//! | chain | G 0, X 1/2 | `GX` |
//! | square | G 0, X (0, 1/2), M (1/2, 1/2) | `MGXM` |
//! | rectangular | G 0, X (1/2, 0), Y (0, 1/2), S (1/2, 1/2) | `GXSYGS` |
//! | hexagonal 2D, gamma 120 | G 0, M (1/2, 0), K (1/3, 1/3) | `GMKG` |
//! | hexagonal 2D, gamma 60 | G 0, M (0, -1/2), K (1/3, -1/3) | `GMKG` |
//! | cubic (a1, a2, a3 orthogonal, equal) | G, X (0, 1/2, 0), M (1/2, 1/2, 0), R (1/2, 1/2, 1/2) | `GXMGRX,MR` |
//! | fcc (a1 = a(0,1,1)/2, a2 = a(1,0,1)/2, a3 = a(1,1,0)/2) | G, K (3/8, 3/8, 3/4), L (1/2, 1/2, 1/2), U (5/8, 1/4, 5/8), W (1/2, 1/4, 3/4), X (1/2, 0, 1/2) | `GXWKGLUWLK,UX` |
//! | bcc (a1 = a(-1,1,1)/2, a2 = a(1,-1,1)/2, a3 = a(1,1,-1)/2) | G, H (1/2, -1/2, 1/2), N (0, 0, 1/2), P (1/4, 1/4, 1/4) | `GHNGPH,PN` |
//! | tetragonal (a = b, c orthogonal) | G, A (1/2, 1/2, 1/2), M (1/2, 1/2, 0), R (0, 1/2, 1/2), X (0, 1/2, 0), Z (0, 0, 1/2) | `GXMGZRAZ,XR,MA` |
//! | orthorhombic (orthogonal axes, lengths listed a < b < c, so X lies along the shortest) | G, R (1/2, 1/2, 1/2), S (1/2, 1/2, 0), T (0, 1/2, 1/2), U (1/2, 0, 1/2), X (1/2, 0, 0), Y (0, 1/2, 0), Z (0, 0, 1/2) | `GXSYGZURTZ,YT,UX,SR` |
//! | hexagonal 3D (a = b, gamma 120, c orthogonal) | G, A (0, 0, 1/2), H (1/3, 1/3, 1/2), K (1/3, 1/3, 0), L (1/2, 0, 1/2), M (1/2, 0, 0) | `GMKGALHA,LM,KH` |
//! | rhombohedral, alpha < 90 (three equal lengths, three equal angles, alpha not 60 or 90) | G, B, B1, F (1/2, 1/2, 0), L (1/2, 0, 0), L1 (0, 0, -1/2), P, P1, P2, Q, X, Z (1/2, 1/2, 1/2); eta = (1 + 4 cos alpha) / (2 + 4 cos alpha), nu = 3/4 - eta / 2 | `GLB1,BZGX,QFP1Z,LP` |
//! | rhombohedral, 90 < alpha < 120 (not 109.47) | G, F (1/2, -1/2, 0), L (1/2, 0, 0), P, P1, Q, Q1, Z (1/2, -1/2, 1/2); eta = 1 / (2 tan^2(alpha / 2)), nu = 3/4 - eta / 2 | `GPZQGFP1Q1LZ` |
//!
//! `G` is the label of the zone center. A comma ends a continuous run: the path jumps from the
//! last point before it to the first point after it. Any other lattice (oblique, centered
//! rectangular, monoclinic, triclinic, base-centered or a cell listed in another
//! orientation) raises naming its lengths and angles: pass explicit points instead.
use crate::invalid;
use mandacaru_math::Result;
use nalgebra::Matrix3;

/// The lattice lengths and the cosines agree to this relative tolerance.
const TOLERANCE: f64 = 1e-5;

/// A lattice class: the named points and the default path.
#[derive(Clone, Debug, PartialEq)]
pub struct Convention {
    pub name: &'static str,
    pub points: Vec<(&'static str, [f64; 3])>,
    pub default_path: &'static str,
}

impl Convention {
    /// The fractional point named `label` (an index per periodic axis, in order).
    pub fn point(&self, label: &str) -> Result<[f64; 3]> {
        self.points
            .iter()
            .find(|(name, _)| *name == label)
            .map(|(_, p)| *p)
            .ok_or_else(|| {
                let known: Vec<&str> = self.points.iter().map(|(name, _)| *name).collect();
                invalid(format!(
                    "the {} lattice has no high-symmetry point {label:?}; its points are {known:?}",
                    self.name
                ))
            })
    }
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= TOLERANCE * a.abs().max(b.abs()).max(1e-300)
}
fn near(a: f64, b: f64) -> bool {
    (a - b).abs() <= TOLERANCE
}

fn rec_cosine(rec: &Matrix3<f64>, i: usize, j: usize) -> f64 {
    let ri = rec.row(i);
    let rj = rec.row(j);
    ri.dot(&rj) / (ri.norm() * rj.norm())
}

fn table(
    name: &'static str,
    points: &[(&'static str, [f64; 3])],
    default_path: &'static str,
) -> Convention {
    Convention {
        name,
        points: points.to_vec(),
        default_path,
    }
}

/// The convention of the lattice spanned by the `periodic` rows of `lattice` (the cell vectors as
/// rows). The coordinates of every point are returned over the periodic axes in order, padded
/// with zeros.
pub fn convention(lattice: &Matrix3<f64>, periodic: [bool; 3]) -> Result<Convention> {
    let axes: Vec<usize> = (0..3).filter(|&a| periodic[a]).collect();
    let gram = |i: usize, j: usize| lattice.row(axes[i]).dot(&lattice.row(axes[j]));
    let length = |i: usize| gram(i, i).sqrt();
    let cosine = |i: usize, j: usize| gram(i, j) / (length(i) * length(j));
    let g = "G";
    match axes.len() {
        0 => Err(invalid("a band path needs a periodic axis")),
        1 => Ok(table(
            "chain",
            &[(g, [0., 0., 0.]), ("X", [0.5, 0., 0.])],
            "GX",
        )),
        2 => {
            let (a, b, c) = (length(0), length(1), cosine(0, 1));
            if near(c, 0.) && close(a, b) {
                Ok(table(
                    "square",
                    &[(g, [0.; 3]), ("X", [0., 0.5, 0.]), ("M", [0.5, 0.5, 0.])],
                    "MGXM",
                ))
            } else if near(c, 0.) {
                Ok(table(
                    "rectangular",
                    &[
                        (g, [0.; 3]),
                        ("X", [0.5, 0., 0.]),
                        ("Y", [0., 0.5, 0.]),
                        ("S", [0.5, 0.5, 0.]),
                    ],
                    "GXSYGS",
                ))
            } else if close(a, b) && near(c, -0.5) {
                Ok(table(
                    "hexagonal-2d",
                    &[
                        (g, [0.; 3]),
                        ("M", [0.5, 0., 0.]),
                        ("K", [1. / 3., 1. / 3., 0.]),
                    ],
                    "GMKG",
                ))
            } else if close(a, b) && near(c, 0.5) {
                Ok(table(
                    "hexagonal-2d",
                    &[
                        (g, [0.; 3]),
                        ("M", [0., -0.5, 0.]),
                        ("K", [1. / 3., -1. / 3., 0.]),
                    ],
                    "GMKG",
                ))
            } else if close(a, b) && c > 0. {
                let sin2 = 1. - c * c;
                let sin2_half = 0.5 * (1. - c);
                let eta = sin2_half / sin2;
                let xi = eta * c;
                Ok(table(
                    "centered-rectangular",
                    &[
                        (g, [0.; 3]),
                        ("X", [eta, -eta, 0.]),
                        ("A1", [0.5 + xi, 0.5 - xi, 0.]),
                        ("Y", [0.5, 0.5, 0.]),
                    ],
                    "GXA1YG",
                ))
            } else if !close(a, b) && c > 0. && a < b {
                let sin2 = 1. - c * c;
                let eta = (1. - a * c / b) / (2. * sin2);
                let nu = 0.5 - eta * b * c / a;
                Ok(table(
                    "oblique",
                    &[
                        (g, [0.; 3]),
                        ("Y", [0., 0.5, 0.]),
                        ("H", [eta, 1. - nu, 0.]),
                        ("C", [0.5, 0.5, 0.]),
                        ("H1", [1. - eta, nu, 0.]),
                        ("X", [0.5, 0., 0.]),
                    ],
                    "GYHCH1XG",
                ))
            } else {
                Err(refusal("two-dimensional", &[a, b], &[c]))
            }
        }
        _ => {
            let l = [length(0), length(1), length(2)];
            let cos = [cosine(0, 1), cosine(0, 2), cosine(1, 2)];
            let orthogonal = cos.iter().all(|&c| near(c, 0.));
            let equal = close(l[0], l[1]) && close(l[1], l[2]);
            if orthogonal && equal {
                Ok(table(
                    "cubic",
                    &[
                        (g, [0.; 3]),
                        ("X", [0., 0.5, 0.]),
                        ("M", [0.5, 0.5, 0.]),
                        ("R", [0.5, 0.5, 0.5]),
                    ],
                    "GXMGRX,MR",
                ))
            } else if orthogonal && close(l[0], l[1]) {
                Ok(table(
                    "tetragonal",
                    &[
                        (g, [0.; 3]),
                        ("A", [0.5, 0.5, 0.5]),
                        ("M", [0.5, 0.5, 0.]),
                        ("R", [0., 0.5, 0.5]),
                        ("X", [0., 0.5, 0.]),
                        ("Z", [0., 0., 0.5]),
                    ],
                    "GXMGZRAZ,XR,MA",
                ))
            } else if orthogonal && (close(l[1], l[2]) || close(l[0], l[2])) {
                Err(invalid(
                    "a tetragonal cell must list its two equal lengths first (a = b, c unique): \
                     reorder the cell vectors, or pass explicit path points",
                ))
            } else if orthogonal && !(l[0] < l[1] && l[1] < l[2]) {
                Err(invalid(
                    "an orthorhombic cell must list its lengths in increasing order (a < b < c, so \
                     the convention's X lies along the shortest axis): reorder the cell vectors, or \
                     pass explicit path points",
                ))
            } else if orthogonal {
                Ok(table(
                    "orthorhombic",
                    &[
                        (g, [0.; 3]),
                        ("R", [0.5, 0.5, 0.5]),
                        ("S", [0.5, 0.5, 0.]),
                        ("T", [0., 0.5, 0.5]),
                        ("U", [0.5, 0., 0.5]),
                        ("X", [0.5, 0., 0.]),
                        ("Y", [0., 0.5, 0.]),
                        ("Z", [0., 0., 0.5]),
                    ],
                    "GXSYGZURTZ,YT,UX,SR",
                ))
            } else if equal && cos.iter().all(|&c| near(c, 0.5)) {
                Ok(table(
                    "fcc",
                    &[
                        (g, [0.; 3]),
                        ("K", [0.375, 0.375, 0.75]),
                        ("L", [0.5, 0.5, 0.5]),
                        ("U", [0.625, 0.25, 0.625]),
                        ("W", [0.5, 0.25, 0.75]),
                        ("X", [0.5, 0., 0.5]),
                    ],
                    "GXWKGLUWLK,UX",
                ))
            } else if equal && cos.iter().all(|&c| near(c, -1. / 3.)) {
                Ok(table(
                    "bcc",
                    &[
                        (g, [0.; 3]),
                        ("H", [0.5, -0.5, 0.5]),
                        ("N", [0., 0., 0.5]),
                        ("P", [0.25, 0.25, 0.25]),
                    ],
                    "GHNGPH,PN",
                ))
            } else if close(l[0], l[1])
                && near(cos[0], -0.5)
                && near(cos[1], 0.)
                && near(cos[2], 0.)
            {
                Ok(table(
                    "hexagonal",
                    &[
                        (g, [0.; 3]),
                        ("A", [0., 0., 0.5]),
                        ("H", [1. / 3., 1. / 3., 0.5]),
                        ("K", [1. / 3., 1. / 3., 0.]),
                        ("L", [0.5, 0., 0.5]),
                        ("M", [0.5, 0., 0.]),
                    ],
                    "GMKGALHA,LM,KH",
                ))
            } else if equal && near(cos[0], cos[1]) && near(cos[1], cos[2]) && cos[0] > -0.5 {
                // The rhombohedral cell: a1, a2, a3 of one length and one angle between any two.
                let c = cos[0];
                if c > 0. {
                    let eta = (1. + 4. * c) / (2. + 4. * c);
                    let nu = 0.75 - 0.5 * eta;
                    Ok(table(
                        "rhombohedral-1",
                        &[
                            (g, [0.; 3]),
                            ("B", [eta, 0.5, 1. - eta]),
                            ("B1", [0.5, 1. - eta, eta - 1.]),
                            ("F", [0.5, 0.5, 0.]),
                            ("L", [0.5, 0., 0.]),
                            ("L1", [0., 0., -0.5]),
                            ("P", [eta, nu, nu]),
                            ("P1", [1. - nu, 1. - nu, 1. - eta]),
                            ("P2", [nu, nu, eta - 1.]),
                            ("Q", [1. - nu, nu, 0.]),
                            ("X", [nu, 0., -nu]),
                            ("Z", [0.5, 0.5, 0.5]),
                        ],
                        "GLB1,BZGX,QFP1Z,LP",
                    ))
                } else {
                    let tangent = (0.5 * c.acos()).tan();
                    let eta = 1. / (2. * tangent * tangent);
                    let nu = 0.75 - 0.5 * eta;
                    Ok(table(
                        "rhombohedral-2",
                        &[
                            (g, [0.; 3]),
                            ("F", [0.5, -0.5, 0.]),
                            ("L", [0.5, 0., 0.]),
                            ("P", [1. - nu, -nu, 1. - nu]),
                            ("P1", [nu, nu - 1., nu - 1.]),
                            ("Q", [eta, eta, eta]),
                            ("Q1", [1. - eta, -eta, -eta]),
                            ("Z", [0.5, -0.5, 0.5]),
                        ],
                        "GPZQGFP1Q1LZ",
                    ))
                }
            } else if close(l[0], l[1]) && near(cos[1], 0.) && near(cos[2], 0.) && cos[0] < 0. {
                // Base-centered orthorhombic (ORCC): a < b, cos[0] = (a^2 - b^2) / (a^2 + b^2) < 0.
                let zeta = 0.5 / (1. - cos[0]);
                Ok(table(
                    "base-centered-orthorhombic",
                    &[
                        (g, [0.; 3]),
                        ("A", [zeta, zeta, 0.5]),
                        ("A1", [-zeta, 1. - zeta, 0.5]),
                        ("R", [0., 0.5, 0.5]),
                        ("S", [0., 0.5, 0.]),
                        ("T", [-0.5, 0.5, 0.5]),
                        ("X", [zeta, zeta, 0.]),
                        ("X1", [-zeta, 1. - zeta, 0.]),
                        ("Y", [-0.5, 0.5, 0.]),
                        ("Z", [0., 0., 0.5]),
                    ],
                    "GXSRAZGYX1A1TY,ZT",
                ))
            } else if near(cos[0], 0.)
                && near(cos[1], 0.)
                && cos[2] > 0.
                && l[1] <= l[2] + TOLERANCE * l[2]
            {
                // Primitive monoclinic (MCL): b <= c, alpha < 90 (cos[2] > 0).
                let (b, c, cosa) = (l[1], l[2], cos[2]);
                let sin2 = 1. - cosa * cosa;
                let eta = (1. - b * cosa / c) / (2. * sin2);
                let nu = 0.5 - eta * c * cosa / b;
                Ok(table(
                    "monoclinic",
                    &[
                        (g, [0.; 3]),
                        ("A", [0.5, 0.5, 0.]),
                        ("C", [0., 0.5, 0.5]),
                        ("D", [0.5, 0., 0.5]),
                        ("D1", [0.5, 0., -0.5]),
                        ("E", [0.5, 0.5, 0.5]),
                        ("H", [0., eta, 1. - nu]),
                        ("H1", [0., 1. - eta, nu]),
                        ("H2", [0., eta, -nu]),
                        ("M", [0.5, eta, 1. - nu]),
                        ("M1", [0.5, 1. - eta, nu]),
                        ("M2", [0.5, eta, -nu]),
                        ("X", [0., 0.5, 0.]),
                        ("Y", [0., 0., 0.5]),
                        ("Y1", [0., 0., -0.5]),
                        ("Z", [0.5, 0., 0.]),
                    ],
                    "GYHCEM1AXH1,MDZ,YD",
                ))
            } else if close(l[0], l[1]) && near(cos[1], cos[2]) && !near(cos[1], 0.) {
                // Base-centered monoclinic (MCLC).
                let l0 = l[0];
                let a2 = 2. * l0 * l0 * (1. - cos[0]);
                let b2 = 2. * l0 * l0 * (1. + cos[0]);
                let b = b2.sqrt();
                let c = l[2];
                let cosa = 2. * l0 * cos[1] / b;
                if b > c + TOLERANCE * c || cosa <= 0. || cosa >= 1. {
                    return Err(refusal("three-dimensional", &l, &cos));
                }
                let sin2 = 1. - cosa * cosa;
                let rec = lattice
                    .try_inverse()
                    .ok_or_else(|| invalid("singular lattice matrix"))?
                    .transpose();
                let kgamma_cos = rec_cosine(&rec, 0, 1);
                if near(kgamma_cos, 0.) || kgamma_cos < 0. {
                    let zeta = (2. - b * cosa / c) / (4. * sin2);
                    let eta = 0.5 + 2. * zeta * c * cosa / b;
                    let psi = 0.75 - a2 / (4. * b2 * sin2);
                    let phi = psi + (0.75 - psi) * b * cosa / c;
                    let (name, path) = if near(kgamma_cos, 0.) {
                        ("base-centered-monoclinic-2", "GYFLI,I1ZF1,NGM")
                    } else {
                        ("base-centered-monoclinic-1", "GYFLI,I1ZF1,YX1,XGN,MG")
                    };
                    Ok(table(
                        name,
                        &[
                            (g, [0., 0., 0.]),
                            ("N", [0.5, 0., 0.]),
                            ("N1", [0., -0.5, 0.]),
                            ("F", [1. - zeta, 1. - zeta, 1. - eta]),
                            ("F1", [zeta, zeta, eta]),
                            ("F2", [-zeta, -zeta, 1. - eta]),
                            ("F3", [1. - zeta, -zeta, 1. - eta]),
                            ("I", [phi, 1. - phi, 0.5]),
                            ("I1", [1. - phi, phi - 1., 0.5]),
                            ("L", [0.5, 0.5, 0.5]),
                            ("M", [0.5, 0., 0.5]),
                            ("X", [1. - psi, psi - 1., 0.]),
                            ("X1", [psi, 1. - psi, 0.]),
                            ("X2", [psi - 1., -psi, 0.]),
                            ("Y", [0.5, 0.5, 0.]),
                            ("Y1", [-0.5, -0.5, 0.]),
                            ("Z", [0., 0., 0.5]),
                        ],
                        path,
                    ))
                } else {
                    let num = b * cosa / c + b2 * sin2 / a2;
                    if near(num, 1.) || num < 1. {
                        let mu = 0.25 * (1. + b2 / a2);
                        let delta = b * c * cosa / (2. * a2);
                        let zeta = mu - 0.25 + (1. - b * cosa / c) / (4. * sin2);
                        let eta = 0.5 + 2. * zeta * c * cosa / b;
                        let phi = 1. + zeta - 2. * mu;
                        let psi = eta - 2. * delta;
                        let (name, path) = if near(num, 1.) {
                            ("base-centered-monoclinic-4", "GYFHZI,H1Y1XGN,MG")
                        } else {
                            ("base-centered-monoclinic-3", "GYFHZIF1,H1Y1XGN,MG")
                        };
                        Ok(table(
                            name,
                            &[
                                (g, [0., 0., 0.]),
                                ("F", [1. - phi, 1. - phi, 1. - psi]),
                                ("F1", [phi, phi - 1., psi]),
                                ("F2", [1. - phi, -phi, 1. - psi]),
                                ("H", [zeta, zeta, eta]),
                                ("H1", [1. - zeta, -zeta, 1. - eta]),
                                ("H2", [-zeta, -zeta, 1. - eta]),
                                ("I", [0.5, -0.5, 0.5]),
                                ("M", [0.5, 0., 0.5]),
                                ("N", [0.5, 0., 0.]),
                                ("N1", [0., -0.5, 0.]),
                                ("X", [0.5, -0.5, 0.]),
                                ("Y", [mu, mu, delta]),
                                ("Y1", [1. - mu, -mu, -delta]),
                                ("Y2", [-mu, -mu, -delta]),
                                ("Y3", [mu, mu - 1., delta]),
                                ("Z", [0., 0., 0.5]),
                            ],
                            path,
                        ))
                    } else {
                        let zeta = 0.25 * (b2 / a2 + (1. - b * cosa / c) / sin2);
                        let eta = 0.5 + 2. * zeta * c * cosa / b;
                        let mu = 0.5 * eta + b2 / (4. * a2) - b * c * cosa / (2. * a2);
                        let nu = 2. * mu - zeta;
                        let omega = (4. * nu - 1. - b2 * sin2 / a2) * c / (2. * b * cosa);
                        let delta = zeta * c * cosa / b + omega / 2. - 0.25;
                        let rho = 1. - zeta * a2 / b2;
                        Ok(table(
                            "base-centered-monoclinic-5",
                            &[
                                (g, [0., 0., 0.]),
                                ("F", [nu, nu, omega]),
                                ("F1", [1. - nu, 1. - nu, 1. - omega]),
                                ("F2", [nu, nu - 1., omega]),
                                ("H", [zeta, zeta, eta]),
                                ("H1", [1. - zeta, -zeta, 1. - eta]),
                                ("H2", [-zeta, -zeta, 1. - eta]),
                                ("I", [rho, 1. - rho, 0.5]),
                                ("I1", [1. - rho, rho - 1., 0.5]),
                                ("L", [0.5, 0.5, 0.5]),
                                ("M", [0.5, 0., 0.5]),
                                ("N", [0.5, 0., 0.]),
                                ("N1", [0., -0.5, 0.]),
                                ("X", [0.5, -0.5, 0.]),
                                ("Y", [mu, mu, delta]),
                                ("Y1", [1. - mu, -mu, -delta]),
                                ("Y2", [-mu, -mu, -delta]),
                                ("Y3", [mu, mu - 1., delta]),
                                ("Z", [0., 0., 0.5]),
                            ],
                            "GYFLI,I1ZHF1,H1Y1XGN,MG",
                        ))
                    }
                }
            } else {
                let rec = lattice
                    .try_inverse()
                    .ok_or_else(|| invalid("singular lattice matrix"))?
                    .transpose();
                let kcos = [
                    rec_cosine(&rec, 1, 2),
                    rec_cosine(&rec, 0, 2),
                    rec_cosine(&rec, 0, 1),
                ];
                let type_a = &[
                    (g, [0., 0., 0.]),
                    ("L", [0.5, 0.5, 0.]),
                    ("M", [0., 0.5, 0.5]),
                    ("N", [0.5, 0., 0.5]),
                    ("R", [0.5, 0.5, 0.5]),
                    ("X", [0.5, 0., 0.]),
                    ("Y", [0., 0.5, 0.]),
                    ("Z", [0., 0., 0.5]),
                ];
                let type_b = &[
                    (g, [0., 0., 0.]),
                    ("L", [0.5, -0.5, 0.]),
                    ("M", [0., 0., 0.5]),
                    ("N", [-0.5, -0.5, 0.5]),
                    ("R", [0., -0.5, 0.5]),
                    ("X", [0., -0.5, 0.]),
                    ("Y", [0.5, 0., 0.]),
                    ("Z", [-0.5, 0., 0.5]),
                ];
                if near(kcos[2], 0.) && kcos[0] < 0. && kcos[1] < 0. {
                    Ok(table("triclinic-2a", type_a, "XGY,LGZ,NGM,RG"))
                } else if near(kcos[2], 0.) && kcos[0] > 0. && kcos[1] > 0. {
                    Ok(table("triclinic-2b", type_b, "XGY,LGZ,NGM,RG"))
                } else if kcos.iter().all(|&c| c < 0.)
                    && kcos[2] >= kcos[0].max(kcos[1]) - TOLERANCE
                {
                    Ok(table("triclinic-1a", type_a, "XGY,LGZ,NGM,RG"))
                } else if kcos.iter().all(|&c| c > 0.)
                    && kcos[2] <= kcos[0].min(kcos[1]) + TOLERANCE
                {
                    Ok(table("triclinic-1b", type_b, "XGY,LGZ,NGM,RG"))
                } else {
                    Err(refusal("three-dimensional", &l, &cos))
                }
            }
        }
    }
}

fn refusal(kind: &str, lengths: &[f64], cosines: &[f64]) -> mandacaru_math::Error {
    invalid(format!(
        "no named high-symmetry points for this {kind} lattice (lengths {lengths:?}, cosines \
         {cosines:?}): the conventions cover the chain, the square, rectangular and hexagonal \
         planes, and the cubic, fcc, bcc, rhombohedral, tetragonal, orthorhombic and hexagonal \
         cells in the orientations of `periodic::kpath::convention`; pass the path as explicit points"
    ))
}
