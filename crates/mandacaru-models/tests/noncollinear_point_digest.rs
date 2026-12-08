//! The float64 point reduction of the noncollinear functionals (`noncollinear_gga`,
//! `noncollinear_meta`) as the bit patterns of its outputs at a set of points that visit its
//! regimes (generic, small magnetization, small spin gradient, both, unpolarized, below the
//! density cutoff): the potentials and fluxes (`evaluate`, every forced regime), their change
//! along a direction (`directional`), the second change (`second_change`) and, for the
//! meta-GGA, the kernel (`hessian`). The numbers the scalar of the layer must leave exactly as
//! they were.
use mandacaru_models::noncollinear_gga::{self as gga, Fields, Regime, Semilocal};
use mandacaru_models::noncollinear_meta::{self as meta, MetaFields, R2scan};

/// A reproducible stream of numbers in `[-1, 1)`.
struct Stream(u64);
impl Stream {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2. - 1.
    }
    fn vector(&mut self, scale: f64) -> [f64; 3] {
        std::array::from_fn(|_| scale * self.next())
    }
}

/// The fields of a point: `n`, a magnetization of size `mu`, a density gradient of size `g` and a
/// magnetization gradient of size `h`.
fn point(s: &mut Stream, n: f64, mu: f64, g: f64, h: f64) -> Fields {
    Fields {
        n,
        m: s.vector(mu),
        grad_n: s.vector(g),
        grad_m: std::array::from_fn(|_| s.vector(h)),
    }
}

fn gga_points() -> Vec<Fields> {
    let mut s = Stream(7);
    let mut out = Vec::new();
    for (n, mu, g, h) in [
        (0.3, 0.1, 0.05, 0.04),
        (0.8, 0.5, 0.2, 0.15),
        (0.05, 0.01, 0.01, 0.005),
        (0.3, 3e-3, 0.05, 0.04),
        (0.3, 1e-6, 0.05, 0.04),
        (0.3, 1e-10, 0.05, 0.04),
        (0.3, 0.1, 0.05, 1e-3),
        (0.3, 0.1, 0.05, 1e-7),
        (0.3, 0.1, 0.05, 1e-11),
        (0.3, 1e-6, 0.05, 1e-7),
        (0.3, 1e-10, 0.05, 1e-11),
        (0.3, 0.29, 0.05, 0.04),
        (0.3, 0.31, 0.05, 0.04),
        (1e-9, 1e-10, 1e-8, 1e-9),
        (2e-4, 1e-4, 1e-3, 1e-3),
    ] {
        for _ in 0..2 {
            out.push(point(&mut s, n, mu, g, h));
        }
    }
    // Exactly unpolarized and exactly collinear points, and a point without a density gradient.
    out.push(Fields {
        n: 0.4,
        m: [0.; 3],
        grad_n: s.vector(0.05),
        grad_m: [[0.; 3]; 3],
    });
    out.push(Fields {
        n: 0.4,
        m: [0., 0., 0.2],
        grad_n: [0., 0., 0.05],
        grad_m: [[0., 0., 0.], [0., 0., 0.], [0.02, 0.03, 0.04]],
    });
    out.push(Fields {
        n: 0.4,
        m: [0.1, 0.05, 0.02],
        grad_n: [0.; 3],
        grad_m: std::array::from_fn(|_| s.vector(0.03)),
    });
    out
}

/// FNV-1a over the bits.
fn fold(mut hash: u64, values: &[f64]) -> u64 {
    for v in values {
        for byte in v.to_bits().to_le_bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
        }
    }
    hash
}

fn partials(p: &gga::Partials) -> Vec<f64> {
    let mut v = vec![p.energy];
    v.extend(p.to_array());
    v
}

/// The digest of the reduction of the semilocal functional `name` over the points.
fn gga_digest(name: &str, relativistic: bool) -> String {
    let point = Semilocal::new(name, relativistic).unwrap();
    let mut s = Stream(11);
    let (mut potentials, mut regimes, mut slopes, mut seconds) = (
        0xcbf29ce484222325u64,
        0xcbf29ce484222325u64,
        0xcbf29ce484222325u64,
        0xcbf29ce484222325u64,
    );
    let mut refused = 0;
    for fields in gga_points() {
        let change = point_change(&mut s);
        match gga::evaluate(&point, &fields) {
            Ok(p) => potentials = fold(potentials, &partials(&p)),
            Err(_) => refused += 1,
        }
        for regime in [
            Regime::Mixture,
            Regime::SmallMu,
            Regime::SmallOmega,
            Regime::Corner,
        ] {
            match gga::evaluate_with(&point, &fields, regime) {
                Ok(p) => regimes = fold(regimes, &partials(&p)),
                Err(_) => refused += 1,
            }
        }
        match gga::directional(&point, &fields, &change) {
            Ok((p, d)) => {
                slopes = fold(fold(slopes, &partials(&p)), &partials(&d));
            }
            Err(_) => refused += 1,
        }
        match gga::second_change(&point, &fields, &change) {
            Ok(p) => seconds = fold(seconds, &partials(&p)),
            Err(_) => refused += 1,
        }
    }
    format!(
        "evaluate {potentials:016x} regimes {regimes:016x} directional {slopes:016x} \
         second {seconds:016x} refused {refused}"
    )
}

fn point_change(s: &mut Stream) -> Fields {
    point(s, 0.02, 0.01, 0.005, 0.004)
}

#[test]
fn the_float64_lda_reduction_has_its_recorded_digest() {
    assert_eq!(
        gga_digest("lda", false),
        "evaluate 67192f7dd6459c8a regimes 8fb7e8e760a3b6e4 directional \
         9366aa0fc5c4806e second cc8ffd9f3ae9446e refused 5"
    );
}

#[test]
fn the_float64_pbe_reduction_has_its_recorded_digest() {
    assert_eq!(
        gga_digest("pbe", false),
        "evaluate 146b194d6ea7802e regimes f2acf879933113c3 directional \
         34a7b63b365f8134 second 74fccf916bca5a8a refused 5"
    );
}

#[test]
fn the_float64_relativistic_pbe_reduction_has_its_recorded_digest() {
    assert_eq!(
        gga_digest("pbe", true),
        "evaluate 97f2d5f74c5b3bf8 regimes 87963642f3f7c314 directional \
         53103831a1c54b8a second 86ce14ee35f3f5ba refused 5"
    );
}

#[test]
fn the_float64_hybrid_semilocal_reduction_has_its_recorded_digest() {
    assert_eq!(
        gga_digest("hse06", false),
        "evaluate a639568db461afe8 regimes 2cc7354ff8a3fdfe directional \
         3627f846fda156f2 second 65b8652d2d482ba6 refused 5"
    );
}

fn meta_points() -> Vec<MetaFields> {
    let mut s = Stream(13);
    let mut out = Vec::new();
    for (n, mu, g, h) in [
        (0.3, 0.1, 0.05, 0.04),
        (0.8, 0.5, 0.2, 0.15),
        (0.3, 3e-3, 0.05, 0.04),
        (0.3, 1e-6, 0.05, 0.04),
        (0.3, 0.1, 0.05, 1e-7),
        (0.3, 1e-10, 0.05, 1e-11),
        (0.05, 0.01, 0.01, 0.005),
    ] {
        for _ in 0..2 {
            let gn = s.vector(g);
            let weizsaecker = (gn[0] * gn[0] + gn[1] * gn[1] + gn[2] * gn[2]) / (8. * n);
            out.push(MetaFields {
                n,
                m: s.vector(mu),
                grad_n: gn,
                grad_m: std::array::from_fn(|_| s.vector(h)),
                tau: weizsaecker + 0.3 * n.powf(5. / 3.),
                t: s.vector(0.1 * mu),
            });
        }
    }
    // An exactly unpolarized point.
    let gn = s.vector(0.05);
    out.push(MetaFields {
        n: 0.4,
        m: [0.; 3],
        grad_n: gn,
        grad_m: [[0.; 3]; 3],
        tau: (gn[0] * gn[0] + gn[1] * gn[1] + gn[2] * gn[2]) / 3.2 + 0.1,
        t: [0.; 3],
    });
    out
}

fn meta_array(p: &meta::MetaPartials) -> Vec<f64> {
    let mut v = vec![p.energy];
    v.extend(p.to_array());
    v
}

fn meta_digest(relativistic: bool) -> String {
    let point = meta::R2scanRelativistic(relativistic);
    let mut s = Stream(17);
    let (mut potentials, mut kernels, mut seconds) = (
        0xcbf29ce484222325u64,
        0xcbf29ce484222325u64,
        0xcbf29ce484222325u64,
    );
    let mut refused = 0;
    for fields in meta_points() {
        match meta::evaluate(&point, &fields) {
            Ok(p) => potentials = fold(potentials, &meta_array(&p)),
            Err(_) => refused += 1,
        }
        match meta::hessian(&point, &fields) {
            Ok(h) => kernels = fold(kernels, &h.iter().flatten().copied().collect::<Vec<_>>()),
            Err(_) => refused += 1,
        }
        let change = MetaFields {
            n: 0.02,
            m: s.vector(0.01),
            grad_n: s.vector(0.005),
            grad_m: std::array::from_fn(|_| s.vector(0.004)),
            tau: 0.01,
            t: s.vector(0.005),
        };
        let tau2 = [0.001, 0.0005, -0.0004, 0.0002];
        match meta::second_change(&point, &fields, &change, tau2) {
            Ok(p) => seconds = fold(seconds, &meta_array(&p)),
            Err(_) => refused += 1,
        }
    }
    let _ = R2scan;
    format!(
        "evaluate {potentials:016x} hessian {kernels:016x} second {seconds:016x} refused {refused}"
    )
}

#[test]
fn the_float64_meta_reduction_has_its_recorded_digest() {
    assert_eq!(
        meta_digest(false),
        "evaluate a0cdfe2737a306d9 hessian 0e8517d2c2622886 second \
         6b641236255145a7 refused 0"
    );
}

#[test]
fn the_float64_relativistic_meta_reduction_has_its_recorded_digest() {
    assert_eq!(
        meta_digest(true),
        "evaluate 9f2a5bea47574996 hessian caf450dfeb0b25a1 second \
         a188c7c9e0a5d93a refused 0"
    );
}
