//! The standard error of a shot-based energy, from the in-basis covariances of its strings.
//!
//! A shot run measures the Hamiltonian basis by basis: each qubit-wise commuting basis `b` is
//! rotated to `Z` (`exp(i pi/4 Y)` on its `X` qubits, `exp(-i pi/4 X)` on its `Y` qubits, both
//! sending the letter to `Z` with a plus sign) and read `N` times. The basis's part of the
//! energy, `H_b = sum_i c_i Z_i` after the rotation, is estimated by the mean of `N` per-shot
//! values, so its variance is `(<H_b^2> - <H_b>^2) / N`, and the bases are independent:
//!
//! `sigma_E^2 = sum_b ( sum_i c_i^2 + sum_{i != j} c_i c_j <Z_i Z_j> - E_b^2 ) / N`.
//!
//! `Z_i Z_j` is the `Z` string of the XOR of the two masks, read on the same shots, so the plan
//! adds the distinct products of each basis to that basis's request. The products cost no shot
//! and no basis, so no budget counts them. A basis whose products exceed [`MAX_PRODUCTS`] (a
//! classical limit) leaves the plan without products and its energies without an error, with
//! the reason in [`Plan::unavailable`]: the run itself measures what it measured before.
use super::measurement::qwc;
use super::{algebra::Term, Operator, Scalar, C64};
use mandacaru_math::{Context, Error, Result};
use std::collections::HashMap;

/// Distinct product strings one measurement basis may need: a basis of `s` strings needs up to
/// `s (s - 1) / 2`, all `Z` strings read on the shots the basis already takes.
pub const MAX_PRODUCTS: usize = 20_000;

/// One basis of the plan: the rotations to append, its strings `(Z mask, c_i)` and products
/// `(Z mask, sum of c_i c_j over the ordered pairs i != j giving it)`. The coefficients are the
/// run's scalar; the rotation angles are the device's circuit parameters.
pub struct Basis<R = f64> {
    pub tail: Vec<(String, f64)>,
    pub strings: Vec<(u64, R)>,
    pub products: Vec<(u64, R)>,
}

/// The energy's measurement with its error: a constant and the rotated bases.
pub struct Plan<R = f64> {
    pub n: usize,
    pub constant: R,
    pub bases: Vec<Basis<R>>,
    /// Why this plan reports no standard error (`None` when it does): a basis past the limit.
    pub unavailable: Option<String>,
}

fn label(n: usize, z: u64) -> String {
    Term {
        x: 0,
        z,
        coefficient: C64::new(1., 0.),
    }
    .label(n)
}

/// The distinct products of `strings` and their summed weights, or `None` past [`MAX_PRODUCTS`].
fn products<R: Scalar>(strings: &[(u64, R)]) -> Option<Vec<(u64, R)>> {
    let mut sums: HashMap<u64, R> = HashMap::new();
    for (a, &(zi, ci)) in strings.iter().enumerate() {
        for &(zj, cj) in &strings[a + 1..] {
            *sums.entry(zi ^ zj).or_insert(R::ZERO) += R::constant(2.) * ci * cj;
            if sums.len() > MAX_PRODUCTS {
                return None;
            }
        }
    }
    let mut out: Vec<_> = sums.into_iter().collect();
    out.sort_unstable_by_key(|(z, _)| *z);
    Some(out)
}

/// Why a plan reports no error: one of its bases needs more products than the limit.
fn over_limit(strings: usize) -> String {
    format!(
        "not reported: a measurement basis of {strings} strings needs more than {MAX_PRODUCTS} \
         covariance product strings, past the classical limit of the estimate"
    )
}

/// Every basis's products, or none with the reason when one basis is past the limit: an error
/// that misses one basis's covariance is not an error estimate.
fn all_products<R: Scalar>(bases: &mut [Basis<R>]) -> Option<String> {
    let mut found = Vec::with_capacity(bases.len());
    for basis in bases.iter() {
        match products(&basis.strings) {
            Some(p) => found.push(p),
            None => {
                found.clear();
                let reason = over_limit(basis.strings.len());
                bases.iter_mut().for_each(|b| b.products.clear());
                return Some(reason);
            }
        }
    }
    for (basis, p) in bases.iter_mut().zip(found) {
        basis.products = p;
    }
    None
}

impl<R: Scalar> Plan<R> {
    /// The plan of `hamiltonian` measured in its qubit-wise commuting bases
    /// (`measurement::qwc`, the grouping the measurement cost already counts).
    pub fn commuting(ctx: &Context, hamiltonian: &Operator<R>) -> Result<Self> {
        if !hamiltonian.is_hermitian() {
            return Err(Error::Invalid(
                "a measured Hamiltonian must be Hermitian".into(),
            ));
        }
        let n = hamiltonian.n;
        let mut constant = R::ZERO;
        let terms: Vec<&Term<R>> = hamiltonian
            .terms
            .iter()
            .filter(|t| {
                if (t.x, t.z) == (0, 0) {
                    constant += t.coefficient.re;
                    false
                } else {
                    true
                }
            })
            .collect();
        let labels: Vec<String> = terms.iter().map(|t| t.label(n)).collect();
        let groups = qwc(ctx, &labels, None)?;
        let mut bases = Vec::with_capacity(groups.groups.len());
        for (letters, members) in &groups.groups {
            let mut tail = Vec::new();
            for (j, c) in letters.bytes().enumerate() {
                let bit = 1u64 << (n - 1 - j);
                let rotation = |x: u64, z: u64| Term {
                    x,
                    z,
                    coefficient: C64::new(1., 0.),
                };
                match c {
                    b'X' => tail.push((rotation(bit, bit).label(n), std::f64::consts::FRAC_PI_4)),
                    b'Y' => tail.push((rotation(bit, 0).label(n), -std::f64::consts::FRAC_PI_4)),
                    _ => {}
                }
            }
            let strings: Vec<(u64, R)> = members
                .iter()
                .map(|&i| (terms[i].x | terms[i].z, terms[i].coefficient.re))
                .collect();
            let products = Vec::new();
            bases.push(Basis {
                tail,
                strings,
                products,
            });
        }
        let unavailable = all_products(&mut bases);
        Ok(Self {
            n,
            constant,
            bases,
            unavailable,
        })
    }

    /// The plan of a factorized measurement: each basis is a rotation and an observable (diagonal
    /// in the standard case, or split into QWC groups when tapering conjugated a non-commuting
    /// rotation back into the observable).
    pub fn factorized(
        ctx: &Context,
        plan: &super::factorized_measurement::FactorizedMeasurement<R>,
    ) -> Result<Self> {
        let mut bases = Vec::with_capacity(plan.bases.len());
        let mut constant = plan.constant;
        let mut n = 0;
        for basis in &plan.bases {
            n = basis.observable.n;
            let mut has_x = false;
            let mut strings = Vec::new();
            for t in &basis.observable.terms {
                if t.x != 0 {
                    has_x = true;
                    break;
                }
                if t.z == 0 {
                    constant += t.coefficient.re;
                } else {
                    strings.push((t.z, t.coefficient.re));
                }
            }
            if !has_x {
                bases.push(Basis {
                    tail: basis.reported_rotation(),
                    strings,
                    products: Vec::new(),
                });
            } else {
                let mut terms = Vec::new();
                for t in &basis.observable.terms {
                    if (t.x, t.z) == (0, 0) {
                        constant += t.coefficient.re;
                    } else {
                        terms.push(t);
                    }
                }
                let labels: Vec<String> = terms.iter().map(|t| t.label(n)).collect();
                let groups = qwc(ctx, &labels, None)?;
                for (letters, members) in &groups.groups {
                    let mut tail = basis.reported_rotation();
                    for (j, c) in letters.bytes().enumerate() {
                        let bit = 1u64 << (n - 1 - j);
                        let rotation = |x: u64, z: u64| Term {
                            x,
                            z,
                            coefficient: C64::new(1., 0.),
                        };
                        match c {
                            b'X' => tail
                                .push((rotation(bit, bit).label(n), std::f64::consts::FRAC_PI_4)),
                            b'Y' => {
                                tail.push((rotation(bit, 0).label(n), -std::f64::consts::FRAC_PI_4))
                            }
                            _ => {}
                        }
                    }
                    let strings: Vec<(u64, R)> = members
                        .iter()
                        .map(|&i| (terms[i].x | terms[i].z, terms[i].coefficient.re))
                        .collect();
                    bases.push(Basis {
                        tail,
                        strings,
                        products: Vec::new(),
                    });
                }
            }
        }
        let unavailable = all_products(&mut bases);
        Ok(Self {
            n,
            constant,
            bases,
            unavailable,
        })
    }

    /// The `Z` strings each basis reads: its strings, then its products not already among them.
    /// Returns, per basis, the labels and the position of each string and product among them.
    pub fn observables(&self) -> Vec<(Vec<String>, Vec<usize>, Vec<usize>)> {
        self.bases
            .iter()
            .map(|basis| {
                let mut labels = Vec::new();
                let mut at: HashMap<u64, usize> = HashMap::new();
                let mut place = |z: u64, labels: &mut Vec<String>| {
                    *at.entry(z).or_insert_with(|| {
                        labels.push(label(self.n, z));
                        labels.len() - 1
                    })
                };
                let strings = basis
                    .strings
                    .iter()
                    .map(|&(z, _)| place(z, &mut labels))
                    .collect();
                let products = basis
                    .products
                    .iter()
                    .map(|&(z, _)| place(z, &mut labels))
                    .collect();
                (labels, strings, products)
            })
            .collect()
    }

    /// `(E, sigma_E)` from each basis's read values (in [`Self::observables`] order) and the
    /// shots each basis counted: the nominal number of a plain read, fewer for a basis whose
    /// shots symmetry verification discarded (`shots[b]` divides the variance of basis `b`).
    /// The sums run in `R`; each value and count the device reports is rounded once into it.
    pub fn energy(
        &self,
        positions: &[(Vec<String>, Vec<usize>, Vec<usize>)],
        values: &[Vec<f64>],
        shots: &[f64],
    ) -> Result<(R, Option<R>)> {
        if values.len() != self.bases.len()
            || shots.len() != self.bases.len()
            || shots.iter().any(|&s| !(s > 0.))
        {
            return Err(Error::Invalid(
                "the energy error needs shots and one reading per basis".into(),
            ));
        }
        // Sums from -0, as `Sum` of floats starts.
        let dot = |terms: &[(u64, R)], at: &[usize], read: &[f64]| {
            terms.iter().zip(at).fold(-R::ZERO, |sum, (&(_, c), &k)| {
                sum + c * R::constant(read[k])
            })
        };
        let (mut energy, mut variance) = (self.constant, R::ZERO);
        for (((basis, (_, strings, products)), read), &counted) in
            self.bases.iter().zip(positions).zip(values).zip(shots)
        {
            let part = dot(&basis.strings, strings, read);
            let square = basis
                .strings
                .iter()
                .fold(-R::ZERO, |sum, &(_, c)| sum + c * c)
                + dot(&basis.products, products, read);
            energy += part;
            variance += (square - part * part).max(R::ZERO) / R::constant(counted);
        }
        Ok((energy, self.unavailable.is_none().then(|| variance.sqrt())))
    }
}
