//! The k-points a frequency-domain optical sum visits, and the group average that completes a sum
//! taken over them.
//!
//! The independent-particle polarizability of [`super::dielectric`] is a sum over the whole
//! Gamma-anchored mesh of one function of the point, `chi0 = sum_k f(k)`, with `f(k)` the weighted
//! outer products of the pair-density columns `c_k = (P^a / (e_c - e_v), rho_vc(G))` of the
//! transitions at `k`. A crystal whose setup kept space-group operations `{(W, t)}`
//! (`x -> W x + t` in fractional coordinates; `R` the Cartesian rotation) has the same bands at
//! every point of a star, and the columns of a point `R k` are those of `k` moved by the operation:
//!
//! ```text
//! P_{Rk}   = R P_k             (a polar vector)
//! rho_{Rk}(G) = e^{-i G.t} rho_k(R^-1 G)
//! ```
//!
//! (`psi_{Rk}(r) = psi_k(R^-1 (r - t))` and `rho(G) = <v| e^{-iG.r} |c>`). So `f(R k) = U f(k) U^dagger`
//! with `U` the matrix of that map: a rotation on the three head rows and, on the local-field rows,
//! a permutation `G -> R G` times the phase `e^{-iG.t}`. Time reversal sends `k` to `-k` with
//! `psi_{-k} = psi_k^*`, so `rho_{-k}(G) = rho_k(-G)^*` and `P_{-k} = -P_k^*`, which makes
//! `f(-k)_{xy} = s_x s_y f(k)_{-y, -x}` (`s = -1` on the head rows, `-G` the row of `-G`, the head
//! rows their own): the transpose of the matrix with `G -> -G`, no conjugation, because the
//! frequency weights `1 / (z -+ D)` of a transition are those of its image.
//!
//! The diagonalizations, the momentum matrices and the pair densities are the expensive part, so
//! the run visits one representative `k_r` of each star (the stars of
//! [`Reduction`](super::super::unfold::Reduction), the one owner of which operations reduce a mesh),
//! weights it by the star's size, and completes the sum with the group average over the kept
//! operations and time reversal,
//!
//! ```text
//! chi0 = (1 / 2|G|) sum_{o in G} [ U_o chi_r U_o^dagger + U_o T(chi_r) U_o^dagger ],
//! ```
//!
//! which equals the whole-mesh sum because the group acts on each star with equal stabilizers. The
//! completion acts on the whole matrix, head, wings and body: the local-field equation
//! (`macroscopic`) is not linear in `chi0`, so symmetrizing only the 3 x 3 tensor would be right for
//! independent particles alone. The identity needs the transitions of whole degenerate sets: a
//! window that cuts a set at a representative (a band outside it within
//! [`SEPARATION`](super::super::bloch_mesh::SEPARATION) of one inside, the rule of
//! [`check_isolated`](super::super::bloch_mesh::check_isolated)) holds states that depend on the
//! gauge each point's diagonalization picked, and on a cut the run visits the whole mesh instead
//! ([`CUT_WINDOW`]).
//!
//! The group acts on the local-field vectors `G = B m` through the integer matrix `A` of
//! [`integer_action`] on their integer coordinates `m` (exact: a permutation of the vectors, and
//! the phase `e^{-2 pi i m . tau}` of the fractional translation), and on the head rows through
//! the polar part of the Cartesian matrix `B A B^-1`, the rotation nearest to it: a cell symmetric
//! only to the tolerance of the detection (a rounded structure file) has that matrix orthogonal
//! to its distortion, not to the machine, and the polar part is the rotation the operation stands
//! for.
//!
//! A run stays on the whole mesh, and says why, where the reduction is not carried
//! ([`whole_because`]) and where a pass of it finds it cannot be completed ([`declining`]: a band
//! window that cuts a degenerate set, local-field vectors that a cutoff left open under the
//! operations). The two kinds of failure differ: those are properties of the request, served by
//! the whole mesh as they were before the reduction; a lattice or an operation the reduction
//! cannot read (a singular lattice, an action that is not an integer matrix, a point carried off
//! its star) is a defect and raises.
use super::{
    super::{
        bloch_mesh::{MeshIndex, Sampler},
        invalid,
        unfold::{declined, integer_action, Reduction},
    },
    bse,
    dielectric::Kernel,
};
use mandacaru_math::{Error, Result, C64};
use nalgebra::{DMatrix, Matrix3};
use std::{collections::HashMap, f64::consts::PI};

/// Why a run that switched the reduction off visits the whole mesh.
pub const SWITCHED_OFF: &str = "the reduction was switched off";
/// Why a run whose band window cuts a degenerate set visits the whole mesh: which states of the
/// set the window holds is a matter of the gauge each point's diagonalization picked, so the
/// stars' sum is not the whole mesh's (measured on silicon, 8e-2 to 2e-1).
pub const CUT_WINDOW: &str = "the band window cuts a degenerate set, whose states depend on the gauge of each point's diagonalization";
/// Why a run whose local-field vectors are open under the kept operations visits the whole mesh:
/// the cutoff left part of a shell out, so no operation maps the set onto itself.
pub const OPEN_SHELL: &str = "the local-field vectors are not closed under the kept operations (the cutoff cuts a shell of the reciprocal lattice)";

/// The reason a reduced pass failed in a way the whole mesh answers ([`CUT_WINDOW`],
/// [`OPEN_SHELL`]); `None` for every other error, which is not the request's to answer.
pub fn declining(error: &Error) -> Option<&'static str> {
    match error {
        Error::Invalid(why) if why == CUT_WINDOW => Some(CUT_WINDOW),
        Error::Invalid(why) if why == OPEN_SHELL => Some(OPEN_SHELL),
        _ => None,
    }
}

/// One kept operation: its action `A` on the integer coordinates of reciprocal vectors, the
/// rotation it stands for in Cartesian coordinates, and its fractional translation.
#[derive(Clone, Debug)]
struct Element {
    action: [[i64; 3]; 3],
    rotation: Matrix3<f64>,
    translation: [f64; 3],
}

/// The rotation nearest to `m` (the polar part, `U V^T` of its singular value decomposition).
fn nearest_rotation(m: &Matrix3<f64>) -> Matrix3<f64> {
    let svd = m.svd(true, true);
    match (svd.u, svd.v_t) {
        (Some(u), Some(v_t)) => u * v_t,
        _ => *m,
    }
}

/// The points of a frequency-domain sum: the whole mesh, or one point per star of the operations
/// the setup kept.
#[derive(Clone, Debug)]
pub struct Zone {
    /// The visited points (fractional, reciprocal lattice).
    pub points: Vec<[f64; 3]>,
    /// The points of the mesh each visited point stands for (1 on the whole mesh).
    pub stars: Vec<f64>,
    /// The points of the whole mesh.
    pub whole: usize,
    /// The distinct rotations that reduced the mesh (1 on the whole mesh).
    pub operations: usize,
    /// Why the whole mesh is visited, when it is.
    pub whole_because: Option<&'static str>,
    group: Option<Vec<Element>>,
}

/// Why a run of `kernel` on `mesh` of the crystal `sampler` holds stays on the whole mesh, or
/// `None` when the stars may reduce it (module documentation). The one eligibility rule: a sum is
/// reduced only where every quantity it sums is moved by the operations here.
pub fn whole_because(
    sampler: &Sampler<'_>,
    mesh: &MeshIndex,
    kernel: Kernel,
    reduce: bool,
) -> Option<&'static str> {
    let crystal = sampler.crystal;
    if !reduce {
        return Some(SWITCHED_OFF);
    }
    // The eligibility of the crystal itself (a hybrid functional, a spinor, no stored operation)
    // is the reduction's own, [`declined`]: a hybrid crystal has no dielectric function, and the
    // whole mesh lets `check_crystal` of `dielectric.rs` refuse it in its own words, as it did
    // before the reduction existed. An unknown functional is refused there as well.
    if let Some(why) = declined(crystal).ok().flatten() {
        return Some(why);
    }
    if kernel == Kernel::Bse {
        return Some(bse::WHOLE_MESH);
    }
    if mesh.origin.iter().any(|x| *x != 0.) {
        return Some("the mesh is not Gamma-anchored");
    }
    if crystal.hubbard.as_ref().is_some_and(|h| h.is_active()) {
        return Some("the shell occupations of the DFT+U kernel are not rotated");
    }
    if mandacaru_models::functional(&crystal.functional).is_ok_and(|f| f.requires_tau) {
        return Some("the momentum of a meta-GGA is not gated on a reduced mesh");
    }
    crystal
        .description
        .as_ref()
        .and_then(|d| d.operations.as_ref())
        .and_then(|stored| stored.anti_unitary.as_ref())
        .map(|_| "a magnetic group's anti-unitary operations are not carried")
}

impl Zone {
    /// Every point of `mesh`, in mesh order (the route before the reduction), with the reason
    /// the whole mesh is visited.
    pub fn whole(mesh: &MeshIndex, why: Option<&'static str>) -> Self {
        Self {
            points: (0..mesh.points()).map(|i| mesh.point(i)).collect(),
            stars: vec![1.; mesh.points()],
            whole: mesh.points(),
            operations: 1,
            whole_because: why,
            group: None,
        }
    }

    /// The zone of `kernel` on `mesh`: one point per star of the operations the crystal's setup
    /// kept, or the whole mesh where [`whole_because`] says so.
    pub fn of(
        sampler: &Sampler<'_>,
        mesh: &MeshIndex,
        kernel: Kernel,
        reduce: bool,
    ) -> Result<Self> {
        if let Some(why) = whole_because(sampler, mesh, kernel, reduce) {
            return Ok(Self::whole(mesh, Some(why)));
        }
        let reduction = Reduction::of(sampler.crystal, mesh.size, true)?;
        let whole = reduction.mesh.full.len();
        let reciprocal = sampler.reciprocal;
        let inverse = reciprocal
            .try_inverse()
            .ok_or_else(|| invalid("singular reciprocal lattice"))?;
        // The identity comes first in `actions` for the stars' images; the distinct rotations
        // follow, and they are the group (the identity among them).
        let group = reduction
            .actions
            .iter()
            .zip(&reduction.translations)
            .skip(1)
            .map(|((action, _), translation)| {
                let action_on_vectors = integer_action(action, [1, 1, 1]).ok_or_else(|| {
                    invalid("a symmetry operation does not act on the reciprocal lattice in whole steps")
                })?;
                Ok(Element {
                    action: action_on_vectors,
                    // `W^-T` on fractional wave vectors is `R` on Cartesian ones, to the
                    // distortion of the lattice: the rotation nearest to it.
                    rotation: nearest_rotation(&(reciprocal * action * inverse)),
                    translation: *translation,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            points: reduction.mesh.points.clone(),
            stars: reduction
                .mesh
                .weights
                .iter()
                .map(|w| (w * whole as f64).round())
                .collect(),
            whole,
            operations: reduction.operations,
            whole_because: None,
            group: Some(group),
        })
    }

    /// Whether the zone is one point per star (the sum needs the group average), not the whole
    /// mesh.
    pub fn is_reduced(&self) -> bool {
        self.group.is_some()
    }

    /// The same stars without the group average that completes their sum, which then is not the
    /// whole mesh's: the control of a test that the completion is what restores it.
    #[doc(hidden)]
    pub fn without_completion(mut self) -> Self {
        self.group = None;
        self
    }

    /// The group average that completes a sum over this zone's points, over the local-field
    /// vectors `B m` of the integer coordinates `body` (the rows after the head, in this order);
    /// `None` on the whole mesh. Fails with [`OPEN_SHELL`] where an operation carries a vector
    /// out of `body`.
    pub(super) fn completion(&self, body: &[[i64; 3]]) -> Result<Option<Completion>> {
        let Some(group) = &self.group else {
            return Ok(None);
        };
        let rows: HashMap<[i64; 3], usize> =
            body.iter().enumerate().map(|(i, m)| (*m, i)).collect();
        let find = |m: [i64; 3]| -> Result<usize> {
            rows.get(&m).copied().ok_or_else(|| invalid(OPEN_SHELL))
        };
        let negative = body
            .iter()
            .map(|m| find(m.map(|v| -v)))
            .collect::<Result<Vec<_>>>()?;
        let operations = group
            .iter()
            .map(|element| {
                // The row of `G` is read from the row of `R^-1 G`: the inverse of the
                // permutation `m -> A m`, exact on the integer coordinates.
                let mut source = vec![usize::MAX; body.len()];
                let mut phase = Vec::with_capacity(body.len());
                for (x, m) in body.iter().enumerate() {
                    let image: [i64; 3] =
                        std::array::from_fn(|a| (0..3).map(|b| element.action[a][b] * m[b]).sum());
                    source[find(image)?] = x;
                    let turns: f64 = (0..3).map(|a| m[a] as f64 * element.translation[a]).sum();
                    phase.push(C64::from_polar(1., -2. * PI * turns));
                }
                if source.contains(&usize::MAX) {
                    return Err(invalid(
                        "an operation maps the local-field vectors onto fewer of them",
                    ));
                }
                Ok(Rotated {
                    head: element.rotation,
                    source,
                    phase,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(Completion {
            operations,
            negative,
        }))
    }
}

/// One operation's action on the rows of a polarizability: the head rotation, and for the
/// local-field row `x` the row `R^-1 G_x` it reads and the phase `e^{-iG_x.t}`.
struct Rotated {
    head: Matrix3<f64>,
    source: Vec<usize>,
    phase: Vec<C64>,
}

/// The group average that completes a polarizability summed over a zone (module documentation).
pub(super) struct Completion {
    operations: Vec<Rotated>,
    negative: Vec<usize>,
}

impl Completion {
    /// `(1 / 2|G|) sum_o U_o [chi + T(chi)] U_o^dagger` of `chi` (the three head rows, then the
    /// local-field vectors the completion was built for).
    pub(super) fn complete(&self, chi: &DMatrix<C64>) -> DMatrix<C64> {
        let reversed = self.reversed(chi);
        let mut sum = DMatrix::<C64>::zeros(chi.nrows(), chi.ncols());
        for operation in &self.operations {
            sum += operation.apply(chi);
            sum += operation.apply(&reversed);
        }
        sum / C64::new(2. * self.operations.len() as f64, 0.)
    }

    /// `T(chi)_{xy} = s_x s_y chi_{-y, -x}`: the polarizability at `-k` from the one at `k`.
    fn reversed(&self, chi: &DMatrix<C64>) -> DMatrix<C64> {
        let n = chi.nrows();
        let flip = |x: usize| if x < 3 { x } else { 3 + self.negative[x - 3] };
        let sign = |x: usize| if x < 3 { -1. } else { 1. };
        DMatrix::from_fn(n, n, |x, y| chi[(flip(y), flip(x))] * (sign(x) * sign(y)))
    }

    /// `(1 / |G|) sum_o R t R^T` of a real `3 x 3` tensor summed over a zone (the first moment).
    pub(super) fn tensor(&self, t: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
        let t = Matrix3::from_fn(|a, b| t[a][b]);
        let sum = self
            .operations
            .iter()
            .fold(Matrix3::zeros(), |s, o| s + o.head * t * o.head.transpose());
        let mean = sum / self.operations.len() as f64;
        std::array::from_fn(|a| std::array::from_fn(|b| mean[(a, b)]))
    }
}

impl Rotated {
    /// `U chi U^dagger`.
    fn apply(&self, chi: &DMatrix<C64>) -> DMatrix<C64> {
        let n = chi.nrows();
        let mut rows = DMatrix::<C64>::zeros(n, n);
        for c in 0..n {
            for a in 0..3 {
                rows[(a, c)] = (0..3).map(|b| chi[(b, c)] * self.head[(a, b)]).sum();
            }
            for (x, (&source, &phase)) in self.source.iter().zip(&self.phase).enumerate() {
                rows[(3 + x, c)] = phase * chi[(3 + source, c)];
            }
        }
        let mut out = DMatrix::<C64>::zeros(n, n);
        for r in 0..n {
            for a in 0..3 {
                out[(r, a)] = (0..3).map(|d| rows[(r, d)] * self.head[(a, d)]).sum();
            }
            for (y, (&source, &phase)) in self.source.iter().zip(&self.phase).enumerate() {
                out[(r, 3 + y)] = phase.conj() * rows[(r, 3 + source)];
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A quarter turn about z with a fractional translation.
    fn quarter_turn(translation: [f64; 3]) -> Element {
        Element {
            action: [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
            rotation: Matrix3::new(0., -1., 0., 1., 0., 0., 0., 0., 1.),
            translation,
        }
    }

    fn zone_of(group: Vec<Element>) -> Zone {
        Zone {
            points: vec![[0.; 3]],
            stars: vec![1.],
            whole: 1,
            operations: group.len(),
            whole_because: None,
            group: Some(group),
        }
    }

    #[test]
    fn the_group_permutes_the_vectors_exactly_and_puts_the_phase_of_its_translation() {
        let body = [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]];
        let zone = zone_of(vec![quarter_turn([0.25, 0., 0.])]);
        let completion = zone.completion(&body).unwrap().unwrap();
        let operation = &completion.operations[0];
        // the row of G reads the row of R^-1 G: the vector at (1, 0, 0) is the image of (0, -1, 0)
        assert_eq!(operation.source, vec![3, 0, 1, 2]);
        assert_eq!(completion.negative, vec![2, 3, 0, 1]);
        // e^{-2 pi i m . tau} of the vector (1, 0, 0) with tau = (1/4, 0, 0) is -i, the others 1
        assert!((operation.phase[0] - C64::new(0., -1.)).norm() < 1e-15);
        assert!((operation.phase[1] - C64::new(1., 0.)).norm() < 1e-15);
        assert!((operation.phase[2] - C64::new(0., 1.)).norm() < 1e-15);
        assert!((operation.phase[3] - C64::new(1., 0.)).norm() < 1e-15);
    }

    #[test]
    fn vectors_a_cutoff_left_open_fail_with_the_reason_the_whole_mesh_answers() {
        let zone = zone_of(vec![quarter_turn([0.; 3])]);
        // closed under the negation, not under the quarter turn
        let along_x = [[1, 0, 0], [-1, 0, 0]];
        // the quarter turn keeps three of the four, the negation of one is missing
        let three = [[1, 0, 0], [0, 1, 0], [-1, 0, 0]];
        for body in [&along_x[..], &three[..]] {
            let error = zone.completion(body).err().unwrap();
            assert_eq!(declining(&error), Some(OPEN_SHELL), "{body:?}");
        }
        // a failure that is not the request's is not answered by the whole mesh
        assert_eq!(declining(&invalid("a lattice that is singular")), None);
    }

    #[test]
    fn the_head_rotation_is_orthogonal_to_the_machine_for_a_distorted_lattice() {
        let turn = nalgebra::Rotation3::from_axis_angle(&nalgebra::Vector3::z_axis(), 0.3);
        let distorted = turn.matrix() + Matrix3::from_fn(|a, b| 1e-5 * ((a + 2 * b) % 3) as f64);
        let rotation = nearest_rotation(&distorted);
        assert!((rotation.transpose() * rotation - Matrix3::identity()).norm() < 1e-14);
        assert!((rotation - turn.matrix()).norm() < 1e-4);
        assert!((rotation.determinant() - 1.).abs() < 1e-14);
    }
}
