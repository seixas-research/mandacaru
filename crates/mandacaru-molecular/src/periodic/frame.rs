//! The lattice-periodic operators of the deterministic degenerate-orbital frame on a PAW-LCAO or
//! Gaussian supercell (the periodic counterpart of the lab-frame moments of [`crate::frame`],
//! where a position operator is undefined), and their derivatives.
//!
//! The coordinates are intrinsic to the crystal: supercell fractions `f_a` of the three cell
//! vectors, measured from an origin that moves with the atoms. A rigid rotation of the crystal
//! (cell, atoms and grid together) leaves every `f` unchanged, a rigid translation shifts the
//! origin with the atoms, and a permutation of the atoms does not move it. Every operator is a
//! trigonometric polynomial of period one in `f` with the harmonics `n = 1..=N_a` of the mesh
//! size `N_a`, so that it couples orbitals of different crystal momenta (`k` with `-k`, a star
//! of `k`) as well as orbitals of one momentum (the multiple `N_a` is periodic in the primitive
//! cell).
//!
//! The origin on each axis is the phase of the nuclear-charge structure factor
//! `sum_A Z_A e^{2 pi i tau_A}` of the primitive cell (`tau` primitive fractions); where that
//! vanishes, the fraction of the atom whose environment sorts first (atoms that sort equal are
//! images of one another by a translation of the crystal, so either gives the same frame up to
//! that translation).
use crate::{invalid, real::MolecularReal, MolecularIntegrals};
use mandacaru_math::{product, storage::SampleBlocks, Result};
use mandacaru_periodic::wannier::downfold::{
    basis::{for_each_motion, for_each_strain_motion, MotionValues},
    SupercellEngine,
};
use mandacaru_periodic::{Crystal, KPoint};
use nalgebra::{ComplexField, DMatrix, Matrix3, RealField, Vector3};
use num_complex::Complex;

/// A structure factor below this fraction of the total nuclear charge has no phase to speak of.
const VANISHING_STRUCTURE_FACTOR: f64 = 1e-3;

/// The intrinsic coordinates of a PAW-LCAO supercell.
pub(crate) struct CellFrame<R: MolecularReal> {
    mesh: [usize; 3],
    /// Primitive atoms (the supercell's atoms are cell-major: the first ones are cell zero).
    atoms: usize,
    /// `f = reciprocal r - origin`.
    reciprocal: Matrix3<R>,
    origin: [R; 3],
    /// `d u0_a / d tau_{A a}` of the origin in primitive fractions, per primitive atom (the three
    /// axes), summing to one over the atoms.
    weights: Vec<[R; 3]>,
}

/// `E_a = sum_n cos(2 pi n f_a)/n`, `O_a = sum_n sin(2 pi n f_a)/n` and their derivatives.
struct Series<R> {
    even: [R; 3],
    odd: [R; 3],
    even_slope: [R; 3],
    odd_slope: [R; 3],
}

/// The atoms' environments as integers: for atom `i`, its charge and the sorted charges and
/// relative fractions (rounded to 1e-6) of every atom.
fn anchor<R: MolecularReal>(numbers: &[u8], fractions: &[[R; 3]]) -> usize {
    let key = |i: usize| {
        let mut others: Vec<(u8, [i64; 3])> = (0..fractions.len())
            .map(|j| {
                let relative = std::array::from_fn(|a| {
                    let d = (fractions[j][a] - fractions[i][a]).report();
                    ((d * 1e6).round() as i64).rem_euclid(1_000_000)
                });
                (numbers[j], relative)
            })
            .collect();
        others.sort_unstable();
        (numbers[i], others)
    };
    (0..fractions.len()).min_by_key(|&i| key(i)).unwrap_or(0)
}

impl<R: MolecularReal> CellFrame<R> {
    /// The frame of the PAW-LCAO or Gaussian supercell of `integrals`.
    pub(crate) fn new(integrals: &MolecularIntegrals<R>) -> Result<Self> {
        let (mesh, atoms) = match (&integrals.paw_supercell, &integrals.supercell) {
            (Some(source), _) => (source.mesh, source.setup.centers.len()),
            (None, Some(cell)) => (cell.mesh, cell.primitive.numbers().len()),
            _ => return Err(invalid("a periodic orbital frame needs a supercell")),
        };
        let cell = integrals.geometry.cell();
        let lattice = Matrix3::<R>::from_fn(|x, a| R::narrow(cell[a][x]));
        let reciprocal = lattice
            .try_inverse()
            .ok_or_else(|| invalid("the supercell is singular"))?;
        let numbers = integrals.geometry.numbers();
        let positions = integrals.geometry.positions();
        if atoms == 0 || numbers.len() < atoms {
            return Err(invalid("the supercell has no primitive cell"));
        }
        // Primitive fractions of the atoms of cell zero.
        let fractions: Vec<[R; 3]> = (0..atoms)
            .map(|i| {
                let p = Vector3::from(positions[i].map(R::narrow));
                let f = reciprocal * p;
                std::array::from_fn(|a| f[a] * R::constant(mesh[a] as f64))
            })
            .collect();
        let charge: f64 = numbers[..atoms].iter().map(|&z| f64::from(z)).sum();
        let tau = R::constant(2. * std::f64::consts::PI);
        let first = anchor(&numbers[..atoms], &fractions);
        let mut origin = [R::ZERO; 3];
        let mut weights = vec![[R::ZERO; 3]; atoms];
        for a in 0..3 {
            let (mut re, mut im) = (R::ZERO, R::ZERO);
            for i in 0..atoms {
                let z = R::constant(f64::from(numbers[i]));
                let angle = tau * fractions[i][a];
                re += z * ComplexField::cos(angle);
                im += z * ComplexField::sin(angle);
            }
            let square = re * re + im * im;
            let limit = R::constant(VANISHING_STRUCTURE_FACTOR * charge);
            let u = if square > limit * limit {
                for (i, w) in weights.iter_mut().enumerate() {
                    let z = R::constant(f64::from(numbers[i]));
                    let angle = tau * fractions[i][a];
                    w[a] = z * (ComplexField::cos(angle) * re + ComplexField::sin(angle) * im)
                        / square;
                }
                RealField::atan2(im, re) / tau
            } else {
                weights[first][a] = R::ONE;
                fractions[first][a]
            };
            origin[a] = u / R::constant(mesh[a] as f64);
        }
        Ok(Self {
            mesh,
            atoms,
            reciprocal,
            origin,
            weights,
        })
    }

    fn series(&self, position: [f64; 3]) -> Series<R> {
        let p = Vector3::from(position.map(R::narrow));
        let f = self.reciprocal * p;
        let tau = R::constant(2. * std::f64::consts::PI);
        let mut out = Series {
            even: [R::ZERO; 3],
            odd: [R::ZERO; 3],
            even_slope: [R::ZERO; 3],
            odd_slope: [R::ZERO; 3],
        };
        for a in 0..3 {
            let angle = tau * (f[a] - self.origin[a]);
            for n in 1..=self.mesh[a] {
                let phase = angle * R::constant(n as f64);
                let (s, c) = (ComplexField::sin(phase), ComplexField::cos(phase));
                let inverse = R::ONE / R::constant(n as f64);
                out.even[a] += c * inverse;
                out.odd[a] += s * inverse;
                out.even_slope[a] -= tau * s;
                out.odd_slope[a] += tau * c;
            }
        }
        out
    }

    /// The operators at `position` (Bohr), tried in this order as [`crate::frame`]'s moments are:
    /// the even axis combination, the cross products, the odd axis combination and a mixed one.
    pub(crate) fn operators(&self, position: [f64; 3]) -> [R; 4] {
        let s = self.series(position);
        let (e, o, k) = (s.even, s.odd, R::constant);
        [
            e[0] + k(1.7) * e[1] + k(2.9) * e[2],
            o[0] * o[1] + k(1.3) * o[1] * o[2] + k(1.9) * o[2] * o[0],
            o[0] + k(1.4) * o[1] + k(2.1) * o[2],
            o[0] * e[1] + k(1.3) * o[1] * e[2] + k(1.7) * o[2] * e[0],
        ]
    }

    /// `d / d f` of operator `level` of [`Self::operators`].
    fn operator_slope(&self, level: usize, position: [f64; 3]) -> [R; 3] {
        let s = self.series(position);
        let (e, o, de, d) = (s.even, s.odd, s.even_slope, s.odd_slope);
        let k = R::constant;
        match level {
            0 => [de[0], k(1.7) * de[1], k(2.9) * de[2]],
            1 => [
                d[0] * (o[1] + k(1.9) * o[2]),
                d[1] * (o[0] + k(1.3) * o[2]),
                d[2] * (k(1.3) * o[1] + k(1.9) * o[0]),
            ],
            2 => [d[0], k(1.4) * d[1], k(2.1) * d[2]],
            _ => [
                d[0] * e[1] + k(1.7) * o[2] * de[0],
                k(1.3) * d[1] * e[2] + o[0] * de[1],
                k(1.7) * d[2] * e[0] + k(1.3) * o[1] * de[2],
            ],
        }
    }

    /// Three generic functionals of an orbital function, each a product over the axes so that
    /// every crystal momentum of the supercell has a component in them: the first one that is
    /// not negligible fixes an orbital's sign.
    pub(crate) fn functionals(&self, position: [f64; 3]) -> [R; 3] {
        let s = self.series(position);
        let k = R::constant;
        let weights = [
            [[0.23, 0.9], [0.37, 1.3], [0.53, 1.7]],
            [[-0.31, 1.1], [0.29, -0.6], [-0.41, 0.8]],
            [[0.47, -0.5], [-0.19, -1.2], [0.61, 1.5]],
        ];
        weights.map(|axes| {
            (0..3).fold(R::ONE, |product, a| {
                product * (R::ONE + k(axes[a][0]) * s.even[a] + k(axes[a][1]) * s.odd[a])
            })
        })
    }
}

/// What the frame of the supercell's degenerate clusters is built on: the crystal of the mesh in
/// the engines' view.
pub(super) struct FrameCrystal<'a, R: MolecularReal> {
    pub crystal: &'a Crystal<R>,
    pub mesh: [usize; 3],
    pub points: &'a [KPoint<R>],
    pub harmonics: &'a DMatrix<Complex<R>>,
    pub engine: &'a SupercellEngine<R>,
}

/// The supercell's basis values and, for operator densities `d` (raw basis) by level, the two
/// objects the derivative needs: `T = sum_l diag(w_l) chi d_l` (points by functions) and the
/// densities `rho_l(g) = chi d_l chi` of the levels.
struct Fields<R: MolecularReal> {
    frame: CellFrame<R>,
    weighted: DMatrix<R>,
    densities: Vec<(usize, Vec<R>)>,
    /// `sum_l sum_g w_l rho_l`.
    value: R,
}

fn fields<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    terms: &[(usize, DMatrix<R>)],
) -> Result<Fields<R>> {
    let frame = CellFrame::new(integrals)?;
    let ctx = &integrals.context;
    let m = integrals.m();
    let points = integrals.quadrature_points();
    let _held = ctx.reserve(product(&[
        points,
        m + terms.len(),
        std::mem::size_of::<R>(),
    ])?)?;
    let mut weighted = DMatrix::<R>::zeros(points, m);
    let mut densities: Vec<(usize, Vec<R>)> = terms
        .iter()
        .map(|(level, _)| (*level, vec![R::ZERO; points]))
        .collect();
    let mut value = R::ZERO;
    let mut blocks = SampleBlocks::<R>::new_in(ctx, &integrals.samples, m, points)?;
    let stride = blocks.stride();
    let _work = ctx.reserve(product(&[stride, 2 * m + 4, std::mem::size_of::<R>()])?)?;
    for start in (0..points).step_by(stride) {
        let count = blocks.load(start)?;
        let samples = nalgebra::DMatrixView::from_slice_with_strides_generic(
            blocks.values(),
            nalgebra::Dyn(count),
            nalgebra::Dyn(m),
            nalgebra::Const::<1>,
            nalgebra::Dyn(stride),
        );
        for ((level, d), (_, rho)) in terms.iter().zip(&mut densities) {
            let acted: DMatrix<R> = samples * d;
            for i in 0..count {
                let w = frame.operators(integrals.quadrature_point(start + i))[*level];
                let density: R = (0..m).map(|a| acted[(i, a)] * samples[(i, a)]).sum();
                rho[start + i] = density;
                value += w * density;
                for a in 0..m {
                    weighted[(start + i, a)] += w * acted[(i, a)];
                }
            }
        }
    }
    Ok(Fields {
        frame,
        weighted,
        densities,
        value,
    })
}

/// `2 sum_{a g} d chi_a(g) T(g, a)`.
fn basis_motion<R: MolecularReal>(values: &MotionValues<R>, weighted: &DMatrix<R>) -> R {
    let mut sum = R::ZERO;
    for (a, function) in values.iter().enumerate() {
        let column: R = function
            .as_slice()
            .iter()
            .enumerate()
            .map(|(g, v)| v.re * weighted[(g, a)])
            .sum();
        sum += column;
    }
    R::constant(2.) * sum
}

/// `sum_l tr(d_l W_l)`, `W_l` the raw-basis matrix of operator `l` on the supercell of `integrals`.
pub(super) fn value<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    terms: &[(usize, DMatrix<R>)],
) -> Result<R> {
    Ok(fields(integrals, terms)?.value * integrals.quadrature_measure())
}

/// `sum_l tr(d_l dW_l / d tau_A)` for the collective motion of each primitive atom (Hartree-free
/// units of the operators, per Bohr), `W_l` the raw-basis matrix of operator `l`: the basis
/// functions moving through the fixed field and the field moving with the origin.
pub(super) fn gradient<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    source: &FrameCrystal<'_, R>,
    terms: &[(usize, DMatrix<R>)],
) -> Result<Vec<[R; 3]>>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let fields = fields(integrals, terms)?;
    let frame = &fields.frame;
    let dv = integrals.quadrature_measure();
    let m = integrals.m();
    let mut out = vec![[R::ZERO; 3]; frame.atoms];
    let identity = DMatrix::<R>::identity(m, m);
    for_each_motion(
        source.crystal,
        source.mesh,
        source.points,
        source.harmonics,
        &identity,
        source.engine,
        &mut |atom, axis, values| {
            out[atom][axis] += basis_motion(values, &fields.weighted) * dv;
            Ok(())
        },
    )?;
    // The origin: d f_a / d R_Ax = -w_Aa B_ax.
    let mut slope = [R::ZERO; 3];
    for (level, rho) in &fields.densities {
        for (g, density) in rho.iter().enumerate() {
            let d = frame.operator_slope(*level, integrals.quadrature_point(g));
            for a in 0..3 {
                slope[a] += *density * d[a];
            }
        }
    }
    for (atom, row) in out.iter_mut().enumerate() {
        for (x, value) in row.iter_mut().enumerate() {
            for (a, s) in slope.iter().enumerate() {
                *value -= *s * frame.weights[atom][a] * frame.reciprocal[(a, x)] * dv;
            }
        }
    }
    Ok(out)
}

/// `sum_l tr(d_l dW_l / d eps_ab)` under the strain of the cell (the fractions, and with them the
/// operator fields at the moving grid nodes, do not change).
pub(super) fn strain<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    source: &FrameCrystal<'_, R>,
    terms: &[(usize, DMatrix<R>)],
) -> Result<[[R; 3]; 3]>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let fields = fields(integrals, terms)?;
    let dv = integrals.quadrature_measure();
    let m = integrals.m();
    let mut out = [[R::ZERO; 3]; 3];
    for (a, row) in out.iter_mut().enumerate() {
        row[a] = fields.value * dv;
    }
    let identity = DMatrix::<R>::identity(m, m);
    for_each_strain_motion(
        source.crystal,
        source.mesh,
        source.points,
        source.harmonics,
        &identity,
        source.engine,
        &mut |a, b, values| {
            out[a][b] += basis_motion(values, &fields.weighted) * dv;
            Ok(())
        },
    )?;
    Ok(out)
}
