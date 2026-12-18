//! The matrix-derivative terms: `sum_{s,k} deg w_k Re tr[D dH_X - W dS_X]` with the basis
//! functions and the projectors moving rigidly with their atoms.
//!
//! A cross term `dM_X = P_X G + G^+ P_X` contracts as `2 Re sum_{mu in X} (G D)_{mumu}`, so one
//! pass over the elements scatters the force of every atom at once. The projections use the
//! ownership identity `dC_X = P_X G_C - G_C Q_X`: with `Z = H_C C^+ D - q C^+ W` (`p x m`),
//! `H_C = D_ion + sum_a m_a B_a (+ O_s)`, the contribution is `2 Re sum G_C[mu,p] Z[p,mu]`,
//! added to the owner of `mu` (the rows) and subtracted from the owner of `p` (the columns).
//! The +U operator joins `D_ion` here and nowhere else.
use super::{invalid, spin_orbit::Gradient, Derivatives, Frozen, Matrix, Term};
use mandacaru_communications::Ranks;
use mandacaru_math::{Real, Result};
use num_complex::Complex;

/// `dE/dtau` per atom, matrix terms only.
pub struct Pulay<R: Real = f64> {
    pub overlap: Vec<[R; 3]>,
    pub kinetic: Vec<[R; 3]>,
    pub local: Vec<[R; 3]>,
    pub short_range: Vec<[R; 3]>,
    pub kinetic_density: Vec<[R; 3]>,
    pub rows: Vec<[R; 3]>,
    pub columns: Vec<[R; 3]>,
    /// The spin-orbit union-projector term (spinor requests; zero otherwise).
    pub spin_orbit: Gradient<R>,
}

impl<R: Real> Pulay<R> {
    fn new(atoms: usize) -> Self {
        let zero = || vec![[R::ZERO; 3]; atoms];
        Pulay {
            overlap: zero(),
            kinetic: zero(),
            local: zero(),
            short_range: zero(),
            kinetic_density: zero(),
            rows: zero(),
            columns: zero(),
            spin_orbit: Gradient::new(atoms),
        }
    }

    fn term(&mut self, term: Term) -> &mut Vec<[R; 3]> {
        match term {
            Term::Overlap => &mut self.overlap,
            Term::Kinetic => &mut self.kinetic,
            Term::Local => &mut self.local,
            Term::ShortRange => &mut self.short_range,
            Term::KineticDensity => &mut self.kinetic_density,
        }
    }
}

/// `D_ion + sum_a m_a B_a (+ O)`: the projector-space operator of one spin channel.
pub fn projector_operator<R: Real, D: Derivatives<R>>(
    d: &D,
    fields: &D::Fields,
    hubbard: Option<&Matrix<R>>,
) -> Matrix<R> {
    let mut operator = d.ion_operator().clone();
    for (block, &m) in d.blocks().iter().zip(d.moments(fields)) {
        operator += block * m;
    }
    if let Some(o) = hubbard {
        operator += o;
    }
    operator
}

/// `Re sum_{ij} left[i, j] right[j, i]` (`Re tr[left right]`), without forming the product.
fn trace_re<R: Real>(left: &Matrix<R>, right: &Matrix<R>) -> R {
    let (n, m) = left.shape();
    let mut sum = Complex::new(R::ZERO, R::ZERO);
    for j in 0..m {
        for i in 0..n {
            sum += left[(i, j)] * right[(j, i)];
        }
    }
    sum.re
}

/// `2 Re sum_nu G[mu,nu] M[nu,mu]` for every row `mu`, scattered to the owner of `mu`.
fn scatter_rows<R: Real>(
    out: &mut [[R; 3]],
    owner: &[usize],
    axis: usize,
    weight: R,
    g: &Matrix<R>,
    m: &Matrix<R>,
) {
    for (mu, &atom) in owner.iter().enumerate() {
        let row: Complex<R> = (0..g.ncols()).map(|nu| g[(mu, nu)] * m[(nu, mu)]).sum();
        out[atom][axis] += R::constant(2.0) * weight * row.re;
    }
}

/// The derivative data of one k-point: what [`contract`] contracts, produced on a k-point lane.
struct KData<R: Real> {
    c: Matrix<R>,
    gc: [Matrix<R>; 3],
    /// Per spin channel: the cross matrices of the terms, in [`Term::of`] order, and the
    /// moving spheres.
    spins: Vec<(Vec<(Term, [Matrix<R>; 3])>, Vec<[Matrix<R>; 3]>)>,
    spin_orbit: Option<(Matrix<R>, [Matrix<R>; 3])>,
}

impl<R: Real> KData<R> {
    /// The bytes this point's derivative data holds, from the shapes of its matrices.
    fn bytes(&self) -> usize {
        let matrix = |m: &Matrix<R>| m.len() * std::mem::size_of::<Complex<R>>();
        let triple = |ms: &[Matrix<R>; 3]| ms.iter().map(matrix).sum::<usize>();
        let spins: usize = self
            .spins
            .iter()
            .map(|(crosses, spheres)| {
                crosses.iter().map(|(_, g)| triple(g)).sum::<usize>()
                    + spheres.iter().map(triple).sum::<usize>()
            })
            .sum();
        let spin_orbit = self
            .spin_orbit
            .as_ref()
            .map_or(0, |(c, g)| matrix(c) + triple(g));
        matrix(&self.c) + triple(&self.gc) + spins + spin_orbit
    }
}

impl<R: Real> super::Accumulator for Pulay<R> {
    fn numbers(&self) -> usize {
        7 * self.overlap.len() * 3
    }

    /// The seven per-atom sums the points add to, in a fixed order (a spinor's sum, which no group
    /// of ranks forms, is not among them).
    fn pack(&self, into: &mut Vec<f64>) {
        for part in [
            &self.overlap,
            &self.kinetic,
            &self.local,
            &self.short_range,
            &self.kinetic_density,
            &self.rows,
            &self.columns,
        ] {
            into.extend(part.iter().flatten().map(|x| x.report()));
        }
    }

    fn unpack(&mut self, from: &[f64]) -> Result<()> {
        let atoms = self.overlap.len();
        if from.len() != 7 * atoms * 3 {
            return Err(invalid("a force sum arrived with the wrong length"));
        }
        let mut numbers = from.iter().copied();
        for part in [
            &mut self.overlap,
            &mut self.kinetic,
            &mut self.local,
            &mut self.short_range,
            &mut self.kinetic_density,
            &mut self.rows,
            &mut self.columns,
        ] {
            for atom in part.iter_mut() {
                for value in atom.iter_mut() {
                    *value = R::constant(numbers.next().unwrap_or(0.0));
                }
            }
        }
        Ok(())
    }
}

pub fn contract<R: Real, D: Derivatives<R>>(
    d: &D,
    frozen: &Frozen<D::Fields, R>,
) -> Result<Pulay<R>> {
    contract_on(d, Ranks::whole(), frozen)
}

/// [`contract`] with the k-points split across `ranks` ([`super::kpoint_fold`]).
pub(crate) fn contract_on<R: Real, D: Derivatives<R>>(
    d: &D,
    ranks: Ranks<'_>,
    frozen: &Frozen<D::Fields, R>,
) -> Result<Pulay<R>> {
    let reference = d.layout().reference;
    contract_matrices_with_orthonormal(
        d,
        ranks,
        &frozen.fields,
        frozen.hubbard.as_deref(),
        frozen.hubbard_orthonormal.as_ref(),
        |s, k| {
            let bands = &frozen.state.bands[s][k];
            (bands.density(), bands.weighted(reference))
        },
    )
}

/// [`contract`] at any density `D` and energy-weighted density `W` of each `(spin, k)`
/// (`matrices(spin, k)`, Hermitian `m x m`, in the provider's rows; not necessarily those of
/// bands: the relaxed densities of a correlated state are not positive), with `extra[spin]`
/// added to the projector operator (the +U operator of the crystal; the Hartree-Fock one-center
/// operator of the PAW-LCAO supercell).
pub fn contract_matrices<R: Real, D: Derivatives<R>>(
    d: &D,
    fields: &D::Fields,
    extra: Option<&[Matrix<R>]>,
    matrices: impl Fn(usize, usize) -> (Matrix<R>, Matrix<R>) + Sync,
) -> Result<Pulay<R>> {
    contract_matrices_with_orthonormal(d, Ranks::whole(), fields, extra, None, matrices)
}

fn contract_matrices_with_orthonormal<R: Real, D: Derivatives<R>>(
    d: &D,
    ranks: Ranks<'_>,
    fields: &D::Fields,
    extra: Option<&[Matrix<R>]>,
    orthonormal: Option<&super::OrthonormalHubbard<R>>,
    matrices: impl Fn(usize, usize) -> (Matrix<R>, Matrix<R>) + Sync,
) -> Result<Pulay<R>> {
    let l = d.layout();
    // The `+U` operator is refused where it is made (`Hubbard::operators_on`); the sphere
    // operator is the same on every rank, so `extra` does not stop a group.
    if !ranks.is_whole() && (l.request.spinor || orthonormal.is_some()) {
        return Err(mandacaru_math::Error::Unsupported(
            "the force of a spin-orbit or DFT+U crystal does not split its k-points across ranks"
                .into(),
        ));
    }
    let mut out = Pulay::new(l.atoms);
    let terms = Term::of(&l.request.functional)?;
    // What one point holds: C, G_C (m x p), per spin the term crosses and the spheres (m x m).
    let per_lane = super::matrix_bytes(4, l.m, l.p)?
        .checked_add(super::matrix_bytes(
            l.spins * 3 * (terms.len() + l.atoms),
            l.m,
            l.m,
        )?)
        .ok_or(mandacaru_math::Error::Overflow)?;
    let produce = |k: usize| -> Result<KData<R>> {
        let c = d.projection(k)?;
        let gc = d.projection_gradient(k)?;
        let mut spins = Vec::with_capacity(l.spins);
        for s in 0..l.spins {
            let crosses = terms
                .iter()
                .map(|&t| d.cross(s, k, t, fields).map(|g| (t, g)))
                .collect::<Result<Vec<_>>>()?;
            let spheres = d.sphere_cross(s, k, fields)?;
            spins.push((crosses, spheres));
        }
        let spin_orbit = if l.request.spinor {
            Some((
                d.spin_orbit_projection(k)?,
                d.spin_orbit_projection_gradient(k)?,
            ))
        } else {
            None
        };
        Ok(KData {
            c,
            gc,
            spins,
            spin_orbit,
        })
    };
    // The contraction of each point in k order, as the serial loop ran it.
    let consume = |out: &mut Pulay<R>, k: usize, data: KData<R>| -> Result<()> {
        let KData {
            c,
            gc,
            spins,
            spin_orbit,
        } = data;
        for (s, (crosses, spheres)) in spins.into_iter().enumerate() {
            let (density, mut weighted) = matrices(s, k);
            if let Some(ortho) = orthonormal {
                weighted -= &ortho.dw_metric[s][k];
            }
            let w = R::constant(l.degeneracy * l.weights[k]);
            for (term, g) in &crosses {
                // P1 enters the energy through -W dS, every other term through D dH.
                let (m, sign) = match term {
                    Term::Overlap => (&weighted, -R::ONE),
                    _ => (&density, R::ONE),
                };
                for (axis, ga) in g.iter().enumerate() {
                    scatter_rows(out.term(*term), &l.row_owner, axis, sign * w, ga, m);
                }
            }
            // P4's moving spheres: each sphere atom pays for the functions' rigid translation.
            if !spheres.is_empty() && spheres.len() != l.atoms {
                return Err(invalid("crystal gradient: one sphere derivative per atom"));
            }
            for (atom, g) in spheres.iter().enumerate() {
                for (axis, ga) in g.iter().enumerate() {
                    // `Re tr[G D]` as the elementwise sum `Re sum_ij G[i, j] D[j, i]`.
                    let t = R::constant(2.0) * w * trace_re(ga, &density);
                    out.short_range[atom][axis] -= t;
                }
            }
            let hub_op = match orthonormal {
                Some(ortho) => Some(&ortho.operators[s][k]),
                None => extra.map(|o| &o[s]),
            };
            let operator = projector_operator(d, fields, hub_op);
            let cd = c.adjoint() * &density;
            let mut z = &operator * &cd - d.augmentation() * c.adjoint() * &weighted;
            if let Some(ortho) = orthonormal {
                z += &ortho.z_metric[s][k];
            }
            for (axis, ga) in gc.iter().enumerate() {
                for (mu, &row) in l.row_owner.iter().enumerate() {
                    for (p, &column) in l.projector_owner.iter().enumerate() {
                        let t = R::constant(2.0) * w * (ga[(mu, p)] * z[(p, mu)]).re;
                        out.rows[row][axis] += t;
                        out.columns[column][axis] -= t;
                    }
                }
            }
        }
        if let Some((c_so, g_so)) = spin_orbit {
            if l.spins != 1 || l.degeneracy != 1.0 {
                return Err(invalid(
                    "crystal gradient: a spinor layout has one spin channel of degeneracy 1",
                ));
            }
            // The spin-orbit matrix moves with the atoms only through its own projections: no
            // `dS`, no hat, no `W`. `D` is the spinor density in the provider's frame.
            let so = d.spin_orbit()?;
            for s in 0..l.spins {
                so.add_k(
                    &mut out.spin_orbit,
                    R::constant(l.degeneracy * l.weights[k]),
                    &c_so,
                    &g_so,
                    &matrices(s, k).0,
                )?;
            }
        }
        Ok(())
    };
    d.prepare(ranks)?;
    let _stage = d.context().map(|c| c.stage("force k-point terms"));
    super::kpoint_fold(
        ranks,
        d.context(),
        ranks.block(0..l.weights.len()),
        per_lane,
        (produce, KData::bytes),
        &mut out,
        consume,
    )?;
    Ok(out)
}
