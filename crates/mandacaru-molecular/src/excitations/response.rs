//! The linear-response operator of a closed-shell molecular reference.
//!
//! A trial vector `y` (occupied x virtual, index `i * v + a`) stands for the change of each
//! spin's density matrix `dD = sum_ia y_ia (|i><a| + |a><i|)` (`dD_dn = dD_up` for a singlet,
//! `-dD_up` for a triplet). [`Response::sum`] returns `(A + B) y = (e_a - e_i) y + <i| F1 |a>`,
//! where `F1` is the first-order change of the reference's own Fock matrix: so the kernel is the
//! exact second derivative of the energy the SCF minimizes, piece by piece.
//!
//! - Kohn-Sham: the Hartree potential of the transition density by the SCF's isolated Poisson
//!   solver, the PAW compensation pairs `PawKohnSham::pairs` (quadratic in D), and the
//!   adiabatic XC kernel of the smooth density ([`models::xc_kernel`](mandacaru_models::xc_kernel)).
//!   The linearized PAW one-center energy has no second derivative, so it adds nothing.
//! - Hartree-Fock: the Coulomb and exchange terms of the SCF's own pair factors (`eri()`, the
//!   one-center `DeltaW` included), transformed to the canonical orbitals once.
//!
//! [`Response::difference`] is `(A - B) y`: the orbital-energy differences plus the exchange, +U
//! and meta-GGA current parts, the only pieces of these kernels that see the antisymmetric part
//! of `dD`. A meta-GGA's plain kinetic density depends on the symmetric part only, but the
//! gauge-invariant `tau~ = tau - |j|^2 / (2 n)` the propagation uses (owner decision Q19a) adds
//! `-2 int (v_tau / n) j^{ia} . j^{jb}` per spin (`super::meta::current_elements`), so its
//! `A - B` is not the gap and its Casida roots come from the paired solver.
//! The grid passes run on the calculator's lanes, one trial vector per task, each serial and in
//! a fixed order, so the result is the same for every thread count.
use super::lane::{GridLane, Kernels};
use super::restricted::{
    columns, contract, exchange_products, local_elements_on, pair_density_on, spread, Products,
    Selection,
};
use super::{invalid, Spin};
use crate::{dft, integrals::Eri, MeanField, MolecularIntegrals};
use mandacaru_math::{
    linalg::real_eigen, product, storage::Precision, storage::SampleBlocks, Buffer, Result,
};
use mandacaru_models::realtime;
use mandacaru_models::spin::SpinRep;
use mandacaru_models::{xc_kernel, xc_kernel::Kernel};
use mandacaru_paw::{pair_leaves::Leaf, pair_leaves::PairCorrection, pair_leaves::PairFactor};
use nalgebra::{Const, DMatrix, DMatrixView, Dyn};

/// Points per block of the grid passes.
const BLOCK: usize = 2048;

/// The parts of the pair factors of `eri`, in the order every walker below visits them: the
/// corrections of an augmentation, then the Cholesky columns of its base.
enum Part<'a> {
    Corrections(&'a PairCorrection),
    Columns(&'a Eri),
}
fn parts(eri: &Eri) -> Result<Vec<Part<'_>>> {
    let mut out = Vec::new();
    let mut stack = vec![eri];
    while let Some(eri) = stack.pop() {
        match eri {
            Eri::Augmented {
                base, correction, ..
            } => {
                out.push(Part::Corrections(correction));
                stack.push(base);
            }
            Eri::Cholesky { .. } | Eri::Translated { .. } => out.push(Part::Columns(eri)),
            Eri::Packed { .. } => {
                return Err(mandacaru_math::Error::Unsupported(
                    "linear response needs factored Coulomb integrals, not a packed table".into(),
                ))
            }
        }
    }
    Ok(out)
}

/// Every pair factor `(w_P, L^P)` of `eri` (`(pq|rs) = sum_P w_P L^P_pq L^P_rs`, `m x m`, the
/// frame of the integrals), the one-center corrections included: a Cholesky column as one
/// transient matrix, a stored leaf as it is held.
pub(super) fn each_factor(
    eri: &Eri,
    m: usize,
    mut visit: impl FnMut(f64, PairFactor<'_>),
) -> Result<()> {
    for part in parts(eri)? {
        match part {
            Part::Corrections(correction) => {
                for (w, factor) in correction.iter() {
                    visit(w, factor);
                }
            }
            Part::Columns(eri) => {
                for column in 0..eri.factor_count().unwrap_or(0) {
                    let b = eri.factor(column);
                    debug_assert_eq!(b.nrows(), m);
                    visit(1., PairFactor::Dense(&b));
                }
            }
        }
    }
    Ok(())
}

/// The weights of [`each_factor`]'s factors, in its order.
pub(super) fn factor_weights(eri: &Eri) -> Result<Vec<f64>> {
    let mut out = Vec::new();
    for part in parts(eri)? {
        match part {
            Part::Corrections(correction) => out.extend(correction.weights()),
            Part::Columns(eri) => out.extend((0..eri.factor_count().unwrap_or(0)).map(|_| 1.)),
        }
    }
    Ok(out)
}

/// The factors of [`each_factor`] in the basis of the columns of `frame` (`C^T L C`), in its
/// order: a Cholesky column becomes an `n x n` matrix, a one-center leaf stays an atom's rotated
/// frame (`C^T F`, held once per atom) and its core.
pub(super) fn rotated_factors(eri: &Eri, frame: &DMatrix<f64>) -> Result<Vec<Leaf>> {
    let mut out = Vec::new();
    for part in parts(eri)? {
        match part {
            Part::Corrections(correction) => {
                out.extend(correction.rotated(frame).into_iter().map(|(_, leaf)| leaf))
            }
            Part::Columns(eri) => {
                for column in 0..eri.factor_count().unwrap_or(0) {
                    out.push(Leaf::dense(frame.transpose() * eri.factor(column) * frame));
                }
            }
        }
    }
    Ok(out)
}

/// Pair factors `(pq|rs) = sum_P w_P L^P_pq L^P_rs` in the canonical orbitals.
pub(super) struct Factors {
    pub(super) weights: Vec<f64>,
    pub(super) ov: Vec<DMatrix<f64>>,
    pub(super) oo: Vec<DMatrix<f64>>,
    pub(super) vv: Vec<DMatrix<f64>>,
}
impl Factors {
    /// The factors of `eri` (and their `oo`, `vv` blocks when `exchange`), in `orbitals`.
    pub(super) fn new(
        eri: &Eri,
        orbitals: &DMatrix<f64>,
        o: usize,
        exchange: bool,
    ) -> Result<Self> {
        let m = orbitals.nrows();
        let (co, cv) = (
            orbitals.columns(0, o).into_owned(),
            orbitals.columns(o, m - o).into_owned(),
        );
        let mut out = Self {
            weights: vec![],
            ov: vec![],
            oo: vec![],
            vv: vec![],
        };
        each_factor(eri, m, |weight, factor| {
            out.weights.push(weight);
            out.ov.push(factor.block(&co, &cv));
            if exchange {
                out.oo.push(factor.block(&co, &co));
                out.vv.push(factor.block(&cv, &cv));
            }
        })?;
        Ok(out)
    }
    /// `sum_P w_P (L^P . y) L^P` over the occupied-virtual blocks: `sum_jb (ia|jb) y_jb`.
    pub(super) fn coulomb(&self, y: &DMatrix<f64>) -> DMatrix<f64> {
        let mut out = DMatrix::zeros(y.nrows(), y.ncols());
        for (l, &w) in self.ov.iter().zip(&self.weights) {
            out += l * (w * l.dot(y));
        }
        out
    }
    /// `sum_jb [(ij|ab) + sign (ib|ja)] y_jb`.
    pub(super) fn exchange(&self, y: &DMatrix<f64>, sign: f64) -> DMatrix<f64> {
        let mut out = DMatrix::zeros(y.nrows(), y.ncols());
        for (((oo, vv), ov), &w) in self
            .oo
            .iter()
            .zip(&self.vv)
            .zip(&self.ov)
            .zip(&self.weights)
        {
            out += (oo * y * vv + (ov * y.transpose() * ov) * sign) * w;
        }
        out
    }
}

/// The closed-shell response operator of one spin symmetry and kernel.
pub struct Response<'a> {
    integrals: &'a MolecularIntegrals,
    spin: Spin,
    o: usize,
    v: usize,
    orbitals: DMatrix<f64>,
    energies: Vec<f64>,
    delta: Vec<f64>,
    /// Canonical orbitals on the grid, `[orbital][point]` (Kohn-Sham with a kernel only).
    samples: Option<Buffer<f64>>,
    poisson: bool,
    pairs: Vec<(f64, DMatrix<f64>)>,
    xc: Option<Kernel>,
    factors: Option<Factors>,
    /// Whether `factors` also carry the Coulomb kernel (Hartree-Fock; Kohn-Sham takes it from the
    /// grid).
    factor_coulomb: bool,
    /// The exact-exchange fraction of the factors' exchange kernel (1 for Hartree-Fock, the
    /// screened fraction for HSE06, 0 without).
    exchange: f64,
    /// A screened hybrid's spheres and the ground-state density, for the spin-polarizing
    /// (triplet) part of their semilocal short-range exchange.
    polarization: Option<crate::paw::SphereKernels>,
    /// The r2SCAN kernel, the gradients of the canonical orbitals (`[axis][orbital][point]`) and
    /// the weights `v_tau / n` of the current-density term of `A - B` (`[spin][point]`).
    meta: Option<(xc_kernel::MetaKernel, Buffer<f64>, Buffer<f64>)>,
    /// The +U kernel.
    hubbard: Option<super::hubbard::HubbardKernel>,
    /// The rVV10 correlation's reference fields (`pbe+rvv10`): its kernel acts on the total
    /// density, so on the singlet only.
    nonlocal: Option<mandacaru_models::nonlocal::Reference>,
    /// The orbital-pair products applied so far (`super::restricted`).
    products: Products,
}

/// What a collinear reference needs to be for this module, or the reason it is refused.
pub(super) fn check_reference(integrals: &MolecularIntegrals, reference: &MeanField) -> Result<()> {
    if reference.method == SpinRep::Spinor {
        return Err(invalid(
            "a spinor reference takes the two-component response (`excitations` routes it), not \
             the collinear operators",
        ));
    }
    check_common(integrals, reference)
}

/// What every reference of this module needs to be (collinear or spinor), or the reason it is
/// refused.
pub(super) fn check_common(integrals: &MolecularIntegrals, reference: &MeanField) -> Result<()> {
    let unsupported = |what: String| Err(mandacaru_math::Error::Unsupported(what));
    if integrals.grid.periodic || integrals.supercell.is_some() {
        return Err(invalid(
            "molecular linear response needs an isolated molecule, not a periodic supercell",
        ));
    }
    if integrals.precision() == Precision::Float32 {
        return Err(invalid(
            "linear response runs in float64 only; precision='float32' is not supported",
        ));
    }
    if !reference.converged {
        return Err(invalid(
            "linear response needs a converged reference; the SCF did not converge",
        ));
    }
    reference.require_determinant("linear response")?;
    if reference.aufbau_inversion.is_some() {
        return unsupported(
            "linear response needs an aufbau reference; this state holds an occupied level above \
             an empty one"
                .into(),
        );
    }
    if let Some(name) = reference.functional.as_deref() {
        integrals
            .require_hubbard_scope(name, mandacaru_models::hubbard_request::Use::Excitation)?;
    }
    Ok(())
}

impl<'a> Response<'a> {
    /// The operator of `reference` (a converged closed-shell RHF or restricted Kohn-Sham state of
    /// `integrals`) for `spin` and `coupling`.
    pub fn new(
        integrals: &'a MolecularIntegrals,
        reference: &MeanField,
        spin: Spin,
        coupling: realtime::Kernel,
    ) -> Result<Self> {
        check_reference(integrals, reference)?;
        if reference.method == SpinRep::Unrestricted
            || reference.particles[0] != reference.particles[1]
        {
            return Err(invalid(
                "the spin-adapted response needs a closed-shell restricted reference; an \
                 unrestricted one runs the unrestricted response",
            ));
        }
        if spin == Spin::Unrestricted {
            return Err(invalid(
                "a closed-shell reference is spin-adapted: ask for singlets or triplets",
            ));
        }
        let ctx = &integrals.context;
        let m = integrals.m();
        let o = reference.particles[0];
        if o == 0 || o >= m {
            return Err(invalid(
                "linear response needs at least one occupied and one empty orbital",
            ));
        }
        let v = m - o;
        let density = &reference.densities[0];
        if density.shape() != (m, m) || density.iter().any(|z| z.im.abs() > 1e-12) {
            return Err(invalid(
                "linear response needs a real restricted density matrix",
            ));
        }
        // The reference's own Fock matrix, from the same builder the SCF used; a screened
        // hybrid's screening is built once and serves the Fock matrix and the kernel.
        let functional = reference.functional.clone();
        let mut screening = match functional.as_deref() {
            Some(name) => integrals.screening(name)?,
            None => None,
        };
        let (fock, fields) = match functional.as_deref() {
            Some(name) => {
                let (fock, fields, _, _) = dft::response_with_shared(
                    integrals,
                    std::slice::from_ref(density),
                    name,
                    // A meta-GGA's Fock matrix needs the orbital gradients, as in the SCF.
                    if mandacaru_models::functional(name)?.requires_tau {
                        Some(dft::orbital_gradients(integrals)?)
                    } else {
                        None
                    }
                    .as_ref(),
                    screening.as_ref(),
                )?;
                (fock[0].map(|z| z.re), Some(fields))
            }
            None => (
                super::reference_fock(integrals, reference, std::slice::from_ref(density))?[0]
                    .map(|z| z.re),
                None,
            ),
        };
        let (energies, orbitals) = real_eigen((&fock + fock.transpose()) * 0.5)?;
        let projector = orbitals.columns(0, o) * orbitals.columns(0, o).transpose();
        let stationarity = (projector - density.map(|z| z.re)).amax();
        if stationarity > 1e-6 {
            return Err(invalid(format!(
                "the reference is not stationary: its occupied orbitals differ from the lowest \
                 eigenvectors of its Fock matrix by {stationarity:.2e} (above 1e-6)"
            )));
        }
        if energies[o] - energies[o - 1] <= 1e-6 {
            return Err(invalid(
                "linear response needs a gap between the highest occupied and lowest empty \
                 orbital of the reference",
            ));
        }
        let delta = (0..o)
            .flat_map(|i| (o..m).map(move |a| (i, a)))
            .map(|(i, a)| energies[a] - energies[i])
            .collect();
        let mut response = Self {
            integrals,
            spin,
            o,
            v,
            orbitals,
            energies,
            delta,
            samples: None,
            poisson: false,
            pairs: vec![],
            xc: None,
            factors: None,
            factor_coulomb: false,
            exchange: 0.,
            polarization: None,
            meta: None,
            hubbard: None,
            nonlocal: None,
            products: Products::default(),
        };
        if coupling == realtime::Kernel::Independent {
            return Ok(response);
        }
        let singlet = spin == Spin::Singlet;
        match (functional.as_deref(), fields) {
            (Some(name), Some(fields)) => {
                let paw = integrals.corrections.as_ref().and_then(|c| c.dft.as_ref());
                response.poisson = singlet;
                if singlet {
                    if let Some(paw) = paw {
                        let co = response.orbitals.columns(0, o).into_owned();
                        let cv = response.orbitals.columns(o, v).into_owned();
                        response.pairs = paw
                            .pairs
                            .iter()
                            .map(|(w, b)| (w, b.block(&co, &cv)))
                            .collect();
                    }
                }
                let requires_tau = mandacaru_models::functional(name)?.requires_tau;
                if coupling == realtime::Kernel::Adiabatic && requires_tau {
                    let kernel = super::meta::ground_kernel(
                        integrals,
                        std::slice::from_ref(density),
                        fields.valence.as_slice(),
                    )?;
                    let gradients = super::meta::gradient_samples(integrals, &response.orbitals)?;
                    let weights = super::meta::current_weights(
                        integrals,
                        name,
                        std::slice::from_ref(density),
                        fields.valence.as_slice(),
                    )?;
                    response.meta = Some((kernel, gradients, weights));
                }
                if coupling == realtime::Kernel::Adiabatic && !requires_tau {
                    response.xc = Some(super::lane::semilocal_kernel(
                        integrals,
                        name,
                        fields.valence.as_slice(),
                    )?);
                }
                // The rVV10 kernel of the singlet (the triplet's total-density change is zero),
                // beside the semilocal or the meta-GGA kernel alike: the shared grid pipeline
                // (`super::lane`) adds it to either.
                if let (Some(b), true, realtime::Kernel::Adiabatic) = (
                    mandacaru_models::functional(name)?.nonlocal_b,
                    singlet,
                    coupling,
                ) {
                    response.nonlocal = Some(super::lane::nonlocal_reference(
                        integrals,
                        fields.valence.as_slice(),
                        paw.map(|p| p.core.as_slice()),
                        b,
                    )?);
                }
                if response.poisson || response.xc.is_some() || response.meta.is_some() {
                    response.samples = Some(mo_samples(integrals, &response.orbitals)?);
                }
                if coupling == realtime::Kernel::Adiabatic {
                    if let Some(model) = integrals
                        .corrections
                        .as_ref()
                        .and_then(|c| c.hubbard.as_ref())
                    {
                        response.hubbard = Some(super::hubbard::HubbardKernel::new(
                            model,
                            &[(&response.orbitals, o)],
                        ));
                    }
                }
                if coupling == realtime::Kernel::Adiabatic {
                    if let Some(screening) = screening.take() {
                        // The short-range exact exchange in A and B, on the screened factors the
                        // SCF's exchange uses (their PAW compensation and one-center pieces too).
                        let reserve = product(&[m, m, 8, 4])?;
                        let _memory = ctx.reserve(reserve)?;
                        response.factors =
                            Some(Factors::new(&screening.eri, &response.orbitals, o, true)?);
                        response.exchange = screening.fraction;
                        if !singlet {
                            if let Some(terms) = screening.spin.as_ref() {
                                let d = density.map(|z| z.re);
                                response.polarization =
                                    Some(terms.polarization_kernel(ctx, &d, &d)?);
                            }
                        }
                    }
                }
            }
            (None, _) => {
                let exchange = coupling == realtime::Kernel::Adiabatic;
                let eri = integrals.eri()?;
                let reserve = product(&[eri.m(), eri.m(), 8, 4])?;
                let _memory = ctx.reserve(reserve)?;
                response.factors = Some(Factors::new(&eri, &response.orbitals, o, exchange)?);
                response.factor_coulomb = true;
                response.exchange = if exchange { 1. } else { 0. };
            }
            _ => return Err(invalid("a Kohn-Sham reference returned no grid fields")),
        }
        Ok(response)
    }
    pub fn dimension(&self) -> usize {
        self.o * self.v
    }
    pub fn occupied(&self) -> usize {
        self.o
    }
    pub fn virtual_orbitals(&self) -> usize {
        self.v
    }
    /// Canonical orbitals of the reference in the orthonormal frame (columns, ascending energy).
    pub fn orbitals(&self) -> &DMatrix<f64> {
        &self.orbitals
    }
    pub fn orbital_energies(&self) -> &[f64] {
        &self.energies
    }
    /// `e_a - e_i`, index `i * v + a`.
    pub fn delta(&self) -> &[f64] {
        &self.delta
    }
    pub fn spin(&self) -> Spin {
        self.spin
    }
    /// The trial vector `y` (index `i * v + a`) as an occupied x virtual matrix.
    pub fn matrix(&self, y: &[f64]) -> DMatrix<f64> {
        DMatrix::from_row_slice(self.o, self.v, y)
    }
    fn flat(&self, k: &DMatrix<f64>) -> Vec<f64> {
        (0..self.o)
            .flat_map(|i| (0..self.v).map(move |a| (i, a)))
            .map(|(i, a)| k[(i, a)])
            .collect()
    }
    /// `<i| F1[dD_sym(y)] |a>` of every column: `(A + B) y - (e_a - e_i) y`.
    pub fn symmetric_kernel(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        let count = block.ncols();
        let mut out = DMatrix::zeros(self.dimension(), count);
        if block.nrows() != self.dimension() {
            return Err(invalid(
                "a trial block does not match the response dimension",
            ));
        }
        let singlet = self.spin == Spin::Singlet;
        let ys: Vec<DMatrix<f64>> = (0..count)
            .map(|c| self.matrix(block.column(c).as_slice()))
            .collect();
        let mut kernels: Vec<DMatrix<f64>> = vec![DMatrix::zeros(self.o, self.v); count];
        if self.samples.is_some() {
            let grid = GridLane::columns(
                self.integrals,
                self.poisson,
                &self.kernels(),
                count,
                |lane, c| self.grid_kernel(&ys[c], lane),
            )?;
            for (k, g) in kernels.iter_mut().zip(grid) {
                *k += g;
            }
        }
        for (k, y) in kernels.iter_mut().zip(&ys) {
            if singlet {
                for (w, b) in &self.pairs {
                    *k += b * (4. * w * b.dot(y));
                }
            }
            if let Some(factors) = &self.factors {
                if singlet && self.factor_coulomb {
                    *k += factors.coulomb(y) * 4.;
                }
                if self.exchange != 0. {
                    *k -= factors.exchange(y, 1.) * self.exchange;
                }
            }
            if let Some(hubbard) = &self.hubbard {
                let ctx = &self.integrals.context;
                *k += &hubbard.apply(ctx, self.hubbard_mode(), std::slice::from_ref(y), false)?[0];
            }
            if let Some(kernels) = &self.polarization {
                // dD_up = dD, dD_dn = -dD about D_up = D_dn = D; the polarization's first
                // derivative vanishes there, its second does not.
                let c = &self.orbitals;
                let (co, cv) = (c.columns(0, self.o), c.columns(self.o, self.v));
                let change = co * y * cv.transpose();
                let change = &change + change.transpose();
                let [up, _] = kernels.apply(&change, &(-&change))?;
                *k -= co.transpose() * up * cv * self.exchange;
            }
        }
        let pairs = self.o * self.v;
        if self.samples.is_some() && self.meta.is_none() {
            self.products
                .add(count * 2 * pairs * self.integrals.grid.index.points());
        }
        if singlet {
            self.products.add(count * 2 * pairs * self.pairs.len());
        }
        if let Some(factors) = &self.factors {
            let factor_count = factors.weights.len();
            if singlet && self.factor_coulomb {
                self.products.add(count * 2 * pairs * factor_count);
            }
            if self.exchange != 0. {
                self.products
                    .add(count * exchange_products(factor_count, pairs, self.o, self.v));
            }
        }
        for (c, k) in kernels.iter().enumerate() {
            out.set_column(c, &nalgebra::DVector::from_vec(self.flat(k)));
        }
        Ok(out)
    }
    /// `<i| F1[dD_anti(y)] |a>` of every column: `(A - B) y - (e_a - e_i) y`.
    pub fn antisymmetric_kernel(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        let mut out = DMatrix::zeros(self.dimension(), block.ncols());
        if block.nrows() != self.dimension() {
            return Err(invalid(
                "a trial block does not match the response dimension",
            ));
        }
        if let (Some(factors), true) = (&self.factors, self.exchange != 0.) {
            for c in 0..block.ncols() {
                let y = self.matrix(block.column(c).as_slice());
                let k = factors.exchange(&y, -1.) * -self.exchange;
                out.set_column(c, &nalgebra::DVector::from_vec(self.flat(&k)));
            }
            self.products.add(
                block.ncols()
                    * exchange_products(factors.weights.len(), self.o * self.v, self.o, self.v),
            );
        }
        if let Some(hubbard) = &self.hubbard {
            for c in 0..block.ncols() {
                let y = self.matrix(block.column(c).as_slice());
                let k = hubbard.apply(&self.integrals.context, self.hubbard_mode(), &[y], true)?;
                let column = nalgebra::DVector::from_vec(self.flat(&k[0]));
                let total = out.column(c) + column;
                out.set_column(c, &total);
            }
        }
        // The current-density term of tau~ (same spin only, so the singlet and the triplet carry
        // the same one).
        if let (Some((_, gradients, weights)), Some(samples)) = (&self.meta, &self.samples) {
            let n = self.integrals.grid.index.points();
            for c in 0..block.ncols() {
                let y = self.matrix(block.column(c).as_slice());
                let k = super::meta::current_elements(
                    super::meta::MetaBasis {
                        samples: samples.as_slice(),
                        gradients: gradients.as_slice(),
                        n,
                        m: self.o + self.v,
                    },
                    self.o,
                    &y,
                    &weights.as_slice()[..n],
                    self.integrals.grid.index.dv(),
                )?;
                let column = nalgebra::DVector::from_vec(self.flat(&k));
                let total = out.column(c) + column;
                out.set_column(c, &total);
            }
        }
        Ok(out)
    }
    fn hubbard_mode(&self) -> super::hubbard::Mode {
        if self.spin == Spin::Singlet {
            super::hubbard::Mode::Singlet
        } else {
            super::hubbard::Mode::Triplet
        }
    }
    /// `(A + B) block`.
    pub fn sum(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        Ok(super::with_gaps(
            &self.delta,
            block,
            self.symmetric_kernel(block)?,
        ))
    }
    /// `(A - B) block`.
    pub fn difference(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        Ok(super::with_gaps(
            &self.delta,
            block,
            self.antisymmetric_kernel(block)?,
        ))
    }
    /// `A block` (the Tamm-Dancoff operator).
    pub fn resonant(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        let symmetric = self.symmetric_kernel(block)?;
        let antisymmetric = self.antisymmetric_kernel(block)?;
        Ok(super::with_gaps(
            &self.delta,
            block,
            (symmetric + antisymmetric) * 0.5,
        ))
    }
    /// The kernel terms of the shared grid pipeline (`super::lane`).
    fn kernels(&self) -> Kernels<'_> {
        Kernels {
            xc: self.xc.as_ref(),
            meta: self.meta.as_ref().map(|(kernel, _, _)| kernel),
            nonlocal: self.nonlocal.as_ref(),
        }
    }
    /// The sign of the second spin's change: equal (singlet) or opposite (triplet).
    fn sign(&self) -> f64 {
        if self.spin == Spin::Singlet {
            1.
        } else {
            -1.
        }
    }
    /// The grid part of the kernel of one trial matrix: Hartree and XC, the shared pipeline on
    /// the spin changes `(d, +-d)`.
    fn grid_kernel(&self, y: &DMatrix<f64>, lane: &mut GridLane) -> Result<DMatrix<f64>> {
        if self.meta.is_some() {
            return self.meta_grid_kernel(y, lane);
        }
        let n = self.integrals.grid.index.points();
        let sign = self.sign();
        let (up, down) = lane.densities.as_mut_slice().split_at_mut(n);
        self.density(y, up)?;
        for (d, u) in down.iter_mut().zip(up.iter()) {
            *d = sign * u;
        }
        lane.potential(self.integrals, &self.kernels())?;
        self.elements(&lane.potentials.as_slice()[..n])
    }
    /// The grid part of the kernel of one trial matrix for r2SCAN: Hartree and the meta-GGA
    /// kernel of the density, gradient and kinetic-density changes (`super::meta`).
    fn meta_grid_kernel(&self, y: &DMatrix<f64>, lane: &mut GridLane) -> Result<DMatrix<f64>> {
        let grid = &self.integrals.grid;
        let n = grid.index.points();
        let m = self.o + self.v;
        let (_, gradients, _) = self
            .meta
            .as_ref()
            .ok_or_else(|| invalid("this response has no meta-GGA kernel"))?;
        let samples = self
            .samples
            .as_ref()
            .ok_or_else(|| invalid("this response has no orbital samples"))?;
        {
            let [d_gradient, d_tau, _, _] = lane
                .meta
                .as_mut()
                .ok_or_else(|| invalid("a meta-GGA lane has no work arrays"))?;
            // One spin's changes; the other spin's are equal (singlet) or opposite (triplet).
            let (up, down) = lane.densities.as_mut_slice().split_at_mut(n);
            super::meta::changes(
                super::meta::MetaBasis {
                    samples: samples.as_slice(),
                    gradients: gradients.as_slice(),
                    n,
                    m,
                },
                self.o,
                y,
                up,
                &mut d_gradient.as_mut_slice()[..3 * n],
                &mut d_tau.as_mut_slice()[..n],
            )?;
            let sign = self.sign();
            for (d, u) in down.iter_mut().zip(up.iter()) {
                *d = sign * u;
            }
            let g = d_gradient.as_mut_slice();
            for k in 0..3 * n {
                g[3 * n + k] = sign * g[k];
            }
            let t = d_tau.as_mut_slice();
            for k in 0..n {
                t[n + k] = sign * t[k];
            }
        }
        lane.potential(self.integrals, &self.kernels())?;
        let [_, _, tau_out, flux] = lane
            .meta
            .as_ref()
            .ok_or_else(|| invalid("a meta-GGA lane has no work arrays"))?;
        super::meta::elements(
            super::meta::MetaBasis {
                samples: samples.as_slice(),
                gradients: gradients.as_slice(),
                n,
                m,
            },
            self.o,
            &lane.potentials.as_slice()[..n],
            &tau_out.as_slice()[..n],
            &flux.as_slice()[..3 * n],
            grid.index.dv(),
        )
    }
    /// `dn(r) = 2 sum_ia y_ia phi_i(r) phi_a(r)`, the density change of one spin.
    pub(super) fn density(&self, y: &DMatrix<f64>, out: &mut [f64]) -> Result<()> {
        let samples = self
            .samples
            .as_ref()
            .ok_or_else(|| invalid("this response has no orbital samples"))?
            .as_slice();
        pair_density(
            samples,
            self.integrals.grid.index.points(),
            self.o,
            self.v,
            y,
            out,
        )
    }
    /// `<i| w |a> = dv sum_r phi_i(r) w(r) phi_a(r)` of a local potential `w`.
    fn elements(&self, potential: &[f64]) -> Result<DMatrix<f64>> {
        let samples = self
            .samples
            .as_ref()
            .ok_or_else(|| invalid("this response has no orbital samples"))?
            .as_slice();
        let grid = &self.integrals.grid.index;
        local_elements(samples, grid.points(), self.o, self.v, potential, grid.dv())
    }
}

impl super::Operator for Response<'_> {
    fn dimension(&self) -> usize {
        Response::dimension(self)
    }
    fn delta(&self) -> &[f64] {
        Response::delta(self)
    }
    fn sum(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        Response::sum(self, block)
    }
    fn difference(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        Response::difference(self, block)
    }
    fn resonant(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        Response::resonant(self, block)
    }
    fn spin(&self) -> Spin {
        self.spin
    }
    fn frames(&self) -> Vec<super::blocks::Frame<'_>> {
        vec![super::blocks::Frame {
            orbitals: &self.orbitals,
            occupied: self.o,
            empty: self.v,
        }]
    }
    fn products(&self) -> u64 {
        self.products.get()
    }
}

impl<'a> super::Restrict for Response<'a> {
    type On<'s>
        = RestrictedResponse<'s, 'a>
    where
        Self: 's;
    fn restrict<'s>(&'s self, members: &[usize]) -> Result<Self::On<'s>> {
        let refuse = |term: &str| {
            Err(mandacaru_math::Error::Unsupported(format!(
                "the response operator has a {term} term with no pair-restricted form, so it \
                 cannot be solved by irrep"
            )))
        };
        if self.meta.is_some() {
            return refuse("meta-GGA");
        }
        if self.hubbard.is_some() {
            return refuse("+U");
        }
        if self.polarization.is_some() {
            return refuse("spin-polarization of a screened hybrid");
        }
        if members.iter().any(|&t| t >= self.dimension()) {
            return Err(invalid("an irrep block names a transition out of range"));
        }
        Ok(RestrictedResponse {
            parent: self,
            delta: members.iter().map(|&t| self.delta[t]).collect(),
            selection: Selection::new(self.o, self.v, members.iter().copied()),
        })
    }
}

/// The closed-shell response operator over the orbital pairs of one irrep's block: the same
/// kernel as [`Response`], each pass over only the block's pairs (`super::restricted`), on vectors
/// of the block's length.
pub struct RestrictedResponse<'s, 'a> {
    parent: &'s Response<'a>,
    delta: Vec<f64>,
    selection: Selection,
}

impl Response<'_> {
    /// The grid part of the kernel of one trial vector over the pairs of `selection` (`y` at
    /// those pairs): Hartree and XC, the shared pipeline on the spin changes `(d, +-d)`.
    fn grid_kernel_on(
        &self,
        selection: &Selection,
        y: &[f64],
        lane: &mut GridLane,
    ) -> Result<Vec<f64>> {
        let samples = self
            .samples
            .as_ref()
            .ok_or_else(|| invalid("this response has no orbital samples"))?
            .as_slice();
        let grid = &self.integrals.grid.index;
        let n = grid.points();
        let sign = self.sign();
        let (up, down) = lane.densities.as_mut_slice().split_at_mut(n);
        pair_density_on(samples, n, self.o, selection, y, up)?;
        for (d, u) in down.iter_mut().zip(up.iter()) {
            *d = sign * u;
        }
        lane.potential(self.integrals, &self.kernels())?;
        local_elements_on(
            samples,
            n,
            self.o,
            selection,
            &lane.potentials.as_slice()[..n],
            grid.dv(),
        )
    }
}

impl RestrictedResponse<'_, '_> {
    /// `<i| F1[dD_sym(y)] |a>` at the pairs of the block, of every column.
    fn symmetric_kernel(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        let (p, selection) = (self.parent, &self.selection);
        let size = self.delta.len();
        if block.nrows() != size {
            return Err(invalid(
                "a trial block does not match the irrep's dimension",
            ));
        }
        let count = block.ncols();
        let singlet = p.spin == Spin::Singlet;
        let ys = columns(block);
        let mut kernels: Vec<Vec<f64>> = vec![vec![0.; size]; count];
        if p.samples.is_some() {
            let grid =
                GridLane::columns(p.integrals, p.poisson, &p.kernels(), count, |lane, c| {
                    p.grid_kernel_on(selection, ys[c], lane)
                })?;
            for (k, g) in kernels.iter_mut().zip(grid) {
                for (x, y) in k.iter_mut().zip(g) {
                    *x += y;
                }
            }
            p.products
                .add(count * 2 * size * p.integrals.grid.index.points());
        }
        for (k, &y) in kernels.iter_mut().zip(&ys) {
            if singlet {
                for (w, b) in &p.pairs {
                    let moment = contract(b, selection, y);
                    spread(b, selection, 4. * w * moment, k);
                }
            }
            if let Some(factors) = &p.factors {
                if singlet && p.factor_coulomb {
                    for (l, &w) in factors.ov.iter().zip(&factors.weights) {
                        spread(l, selection, 4. * w * contract(l, selection, y), k);
                    }
                }
                if p.exchange != 0. {
                    for (x, e) in k.iter_mut().zip(factors.exchange_on(selection, y, 1.)) {
                        *x -= e * p.exchange;
                    }
                }
            }
        }
        if singlet {
            p.products.add(count * 2 * size * p.pairs.len());
        }
        if let Some(factors) = &p.factors {
            let factor_count = factors.weights.len();
            if singlet && p.factor_coulomb {
                p.products.add(count * 2 * size * factor_count);
            }
            if p.exchange != 0. {
                p.products.add(
                    count
                        * exchange_products(
                            factor_count,
                            size,
                            selection.rows.len(),
                            selection.cols.len(),
                        ),
                );
            }
        }
        Ok(DMatrix::from_fn(size, count, |r, c| kernels[c][r]))
    }
    /// `<i| F1[dD_anti(y)] |a>` at the pairs of the block, of every column (the exchange).
    fn antisymmetric_kernel(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        let (p, selection) = (self.parent, &self.selection);
        let size = self.delta.len();
        if block.nrows() != size {
            return Err(invalid(
                "a trial block does not match the irrep's dimension",
            ));
        }
        let mut out = DMatrix::zeros(size, block.ncols());
        if let (Some(factors), true) = (&p.factors, p.exchange != 0.) {
            for (c, y) in columns(block).into_iter().enumerate() {
                let k = factors.exchange_on(selection, y, -1.);
                for (r, e) in k.into_iter().enumerate() {
                    out[(r, c)] = e * -p.exchange;
                }
            }
            p.products.add(
                block.ncols()
                    * exchange_products(
                        factors.weights.len(),
                        size,
                        selection.rows.len(),
                        selection.cols.len(),
                    ),
            );
        }
        Ok(out)
    }
}

impl super::Operator for RestrictedResponse<'_, '_> {
    fn dimension(&self) -> usize {
        self.delta.len()
    }
    fn delta(&self) -> &[f64] {
        &self.delta
    }
    fn sum(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        Ok(super::with_gaps(
            &self.delta,
            block,
            self.symmetric_kernel(block)?,
        ))
    }
    fn difference(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        Ok(super::with_gaps(
            &self.delta,
            block,
            self.antisymmetric_kernel(block)?,
        ))
    }
    fn resonant(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        let symmetric = self.symmetric_kernel(block)?;
        let antisymmetric = self.antisymmetric_kernel(block)?;
        Ok(super::with_gaps(
            &self.delta,
            block,
            (symmetric + antisymmetric) * 0.5,
        ))
    }
    fn spin(&self) -> Spin {
        self.parent.spin
    }
}

/// `dn(r) = 2 sum_ia y_ia phi_i(r) phi_a(r)` of one spin, from the orbital samples
/// `[orbital][point]` of `n` points (occupied first).
pub(super) fn pair_density(
    samples: &[f64],
    n: usize,
    o: usize,
    v: usize,
    y: &DMatrix<f64>,
    out: &mut [f64],
) -> Result<()> {
    if out.len() != n || y.shape() != (o, v) {
        return Err(invalid("a transition density does not match the grid"));
    }
    let yt = y.transpose();
    for start in (0..n).step_by(BLOCK) {
        let count = BLOCK.min(n - start);
        let po = view(samples, start, count, o, n);
        let pv = view(samples, o * n + start, count, v, n);
        let t = pv * &yt;
        for i in 0..count {
            out[start + i] = 2. * (0..o).map(|j| po[(i, j)] * t[(i, j)]).sum::<f64>();
        }
    }
    Ok(())
}

/// `<i| w |a> = dv sum_r phi_i(r) w(r) phi_a(r)` of a local potential `w`, from the orbital
/// samples `[orbital][point]` of `n` points (occupied first).
pub(super) fn local_elements(
    samples: &[f64],
    n: usize,
    o: usize,
    v: usize,
    potential: &[f64],
    dv: f64,
) -> Result<DMatrix<f64>> {
    let mut out = DMatrix::zeros(o, v);
    for start in (0..n).step_by(BLOCK) {
        let count = BLOCK.min(n - start);
        let po = view(samples, start, count, o, n);
        let pv = view(samples, o * n + start, count, v, n);
        let weighted = DMatrix::from_fn(count, v, |i, a| pv[(i, a)] * potential[start + i]);
        out += po.transpose() * weighted;
    }
    Ok(out * dv)
}

pub(super) fn view(
    samples: &[f64],
    offset: usize,
    rows: usize,
    columns: usize,
    leading: usize,
) -> DMatrixView<'_, f64> {
    DMatrixView::from_slice_with_strides_generic(
        &samples[offset..],
        Dyn(rows),
        Dyn(columns),
        Const::<1>,
        Dyn(leading),
    )
}

/// The canonical orbitals on the grid, `[orbital][point]`.
pub(super) fn mo_samples(
    integrals: &MolecularIntegrals,
    orbitals: &DMatrix<f64>,
) -> Result<Buffer<f64>> {
    let ctx = &integrals.context;
    let m = integrals.m();
    let n = integrals.grid.index.points();
    let mut out = ctx.allocate::<f64>(product(&[n, m])?)?;
    let mut blocks = SampleBlocks::new(ctx, &integrals.orthonormal_samples, m, n)?;
    let stride = blocks.stride();
    for start in (0..n).step_by(stride) {
        let count = blocks.load(start)?;
        let samples = DMatrixView::from_slice_with_strides_generic(
            blocks.values(),
            Dyn(count),
            Dyn(m),
            Const::<1>,
            Dyn(stride),
        );
        let mo = samples * orbitals;
        for j in 0..m {
            for i in 0..count {
                out.as_mut_slice()[j * n + start + i] = mo[(i, j)];
            }
        }
    }
    Ok(out)
}
