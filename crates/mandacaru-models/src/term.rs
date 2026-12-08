//! Two-stage energy terms: one interface for the pieces of a mean-field energy,
//! whatever the system (a molecule on its grid, a crystal on its k-mesh) and the spin
//! representation.
//!
//! A term works in two stages, so a system can share one pass over its grid among all of them:
//!
//! 1. [`EnergyTerm::fields`] puts what the term contributes on the grid (a potential, a kinetic
//!    potential, a flux) into the system's field sink;
//! 2. [`EnergyTerm::matrices`] adds the term's energy to its [`EnergySlot`] and its matrices to
//!    their [`MatrixSlot`]s, after the system has projected the shared fields once.
//!
//! The slots fix the order of every sum: the driver adds the energies and the matrices of each
//! channel slot by slot and, within a slot, in the order the terms added them, so the totals do
//! not depend on which slot a term fills first, and a refactor of one term keeps the numbers of the
//! others bit for bit. Stage 1 does depend on the listing order: a term may complete a field that
//! an earlier one has read (the partial core added to the densities after the Hartree charge).
use mandacaru_math::Result;
use std::ops::{Add, AddAssign};

/// A system the terms act on: its state (the density matrices), its grid fields and the matrices
/// of its channels.
pub trait System {
    /// The real type its energies are held and summed in (`f64` or `f32`).
    type Real: Copy + Default + Add<Output = Self::Real>;
    type State: ?Sized;
    type Fields;
    type Matrix: Clone + for<'a> AddAssign<&'a Self::Matrix>;
    /// The order the slots of a channel are added in (each system keeps the order of the sum it
    /// had, so its matrices are what they were bit for bit).
    const MATRIX_ORDER: &'static [MatrixSlot] = &[
        MatrixSlot::OneBody,
        MatrixSlot::Local,
        MatrixSlot::Kinetic,
        MatrixSlot::Augmentation,
        MatrixSlot::Hubbard,
        MatrixSlot::SpinOrbit,
        MatrixSlot::Exchange,
    ];
}

/// The energy slots, in the order they are summed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum EnergySlot {
    OneBody,
    Hartree,
    Xc,
    ExactExchange,
    Constant,
    /// Added after the others, only where present (`+U`).
    Hubbard,
}

const ENERGY_SLOTS: usize = 6;

/// The matrix slots of a channel; [`System::MATRIX_ORDER`] says the order they are added in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MatrixSlot {
    OneBody,
    /// The single projection of the shared local fields.
    Local,
    /// A meta-GGA's kinetic potential, where it is projected apart from the local fields.
    Kinetic,
    /// The projector-space operators (the PAW pairs, a crystal's compensation moments).
    Augmentation,
    Hubbard,
    SpinOrbit,
    Exchange,
}

const MATRIX_SLOTS: usize = 7;

/// The energies of the terms, by slot.
#[derive(Clone, Debug)]
pub struct Energies<T = f64> {
    values: [Option<T>; ENERGY_SLOTS],
}

impl<T> Default for Energies<T> {
    fn default() -> Self {
        Self {
            values: std::array::from_fn(|_| None),
        }
    }
}

impl<T: Copy + Default + Add<Output = T>> Energies<T> {
    /// Adds `value` to `slot` (a slot several terms share sums in the order they add).
    pub fn add(&mut self, slot: EnergySlot, value: T) {
        let entry = &mut self.values[slot as usize];
        *entry = Some(entry.map_or(value, |v| v + value));
    }
    pub fn get(&self, slot: EnergySlot) -> Option<T> {
        self.values[slot as usize]
    }
    /// Replaces the value of `slot` (a frozen term: the real-time kernels that hold a piece of
    /// the energy at its ground-state expansion).
    pub fn set(&mut self, slot: EnergySlot, value: T) {
        self.values[slot as usize] = Some(value);
    }
    /// The total: the slots before [`EnergySlot::Hubbard`] summed in order (an empty slot is
    /// zero), then the `+U` slot where present.
    pub fn total(&self) -> T {
        let mut total = self.values[0].unwrap_or_default();
        for slot in 1..EnergySlot::Hubbard as usize {
            total = total + self.values[slot].unwrap_or_default();
        }
        if let Some(u) = self.values[EnergySlot::Hubbard as usize] {
            total = total + u;
        }
        total
    }
}

/// The matrices of each channel, by slot, each slot a list in the order the terms added them.
#[derive(Clone, Debug)]
pub struct Matrices<M> {
    channels: Vec<[Vec<M>; MATRIX_SLOTS]>,
    order: &'static [MatrixSlot],
}

impl<M: Clone + for<'a> AddAssign<&'a M>> Matrices<M> {
    /// The matrices of `channels` channels of the system `S`, summed in its slot order.
    pub fn new<S: System<Matrix = M> + ?Sized>(channels: usize) -> Self {
        Self {
            channels: (0..channels)
                .map(|_| std::array::from_fn(|_| vec![]))
                .collect(),
            order: S::MATRIX_ORDER,
        }
    }
    pub fn channels(&self) -> usize {
        self.channels.len()
    }
    /// Adds `matrix` to `slot` of `channel` (a matrix the term subtracts is added negated:
    /// `x - y` and `x + (-y)` are the same number).
    pub fn add(&mut self, channel: usize, slot: MatrixSlot, matrix: M) {
        self.channels[channel][slot as usize].push(matrix);
    }
    /// The channel's matrix: its contributions added one by one, slot by slot in the system's
    /// order. `None` for a channel without any.
    pub fn sum(&self, channel: usize) -> Option<M> {
        let mut out: Option<M> = None;
        for &slot in self.order {
            for matrix in &self.channels[channel][slot as usize] {
                match out.as_mut() {
                    Some(total) => *total += matrix,
                    None => out = Some(matrix.clone()),
                }
            }
        }
        out
    }
}

/// One piece of the energy (module docs).
pub trait EnergyTerm<S: System> {
    /// The term's grid fields (stage 1). The default has none.
    fn fields(&self, _system: &S, _state: &S::State, _fields: &mut S::Fields) -> Result<()> {
        Ok(())
    }
    /// The term's energy and matrices (stage 2), after the shared fields are projected.
    fn matrices(
        &self,
        system: &S,
        state: &S::State,
        fields: &S::Fields,
        energies: &mut Energies<S::Real>,
        matrices: &mut Matrices<S::Matrix>,
    ) -> Result<()>;
}

/// The derivative hooks of a term: what it adds to `dE/dR` and `dE/d eps` beyond
/// the one implicit (Pulay) pass its system shares, read from the frozen output state, as named
/// pieces. The defaults have none.
pub trait DerivativeTerm<S: Differentiable>: EnergyTerm<S> {
    fn nuclear(
        &self,
        _system: &S,
        _frozen: &S::Frozen,
        _pieces: &mut Pieces<Vec<f64>>,
    ) -> Result<()> {
        Ok(())
    }
    fn strain(
        &self,
        _system: &S,
        _frozen: &S::Frozen,
        _pieces: &mut Pieces<[[f64; 3]; 3]>,
    ) -> Result<()> {
        Ok(())
    }
}

/// A system whose terms differentiate their energy: the frozen output state the
/// derivative hooks read (the converged densities, the shared implicit pass, the setup's
/// one-center pieces).
pub trait Differentiable: System {
    type Frozen;
}

/// The pieces a system computes once for all its terms (the implicit pass, a setup's one-center
/// contributions, an electrostatic contraction), in the order computed: each term claims its own.
#[derive(Default)]
pub struct Claims {
    pub nuclear: std::cell::RefCell<Vec<(&'static str, Vec<f64>)>>,
    pub strain: std::cell::RefCell<Vec<(&'static str, [[f64; 3]; 3])>>,
}

/// A term of the energy that owns the shared pieces it names: an entry ending in `/` owns every
/// piece under that prefix, any other entry the one piece of exactly that name.
pub struct Owner {
    pub prefixes: &'static [&'static str],
}

impl Owner {
    fn owns(&self, name: &str) -> bool {
        self.prefixes.iter().any(|p| {
            if p.ends_with('/') {
                name.starts_with(p)
            } else {
                name == *p
            }
        })
    }
    fn claim<T>(
        &self,
        shared: &std::cell::RefCell<Vec<(&'static str, T)>>,
        pieces: &mut Pieces<T>,
    ) -> Result<()> {
        let mut shared = shared.borrow_mut();
        let mut kept = Vec::with_capacity(shared.len());
        for (name, value) in shared.drain(..) {
            if self.owns(name) {
                pieces.push(name, value)?;
            } else {
                kept.push((name, value));
            }
        }
        *shared = kept;
        Ok(())
    }
}

impl<S: Differentiable<Frozen = Claims>> EnergyTerm<S> for Owner {
    fn matrices(
        &self,
        _system: &S,
        _state: &S::State,
        _fields: &S::Fields,
        _energies: &mut Energies<S::Real>,
        _matrices: &mut Matrices<S::Matrix>,
    ) -> Result<()> {
        Ok(())
    }
}

impl<S: Differentiable<Frozen = Claims>> DerivativeTerm<S> for Owner {
    fn nuclear(&self, _system: &S, frozen: &Claims, pieces: &mut Pieces<Vec<f64>>) -> Result<()> {
        self.claim(&frozen.nuclear, pieces)
    }
    fn strain(
        &self,
        _system: &S,
        frozen: &Claims,
        pieces: &mut Pieces<[[f64; 3]; 3]>,
    ) -> Result<()> {
        self.claim(&frozen.strain, pieces)
    }
}

/// The derivative of `system`, term by term: every term's hooks in order, every shared piece
/// Named nuclear gradient pieces `(term_name, gradient_vector)`.
pub type NuclearPieces = Vec<(&'static str, Vec<f64>)>;
/// Named strain derivative pieces `(term_name, 3x3 stress tensor)`.
pub type StrainPieces = Vec<(&'static str, [[f64; 3]; 3])>;

/// claimed by its term (one no term claims raises, naming it).
pub fn derivative<S: Differentiable<Frozen = Claims>>(
    system: &S,
    claims: Claims,
    terms: &[&dyn DerivativeTerm<S>],
) -> Result<(NuclearPieces, StrainPieces)> {
    let (mut nuclear, mut strain) = (Pieces::new(), Pieces::new());
    for term in terms {
        term.nuclear(system, &claims, &mut nuclear)?;
        term.strain(system, &claims, &mut strain)?;
    }
    let left = claims
        .nuclear
        .into_inner()
        .into_iter()
        .map(|(n, _)| n)
        .chain(claims.strain.into_inner().into_iter().map(|(n, _)| n))
        .next();
    if let Some(name) = left {
        return Err(mandacaru_math::Error::Invalid(format!(
            "the derivative piece {name} belongs to no term of the energy"
        )));
    }
    Ok((nuclear.into_vec(), strain.into_vec()))
}

/// Named derivative pieces in the order the terms emit them (the term loop's order fixes the
/// sum); a name appears once.
#[derive(Clone, Debug, Default)]
pub struct Pieces<T> {
    entries: Vec<(&'static str, T)>,
}

impl<T> Pieces<T> {
    pub fn new() -> Self {
        Self { entries: vec![] }
    }
    /// Adds the piece `name`; a name emitted twice is a defect of the term list.
    pub fn push(&mut self, name: &'static str, value: T) -> Result<()> {
        if self.entries.iter().any(|(n, _)| *n == name) {
            return Err(mandacaru_math::Error::Invalid(format!(
                "the derivative piece {name} is emitted twice"
            )));
        }
        self.entries.push((name, value));
        Ok(())
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn into_vec(self) -> Vec<(&'static str, T)> {
        self.entries
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scalar "matrix" for the sums.
    #[derive(Clone, Debug, PartialEq)]
    struct Scalar(f64);
    impl<'a> AddAssign<&'a Scalar> for Scalar {
        fn add_assign(&mut self, o: &'a Scalar) {
            self.0 += o.0;
        }
    }

    struct Scalars;
    impl System for Scalars {
        type Real = f64;
        type State = ();
        type Fields = ();
        type Matrix = Scalar;
    }

    #[test]
    fn the_sums_follow_the_slots_whatever_order_the_terms_add() {
        let mut a = Energies::default();
        a.add(EnergySlot::Xc, 0.1);
        a.add(EnergySlot::OneBody, 1e16);
        a.add(EnergySlot::Hartree, -1e16);
        a.add(EnergySlot::Hubbard, 0.3);
        // (((1e16 + -1e16) + 0.1) + 0 + 0) + 0.3, the slot order, not the order added.
        assert_eq!(a.total(), (1e16 + -1e16 + 0.1 + 0. + 0.) + 0.3);
        let mut m = Matrices::<Scalar>::new::<Scalars>(2);
        m.add(0, MatrixSlot::Exchange, Scalar(-0.5));
        m.add(0, MatrixSlot::OneBody, Scalar(1e16));
        m.add(0, MatrixSlot::Local, Scalar(-1e16));
        m.add(0, MatrixSlot::Exchange, Scalar(0.25));
        assert_eq!(m.sum(0), Some(Scalar(((1e16 + -1e16) + -0.5) + 0.25)));
        assert_eq!(m.sum(1), None);
    }

    impl Differentiable for Scalars {
        type Frozen = Claims;
    }

    fn claims(nuclear: &[&'static str], strain: &[&'static str]) -> Claims {
        Claims {
            nuclear: nuclear
                .iter()
                .map(|n| (*n, vec![1.]))
                .collect::<Vec<_>>()
                .into(),
            strain: strain
                .iter()
                .map(|n| (*n, [[1.; 3]; 3]))
                .collect::<Vec<_>>()
                .into(),
        }
    }

    #[test]
    fn every_shared_piece_goes_to_the_term_that_owns_it() {
        let (a, b) = (
            Owner { prefixes: &["a/"] },
            Owner {
                prefixes: &["b/", "c"],
            },
        );
        let terms: [&dyn DerivativeTerm<Scalars>; 2] = [&b, &a];
        let (nuclear, strain) = derivative(
            &Scalars,
            claims(&["a/x", "b/y", "c", "a/w"], &["c"]),
            &terms,
        )
        .unwrap();
        let names: Vec<_> = nuclear.iter().map(|(n, _)| *n).collect();
        // The term order, each term's pieces in the order computed.
        assert_eq!(names, ["b/y", "c", "a/x", "a/w"]);
        assert_eq!(strain.len(), 1);
        // A piece no term owns names itself (an exact name owns no longer one); a piece emitted
        // twice is a defect.
        let error = derivative(&Scalars, claims(&["a/x", "c_d"], &[]), &terms).unwrap_err();
        assert!(error.to_string().contains("c_d"), "{error}");
        let error = derivative(&Scalars, claims(&["a/x", "a/x"], &[]), &terms).unwrap_err();
        assert!(error.to_string().contains("twice"), "{error}");
    }
}
