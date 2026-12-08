use crate::{bit, invalid, phase, width, Operator, Scalar, Term};
use mandacaru_math::{product, Context, Error, Reservation, Result};
use num_complex::Complex;

/// Invertible binary occupation encoding; parity reduction fixes two symmetries.
#[derive(Debug)]
pub struct Encoding {
    pub mapping: String,
    pub modes: usize,
    pub particles: [usize; 2],
    rows: Vec<u64>,
    inverse: Vec<u64>,
}
impl Encoding {
    pub fn new(mapping: &str, modes: usize, particles: [usize; 2]) -> Result<Self> {
        width(modes)?;
        if modes == 0 || modes % 2 != 0 || particles.iter().any(|&p| p > modes / 2) {
            return Err(invalid(
                "spin-blocked encodings need a positive even mode count and valid particle counts",
            ));
        }
        Self::build(mapping, modes, particles)
    }
    /// An encoding of any positive mode count with no particle sector: Jordan-Wigner, parity or
    /// Bravyi-Kitaev as a plain binary change of occupation basis. The reduced parity encoding
    /// fixes two qubits by the particle numbers and is refused here.
    pub fn plain(mapping: &str, modes: usize) -> Result<Self> {
        width(modes)?;
        if modes == 0 {
            return Err(invalid("an encoding needs at least one mode"));
        }
        if mapping == "parity_reduced" {
            return Err(invalid("parity_reduced requires num_particles"));
        }
        Self::build(mapping, modes, [0, 0])
    }
    fn build(mapping: &str, modes: usize, particles: [usize; 2]) -> Result<Self> {
        let mut rows = vec![0; modes];
        for (i, row) in rows.iter_mut().enumerate() {
            match mapping {
                "jordan_wigner" => *row = bit(modes, i),
                "parity" | "parity_reduced" => {
                    for j in 0..=i {
                        *row |= bit(modes, j);
                    }
                }
                "bravyi_kitaev" => {
                    let start = (i + 1) - ((i + 1) & (i + 1).wrapping_neg());
                    for j in start..=i {
                        *row |= bit(modes, j);
                    }
                }
                _ => return Err(invalid("unsupported fermion mapping")),
            }
        }
        let mut left = rows.clone();
        let mut inverse: Vec<_> = (0..modes).map(|i| bit(modes, i)).collect();
        for j in 0..modes {
            let pivot = (j..modes)
                .find(|&i| left[i] & bit(modes, j) != 0)
                .ok_or_else(|| invalid("singular encoding"))?;
            left.swap(j, pivot);
            inverse.swap(j, pivot);
            for i in 0..modes {
                if i != j && left[i] & bit(modes, j) != 0 {
                    left[i] ^= left[j];
                    inverse[i] ^= inverse[j];
                }
            }
        }
        Ok(Self {
            mapping: mapping.into(),
            modes,
            particles,
            rows,
            inverse,
        })
    }
    pub fn n_qubits(&self) -> usize {
        self.modes
            - if self.mapping == "parity_reduced" {
                2
            } else {
                0
            }
    }
    /// The register width of `modes` spin-orbitals under `mapping`: the modes, two fewer for the
    /// reduced parity encoding, which fixes two qubits by the particle numbers.
    pub fn register_qubits(mapping: &str, modes: usize) -> Result<usize> {
        match mapping {
            "jordan_wigner" | "parity" | "bravyi_kitaev" => Ok(modes),
            "parity_reduced" if modes >= 2 => Ok(modes - 2),
            "parity_reduced" => Err(invalid("parity_reduced needs at least two spin-orbitals")),
            other => Err(invalid(&format!(
                "unknown mapping {other:?}; use jordan_wigner, parity, parity_reduced or bravyi_kitaev"
            ))),
        }
    }
    fn transform(&self, bits: u64, rows: &[u64]) -> u64 {
        rows.iter().enumerate().fold(0, |out, (i, row)| {
            out | (((bits & row).count_ones() as u64 % 2) * bit(self.modes, i))
        })
    }
    fn reduce_bits(&self, bits: u64) -> u64 {
        if self.mapping != "parity_reduced" {
            return bits;
        }
        (0..self.modes)
            .filter(|&j| j != self.modes / 2 - 1 && j != self.modes - 1)
            .fold(0, |out, j| {
                (out << 1) | u64::from(bits & bit(self.modes, j) != 0)
            })
    }
    pub fn encode(&self, occupations: u64) -> u64 {
        self.reduce_bits(self.transform(occupations, &self.rows))
    }
    pub fn decode(&self, encoded: u64) -> u64 {
        let mut full = 0;
        let mut cursor = self.n_qubits();
        for j in 0..self.modes {
            let occupied = if self.mapping == "parity_reduced" && j == self.modes / 2 - 1 {
                self.particles[0] % 2 != 0
            } else if self.mapping == "parity_reduced" && j == self.modes - 1 {
                (self.particles[0] + self.particles[1]) % 2 != 0
            } else {
                cursor -= 1;
                encoded & (1 << cursor) != 0
            };
            if occupied {
                full |= bit(self.modes, j);
            }
        }
        self.transform(full, &self.inverse)
    }
    /// The alpha and beta particle-number operators on this encoding's register. A Hamiltonian
    /// or a pool generator that commutes with both preserves every particle sector, which is the
    /// algebraic form of `Basis::check_invariant` and needs no basis.
    pub fn number_operators<T: Scalar>(&self, ctx: &Context) -> Result<[Operator<T>; 2]> {
        let m = self.modes / 2;
        let monomials = self.monomials::<T>(ctx)?;
        let spin = |modes: std::ops::Range<usize>| -> Result<Operator<T>> {
            let mut total = Operator::<T>::from_masks(ctx, self.n_qubits(), vec![])?;
            for j in modes {
                total = total.add(
                    ctx,
                    &monomials.product(ctx, &[(j, true), (j, false)])?,
                    Complex::new(T::ONE, T::ZERO),
                )?;
            }
            Ok(total)
        };
        Ok([spin(0..m)?, spin(m..2 * m)?])
    }
    /// The Z-type masks (qubit `j` at `bit(n_qubits, j)`, the bit order of the Z2 generators of a
    /// tapering) whose parity on an encoded ket is the parity of the alpha number, of the beta
    /// number and of the total number, in that order. The encoding is linear over GF(2), so the
    /// mask of a spin block is read off `decode` one qubit at a time. A parity that the register
    /// fixes by construction (the reduced parity encoding removes two qubits for them) is a
    /// constant, not an operator: its mask is zero.
    pub fn number_parities(&self) -> [u64; 3] {
        let n = self.n_qubits();
        let m = self.modes / 2;
        let alpha_modes: u64 = (0..m).fold(0, |out, i| out | bit(self.modes, i));
        let beta_modes: u64 = (m..self.modes).fold(0, |out, i| out | bit(self.modes, i));
        let base = self.decode(0);
        let mask = |modes: u64| -> u64 {
            (0..n).fold(0, |out, j| {
                let column = self.decode(bit(n, j)) ^ base;
                if (column & modes).count_ones() % 2 == 1 {
                    out | bit(n, j)
                } else {
                    out
                }
            })
        };
        let (alpha, beta) = (mask(alpha_modes), mask(beta_modes));
        [alpha, beta, alpha ^ beta]
    }
    pub fn reference(&self) -> u64 {
        let m = self.modes / 2;
        self.encode(
            (0..self.particles[0])
                .chain(m..m + self.particles[1])
                .fold(0, |out, j| out | bit(self.modes, j)),
        )
    }
    pub fn map_operator<T: Scalar>(&self, ctx: &Context, op: &Operator<T>) -> Result<Operator<T>> {
        if op.n != self.modes {
            return Err(invalid("encoding mode mismatch"));
        }
        let _temporary = ctx.reserve(product(&[op.terms.len(), 32])?)?;
        let mut terms = Vec::new();
        for t in &op.terms {
            terms.push(self.map_term(t)?);
        }
        Operator::from_masks(ctx, self.n_qubits(), terms)
    }
    /// One Pauli string of an operator on the modes, on the encoding's register.
    fn map_term<T: Scalar>(&self, t: &Term<T>) -> Result<Term<T>> {
        let x = self.transform(t.x, &self.rows);
        let mut z = 0;
        for j in 0..self.modes {
            if t.z & bit(self.modes, j) != 0 {
                z ^= self.inverse[j];
            }
        }
        let mut c =
            t.coefficient * phase((t.x & t.z).count_ones() as i32 - (x & z).count_ones() as i32);
        if self.mapping == "parity_reduced" {
            for (j, p) in [
                (self.modes / 2 - 1, self.particles[0]),
                (self.modes - 1, self.particles[0] + self.particles[1]),
            ] {
                if x & bit(self.modes, j) != 0 {
                    return Err(invalid("operator changes a tapered particle parity"));
                }
                if z & bit(self.modes, j) != 0 && p % 2 != 0 {
                    c = -c;
                }
            }
        }
        Ok(Term {
            x: self.reduce_bits(x),
            z: self.reduce_bits(z),
            coefficient: c,
        })
    }
    /// `sum_t c_t prod a^(dagger)` of the fermionic terms, each product multiplied in the
    /// Jordan-Wigner algebra and mapped once, merged in one pass. A reduced encoding maps each
    /// product on its own, so every term has to preserve both tapered parities.
    pub fn map_fermion<T: Scalar>(
        &self,
        ctx: &Context,
        terms: &[(Vec<(usize, bool)>, Complex<T>)],
    ) -> Result<Operator<T>> {
        let _temporary = ctx.reserve(product(&[terms.len(), 640])?)?;
        let monomials = self.monomials::<T>(ctx)?;
        let mut mapped = Vec::new();
        for (ladders, coefficient) in terms {
            if !coefficient.re.is_finite_value() || !coefficient.im.is_finite_value() {
                return Err(invalid("nonfinite fermionic coefficient"));
            }
            mapped.extend(monomials.product(ctx, ladders)?.terms.iter().map(|t| Term {
                coefficient: t.coefficient * coefficient,
                ..*t
            }));
        }
        Operator::from_masks(ctx, self.n_qubits(), mapped)
    }
    pub fn ladder<T: Scalar>(&self, ctx: &Context, j: usize, dagger: bool) -> Result<Operator<T>> {
        if j >= self.modes {
            return Err(invalid("fermionic mode exceeds register"));
        }
        // JW a†=(X-iY)/2 with a Z on each preceding mode.
        let x = bit(self.modes, j);
        let z = (0..j).fold(0, |v, k| v | bit(self.modes, k));
        let jw = Operator::from_masks(
            ctx,
            self.modes,
            vec![
                Term {
                    x,
                    z,
                    coefficient: Complex::new(T::constant(0.5), T::ZERO),
                },
                Term {
                    x,
                    z: z | x,
                    coefficient: Complex::new(
                        T::ZERO,
                        T::constant(if dagger { -0.5 } else { 0.5 }),
                    ),
                },
            ],
        )?;
        self.map_operator(ctx, &jw)
    }
    /// Ordered ladder product, mapped only after multiplication so a reduced
    /// encoding can represent number-conserving products of untaperable ladders.
    pub fn monomial<T: Scalar>(
        &self,
        ctx: &Context,
        ladders: &[(usize, bool)],
    ) -> Result<Operator<T>> {
        let jw = Self::build("jordan_wigner", self.modes, self.particles)?;
        let mut op = Self::identity(ctx, self.modes)?;
        for &(j, dagger) in ladders {
            op = op.compose(ctx, &jw.ladder(ctx, j, dagger)?)?;
        }
        self.map_operator(ctx, &op)
    }
    fn identity<T: Scalar>(ctx: &Context, modes: usize) -> Result<Operator<T>> {
        Operator::from_masks(
            ctx,
            modes,
            vec![Term {
                x: 0,
                z: 0,
                coefficient: Complex::new(T::ONE, T::ZERO),
            }],
        )
    }
    /// The ladder operators of every mode, built once, for a caller that maps many products
    /// ([`Monomials::product`], bit-equal to [`Self::monomial`]): `monomial` builds the
    /// Jordan-Wigner encoding and the ladders of its product on every call, which for a
    /// Hamiltonian of millions of terms is most of the cost of mapping it.
    pub fn monomials<T: Scalar>(&self, ctx: &Context) -> Result<Monomials<'_, T>> {
        let jw = Self::build("jordan_wigner", self.modes, self.particles)?;
        let memory = ctx.reserve(product(&[self.modes, 2, size_of::<Operator<T>>()])?)?;
        let mut ladders = Vec::new();
        ladders
            .try_reserve_exact(self.modes)
            .map_err(|_| Error::Allocation)?;
        for j in 0..self.modes {
            ladders.push([jw.ladder(ctx, j, false)?, jw.ladder(ctx, j, true)?]);
        }
        Ok(Monomials {
            encoding: self,
            ladders,
            _memory: memory,
        })
    }
}

/// The Jordan-Wigner ladders of an [`Encoding`]'s modes, held for the products mapped through it
/// ([`Encoding::monomials`]). Each ladder reserves its own terms; the list reserves its own bytes.
#[derive(Debug)]
pub struct Monomials<'e, T: Scalar = f64> {
    encoding: &'e Encoding,
    ladders: Vec<[Operator<T>; 2]>,
    _memory: Reservation,
}

/// The strings of a product while [`Monomials::map_into`] forms it, kept between calls so that a
/// caller mapping many products (the fermion terms of a Hamiltonian, a pool) allocates and
/// reserves once, not for each of the operators a product passes through. One workspace belongs
/// to one thread.
#[derive(Debug)]
pub struct ProductWorkspace<T: Scalar = f64> {
    work: Vec<Term<T>>,
    next: Vec<Term<T>>,
    memory: Reservation,
}

impl<T: Scalar> ProductWorkspace<T> {
    /// Strings both lists have room for at first: a product of four ladders has at most 16.
    const ROOM: usize = 64;

    /// Makes room for `strings` more in the list a ladder multiplies into. The bytes of the
    /// larger list are reserved from `ctx` first, then the list grows to exactly that size.
    fn fit(&mut self, ctx: &Context, strings: usize) -> Result<()> {
        let capacity = self.next.len().saturating_add(strings);
        if capacity <= self.next.capacity() {
            return Ok(());
        }
        let held = product(&[self.work.capacity() + capacity, size_of::<Term<T>>()])?;
        if held > self.memory.bytes() {
            self.memory
                .absorb(ctx.reserve(held - self.memory.bytes())?)?;
        }
        self.next
            .try_reserve_exact(capacity - self.next.len())
            .map_err(|_| Error::Allocation)?;
        Ok(())
    }
}

impl<T: Scalar> Monomials<'_, T> {
    /// The workspace of [`Self::map_into`], reserved from `ctx`.
    pub fn workspace(&self, ctx: &Context) -> Result<ProductWorkspace<T>> {
        let memory = ctx.reserve(product(&[
            2,
            ProductWorkspace::<T>::ROOM,
            size_of::<Term<T>>(),
        ])?)?;
        let mut work = Vec::new();
        let mut next = Vec::new();
        for list in [&mut work, &mut next] {
            list.try_reserve_exact(ProductWorkspace::<T>::ROOM)
                .map_err(|_| Error::Allocation)?;
        }
        Ok(ProductWorkspace { work, next, memory })
    }
    /// The Pauli strings of the ordered ladder product, as [`Encoding::monomial`] maps them, from
    /// the held ladders: each ladder multiplied in and the like strings summed in the order they
    /// arrive (`merge::merge_in_order`, the sums [`Operator::from_terms`] makes), then every
    /// string mapped to the register and summed again, with no operator formed in between. The
    /// strings are sorted by `(x, z)` and carry the bits of [`Self::product`].
    pub fn map_into<'w>(
        &self,
        ctx: &Context,
        ladders: &[(usize, bool)],
        workspace: &'w mut ProductWorkspace<T>,
    ) -> Result<&'w [Term<T>]> {
        workspace.work.clear();
        workspace.work.push(Term {
            x: 0,
            z: 0,
            coefficient: Complex::new(T::ONE, T::ZERO),
        });
        for &(j, dagger) in ladders {
            let ladder = self
                .ladders
                .get(j)
                .ok_or_else(|| invalid("fermionic mode exceeds register"))?;
            let ladder = &ladder[usize::from(dagger)];
            workspace.next.clear();
            workspace.fit(ctx, workspace.work.len() * ladder.terms.len())?;
            for a in &workspace.work {
                for b in &ladder.terms {
                    workspace.next.push(a.times(b));
                }
            }
            crate::merge::merge_in_order(&mut workspace.next)?;
            std::mem::swap(&mut workspace.work, &mut workspace.next);
        }
        workspace.next.clear();
        workspace.fit(ctx, workspace.work.len())?;
        for t in &workspace.work {
            workspace.next.push(self.encoding.map_term(t)?);
        }
        crate::merge::merge_in_order(&mut workspace.next)?;
        Ok(&workspace.next)
    }
    /// The ordered ladder product, as [`Encoding::monomial`] maps it, from the held ladders.
    pub fn product(&self, ctx: &Context, ladders: &[(usize, bool)]) -> Result<Operator<T>> {
        let mut workspace = self.workspace(ctx)?;
        let terms = self.map_into(ctx, ladders, &mut workspace)?.to_vec();
        Operator::from_masks(ctx, self.encoding.n_qubits(), terms)
    }
}
