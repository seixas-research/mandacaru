use crate::{bit, invalid, phase, width, Operator, Term};
use mandacaru_math::{product, Context, Result, C64};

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
    pub fn number_operators(&self, ctx: &Context) -> Result<[Operator; 2]> {
        let m = self.modes / 2;
        let spin = |modes: std::ops::Range<usize>| -> Result<Operator> {
            let mut total = Operator::from_masks(ctx, self.n_qubits(), vec![])?;
            for j in modes {
                total = total.add(
                    ctx,
                    &self.monomial(ctx, &[(j, true), (j, false)])?,
                    C64::new(1., 0.),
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
    pub fn map_operator(&self, ctx: &Context, op: &Operator) -> Result<Operator> {
        if op.n != self.modes {
            return Err(invalid("encoding mode mismatch"));
        }
        let _temporary = ctx.reserve(product(&[op.terms.len(), 32])?)?;
        let mut terms = Vec::new();
        for t in &op.terms {
            let x = self.transform(t.x, &self.rows);
            let mut z = 0;
            for j in 0..self.modes {
                if t.z & bit(self.modes, j) != 0 {
                    z ^= self.inverse[j];
                }
            }
            let mut c = t.coefficient
                * phase((t.x & t.z).count_ones() as i32 - (x & z).count_ones() as i32);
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
            terms.push(Term {
                x: self.reduce_bits(x),
                z: self.reduce_bits(z),
                coefficient: c,
            });
        }
        Operator::from_masks(ctx, self.n_qubits(), terms)
    }
    /// `sum_t c_t prod a^(dagger)` of the fermionic terms, each product multiplied in the
    /// Jordan-Wigner algebra and mapped once, merged in one pass. A reduced encoding maps each
    /// product on its own, so every term has to preserve both tapered parities.
    pub fn map_fermion(
        &self,
        ctx: &Context,
        terms: &[(Vec<(usize, bool)>, C64)],
    ) -> Result<Operator> {
        let _temporary = ctx.reserve(product(&[terms.len(), 640])?)?;
        let mut mapped = Vec::new();
        for (ladders, coefficient) in terms {
            if !coefficient.re.is_finite() || !coefficient.im.is_finite() {
                return Err(invalid("nonfinite fermionic coefficient"));
            }
            mapped.extend(self.monomial(ctx, ladders)?.terms.iter().map(|t| Term {
                coefficient: t.coefficient * coefficient,
                ..*t
            }));
        }
        Operator::from_masks(ctx, self.n_qubits(), mapped)
    }
    pub fn ladder(&self, ctx: &Context, j: usize, dagger: bool) -> Result<Operator> {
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
                    coefficient: C64::new(0.5, 0.),
                },
                Term {
                    x,
                    z: z | x,
                    coefficient: C64::new(0., if dagger { -0.5 } else { 0.5 }),
                },
            ],
        )?;
        self.map_operator(ctx, &jw)
    }
    /// Ordered ladder product, mapped only after multiplication so a reduced
    /// encoding can represent number-conserving products of untaperable ladders.
    pub fn monomial(&self, ctx: &Context, ladders: &[(usize, bool)]) -> Result<Operator> {
        let jw = Self::build("jordan_wigner", self.modes, self.particles)?;
        let mut op = Operator::from_masks(
            ctx,
            self.modes,
            vec![Term {
                x: 0,
                z: 0,
                coefficient: C64::new(1., 0.),
            }],
        )?;
        for &(j, dagger) in ladders {
            op = op.compose(ctx, &jw.ladder(ctx, j, dagger)?)?;
        }
        self.map_operator(ctx, &op)
    }
}
