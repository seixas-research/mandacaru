//! Real, closed-shell MP2 and frozen virtual natural orbitals (physicists' ERIs).
use super::invalid;
use crate::real::{ordered_sum, MolecularReal};
use mandacaru_math::{product, raised_tolerance, Buffer, Context, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

/// The multiples of the rounding unit of the scalar that the tolerances below are never under
/// (float64: the values as entered, whose unit is zero).
const TOLERANCE_UNITS: u32 = 64;

/// The MP2 energy and natural orbitals, every number of the scalar `R` of the calculation.
pub struct Mp2Result<R: MolecularReal = f64> {
    pub correlation_energy: R,
    pub occupied_occupations: Buffer<R>,
    pub virtual_occupations: Buffer<R>,
    pub rotation: Buffer<R>,
    pub occupied_density: Buffer<R>,
}
fn real<R: MolecularReal>(values: &[Complex<R>]) -> Result<()> {
    let tolerance = raised_tolerance::<R>(1e-8, TOLERANCE_UNITS);
    if values
        .iter()
        .any(|c| !c.re.is_finite_value() || !c.im.is_finite_value() || c.im.mag() > tolerance)
    {
        return Err(invalid(
            "MP2 requires finite real integrals (imaginary tolerance 1e-8)",
        ));
    }
    Ok(())
}
/// Ascending eigenpairs from the verified solver: the natural orbitals must diagonalize their
/// density to roundoff, or the active space (and the response of its force) is not the one the
/// occupations describe.
fn eigen<R: MolecularReal>(matrix: DMatrix<R>) -> Result<(Vec<R>, DMatrix<R>)> {
    mandacaru_math::linalg::real_eigen((&matrix + matrix.transpose()) * R::constant(0.5))
}
/// The levels of MP-type denominators: `energies` with `occupied_shift` added to the first
/// `occupied` (the exchange Madelung term `v_M` of a periodic Hamiltonian,
/// [`super::MolecularIntegrals::exchange_madelung`]; zero for a molecule, which leaves the levels
/// bit for bit).
pub fn denominator_levels<R: MolecularReal>(
    energies: &[R],
    occupied: usize,
    occupied_shift: R,
) -> Vec<R> {
    energies
        .iter()
        .enumerate()
        .map(|(p, e)| {
            if p < occupied {
                *e + occupied_shift
            } else {
                *e
            }
        })
        .collect()
}
/// Closed-shell MP2 natural orbitals of the spatial integrals `one`, `two` with `occupied`
/// doubly occupied orbitals: the Fock is rebuilt from the integrals, and `occupied_shift`
/// (Hartree) is added to its occupied levels in the denominators only ([`denominator_levels`]).
pub fn natural_orbitals<R: MolecularReal>(
    ctx: &Context,
    m: usize,
    one: &[Complex<R>],
    two: &[Complex<R>],
    occupied: usize,
    occupied_shift: R,
) -> Result<Mp2Result<R>> {
    ctx.run(|| {
        if occupied==0 || occupied>=m || one.len()!=product(&[m,m])? || two.len()!=product(&[m,m,m,m])? || !occupied_shift.is_finite_value() {
            return Err(invalid("MP2 needs matching spatial integrals, at least one occupied and one virtual orbital, and a finite occupied shift"));
        }
        real(one)?; real(two)?;
        let _workspace=ctx.reserve(product(&[m,m,8,16])?)?;
        let idx=|p:usize,q:usize,r:usize,s:usize| ((p*m+q)*m+r)*m+s;
        let fock=DMatrix::from_fn(m,m,|p,q| {
            let entry=|p:usize,q:usize| one[p*m+q].re+ordered_sum((0..occupied).map(|i| R::constant(2.)*two[idx(p,i,q,i)].re-two[idx(p,i,i,q)].re));
            R::constant(0.5)*(entry(p,q)+entry(q,p))
        });
        let mut canonical=DMatrix::<R>::identity(m,m);
        let mut energies:Vec<_>=(0..m).map(|i| fock[(i,i)]).collect();
        let mut off=R::ZERO;
        for (start,end) in [(0,occupied),(occupied,m)] {
            for p in start..end { for q in start..end { if p!=q { let entry=fock[(p,q)].mag(); if entry>off { off=entry; } } } }
        }
        if off>R::constant(1e-4) {
            for (start,end) in [(0,occupied),(occupied,m)] {
                let size=end-start;
                let (e,mut vectors)=eigen(fock.view((start,start),(size,size)).into_owned())?;
                for j in 0..size {
                    if vectors[(j,j)]<R::ZERO { for i in 0..size { vectors[(i,j)] *= -R::ONE; } }
                    energies[start+j]=e[j];
                    for i in 0..size { canonical[(start+i,start+j)]=vectors[(i,j)]; }
                }
            }
        }
        // Four bounded rectangular contractions; never form the rotated M^4 tensor.
        let virtuals=m-occupied;
        let target=[occupied,occupied,virtuals,virtuals];
        let mut shape=[m;4];
        let mut current:Option<Buffer<R>>=None;
        for axis in 0..4 {
            let old=shape; shape[axis]=target[axis];
            let mut next=ctx.allocate::<R>(product(&shape)?)?;
            for (flat,out) in next.as_mut_slice().iter_mut().enumerate() {
                let mut rest=flat; let mut indices=[0;4];
                for a in (0..4).rev() { indices[a]=rest%shape[a]; rest/=shape[a]; }
                let column=indices[axis]+if axis<2 {0} else {occupied};
                for source in 0..m {
                    indices[axis]=source;
                    let old_flat=((indices[0]*old[1]+indices[1])*old[2]+indices[2])*old[3]+indices[3];
                    let value=if let Some(ref buffer)=current { buffer.as_slice()[old_flat] } else { two[old_flat].re };
                    *out+=value*canonical[(source,column)];
                }
            }
            current=Some(next);
        }
        let block = current.ok_or_else(|| invalid("empty MP2 two-electron block"))?;
        let energies=denominator_levels(&energies,occupied,occupied_shift);
        from_block_inner(ctx,block.as_slice(),&energies,occupied,&canonical)
    })
}
pub fn from_block<R: MolecularReal>(
    ctx: &Context,
    block: &[R],
    energies: &[R],
    occupied: usize,
    canonical: &[R],
) -> Result<Mp2Result<R>> {
    ctx.run(|| {
        let m=energies.len();
        if occupied==0 || occupied>=m || canonical.len()!=product(&[m,m])? || block.len()!=product(&[occupied,occupied,m-occupied,m-occupied])? || block.iter().chain(energies).chain(canonical).any(|v| !v.is_finite_value()) {
            return Err(invalid("finite MP2 block, energies and square canonical rotation must have consistent dimensions"));
        }
        let _workspace=ctx.reserve(product(&[m,m,8,16])?)?;
        let rotation=DMatrix::from_row_slice(m,m,canonical);
        let tolerance=raised_tolerance::<R>(1e-9,TOLERANCE_UNITS);
        for i in 0..m { for j in 0..m {
            let dot=ordered_sum((0..m).map(|k| rotation[(k,i)]*rotation[(k,j)]));
            if (dot-if i==j {R::ONE} else {R::ZERO}).mag()>tolerance || ((i<occupied)!=(j<occupied) && rotation[(i,j)].mag()>tolerance) {
                return Err(invalid("canonical rotation must be orthogonal and preserve occupied/virtual blocks"));
            }
        } }
        from_block_inner(ctx,block,energies,occupied,&rotation)
    })
}
fn from_block_inner<R: MolecularReal>(
    ctx: &Context,
    block: &[R],
    energies: &[R],
    o: usize,
    canonical: &DMatrix<R>,
) -> Result<Mp2Result<R>> {
    let m = energies.len();
    let v = m - o;
    let idx = |i: usize, j: usize, a: usize, b: usize| ((i * o + j) * v + a) * v + b;
    let mut t = ctx.allocate::<R>(product(&[o, o, v, v])?)?;
    let mut energy = R::ZERO;
    let smallest = raised_tolerance::<R>(1e-6, TOLERANCE_UNITS);
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let denominator = energies[i] + energies[j] - energies[o + a] - energies[o + b];
                    if !denominator.is_finite_value() || denominator.mag() < smallest {
                        return Err(invalid("MP2 denominator is below 1e-6 Ha or overflows; choose a multireference active space"));
                    }
                    t.as_mut_slice()[idx(i, j, a, b)] = block[idx(i, j, a, b)] / denominator;
                }
            }
        }
    }
    let two = R::constant(2.);
    let tilde = |i, j, a, b| two * t.as_slice()[idx(i, j, a, b)] - t.as_slice()[idx(i, j, b, a)];
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    energy += tilde(i, j, a, b) * block[idx(i, j, a, b)];
                }
            }
        }
    }
    let mut occupied_density = ctx.allocate::<R>(product(&[o, o])?)?;
    for i in 0..o {
        for j in 0..o {
            let mut value = R::ZERO;
            for k in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        value -= tilde(i, k, a, b) * t.as_slice()[idx(j, k, a, b)]
                            + tilde(j, k, a, b) * t.as_slice()[idx(i, k, a, b)];
                    }
                }
            }
            occupied_density.as_mut_slice()[i * o + j] = value + if i == j { two } else { R::ZERO };
        }
    }
    let mut dvv = DMatrix::<R>::zeros(v, v);
    for a in 0..v {
        for b in 0..v {
            for i in 0..o {
                for j in 0..o {
                    for c in 0..v {
                        dvv[(a, b)] += tilde(i, j, a, c) * t.as_slice()[idx(i, j, b, c)]
                            + tilde(i, j, b, c) * t.as_slice()[idx(i, j, a, c)];
                    }
                }
            }
        }
    }
    if !energy.is_finite_value()
        || occupied_density
            .as_slice()
            .iter()
            .chain(dvv.iter())
            .any(|x| !x.is_finite_value())
    {
        return Err(invalid("MP2 density or correlation energy overflows"));
    }
    let (values, vectors) = eigen(dvv)?;
    let mut virtual_occupations = ctx.allocate::<R>(v)?;
    let mut occupied_occupations = ctx.allocate::<R>(o)?;
    let mut rotation = ctx.allocate::<R>(product(&[m, m])?)?;
    for i in 0..o {
        occupied_occupations.as_mut_slice()[i] = occupied_density.as_slice()[i * o + i];
    }
    for j in 0..v {
        virtual_occupations.as_mut_slice()[j] = values[v - 1 - j];
    }
    for p in 0..m {
        for q in 0..m {
            rotation.as_mut_slice()[p * m + q] = if q < o {
                canonical[(p, q)]
            } else {
                ordered_sum((0..v).map(|a| canonical[(p, o + a)] * vectors[(a, v - 1 - (q - o))]))
            };
        }
    }
    Ok(Mp2Result {
        correlation_energy: energy,
        occupied_occupations,
        virtual_occupations,
        rotation,
        occupied_density,
    })
}

/// One spin channel of open-shell MP2: its semicanonical orbitals (columns over the incoming
/// model orbitals, occupied then virtual), their energies, and the singles.
struct SpinBlock<R: MolecularReal> {
    occupied: DMatrix<R>,
    virtuals: DMatrix<R>,
    eps_occupied: Vec<R>,
    eps_virtual: Vec<R>,
    f_ov: DMatrix<R>,
    t1: DMatrix<R>,
}

/// Open-shell MP2 and the frozen natural orbitals of its spin-summed virtual density.
///
/// The reference is the determinant the open-shell model is built for: one set of spatial
/// orbitals (`model`, the UHF natural orbitals as columns over the orthonormal basis), the
/// lowest `n_alpha` filled with alpha and the lowest `n_beta` with beta electrons. Each spin
/// has its own Fock operator `F^s = h + J[D_a + D_b] - K[D_s]`, block-diagonalized separately in
/// that spin's occupied and virtual spaces (semicanonical orbitals), and `H0` is the sum of
/// those orbital energies: the partition of restricted open-shell MP2 (Knowles, Andrews, Amos,
/// Handy and Pople, Chem. Phys. Lett. 186, 130 (1991); Lauderdale et al., Chem. Phys. Lett. 187,
/// 21 (1991)). The occupied-virtual Fock elements survive in `V`, so the first-order wavefunction
/// has singles `t_i^a = f_ia / (e_i - e_a)` as well as doubles (same-spin antisymmetrized,
/// opposite-spin direct). With `n_alpha == n_beta` on a canonical RHF basis the singles vanish
/// and the result is [`natural_orbitals`]'.
///
/// The second-order density of each spin is rotated back to the model orbitals and the spins
/// summed. Only the true virtuals (empty in both spins, `max(n_alpha, n_beta)` and up) are ranked;
/// the rotation is the identity on every occupied orbital, which keeps the reference determinant.
/// `occupied_occupations` are the reference occupation (2 or 1) plus the density's diagonal,
/// `occupied_density` the occupied block (reference plus second order).
pub fn open_shell_natural_orbitals<R: MolecularReal>(
    integrals: &super::MolecularIntegrals<R>,
    model: &DMatrix<Complex<R>>,
    n_alpha: usize,
    n_beta: usize,
) -> Result<Mp2Result<R>> {
    let ctx = &integrals.context;
    let m = integrals.m();
    let (high, low) = (n_alpha.max(n_beta), n_alpha.min(n_beta));
    if high == 0 || high >= m || model.shape() != (m, m) {
        return Err(invalid(
            "open-shell MP2 needs an occupied and a virtual orbital in each spin and the model orbitals",
        ));
    }
    let imaginary = raised_tolerance::<R>(1e-10, TOLERANCE_UNITS);
    if model.iter().any(|v| v.im.mag() > imaginary) {
        return Err(invalid("open-shell MP2 requires real reference orbitals"));
    }
    let shift = R::constant(integrals.exchange_madelung()?);
    ctx.run(|| {
        let _workspace = ctx.reserve(product(&[m, m, 8, 32])?)?;
        let eri = R::whole_eri(integrals)?;
        let h = DMatrix::from_fn(m, m, |i, j| {
            Complex::new(integrals.one.as_slice()[i * m + j], R::ZERO)
        });
        let density = |n: usize| {
            let c = model.columns(0, n);
            c * c.adjoint()
        };
        let (d_a, d_b) = (density(n_alpha), density(n_beta));
        let (coulomb, _) = super::scf::jk(&eri, m, &(&d_a + &d_b));
        let mut blocks = Vec::with_capacity(2);
        for (n, d) in [(n_alpha, &d_a), (n_beta, &d_b)] {
            let (_, exchange) = super::scf::jk(&eri, m, d);
            let fock_ao = &h + &coulomb - exchange;
            let fock = (model.adjoint() * fock_ao * model).map(|v| v.re);
            let fock = (&fock + fock.transpose()) * R::constant(0.5);
            let mut rotation = DMatrix::<R>::zeros(m, m);
            let mut energies = vec![R::ZERO; m];
            for (start, size) in [(0, n), (n, m - n)] {
                if size == 0 {
                    continue;
                }
                let (e, vectors) = eigen(fock.view((start, start), (size, size)).into_owned())?;
                for j in 0..size {
                    energies[start + j] = e[j];
                    for i in 0..size {
                        rotation[(start + i, start + j)] = vectors[(i, j)];
                    }
                }
            }
            let energies = denominator_levels(&energies, n, shift);
            let occupied = rotation.columns(0, n).into_owned();
            let virtuals = rotation.columns(n, m - n).into_owned();
            let f_ov = occupied.transpose() * &fock * &virtuals;
            let t1 = DMatrix::from_fn(n, m - n, |i, a| {
                f_ov[(i, a)] / gap(energies[i] - energies[n + a])
            });
            blocks.push(SpinBlock {
                occupied,
                virtuals,
                eps_occupied: energies[..n].to_vec(),
                eps_virtual: energies[n..].to_vec(),
                f_ov,
                t1,
            });
        }
        // <ij|ab> over semicanonical orbitals given as columns over the model orbitals.
        let block = |ci: &DMatrix<R>, cj: &DMatrix<R>, ca: &DMatrix<R>, cb: &DMatrix<R>| {
            let lift = |c: &DMatrix<R>| model * c.map(|v| Complex::new(v, R::ZERO));
            let values =
                super::transform::four(ctx, &eri, [&lift(ci), &lift(cj), &lift(ca), &lift(cb)])?;
            real(values.as_slice())?;
            Ok::<Vec<R>, mandacaru_math::Error>(values.as_slice().iter().map(|v| v.re).collect())
        };
        let mut correlation = R::ZERO;
        let mut d_vir = Vec::new();
        let mut d_occ = Vec::new();
        let mut same = Vec::new();
        for s in &blocks {
            let (o, v) = (s.eps_occupied.len(), s.eps_virtual.len());
            correlation += s.f_ov.component_mul(&s.t1).sum();
            let g = block(&s.occupied, &s.occupied, &s.virtuals, &s.virtuals)?;
            let at = |i: usize, j: usize, a: usize, b: usize| ((i * o + j) * v + a) * v + b;
            let mut t = vec![R::ZERO; g.len()];
            for i in 0..o {
                for j in 0..o {
                    for a in 0..v {
                        for b in 0..v {
                            let anti = g[at(i, j, a, b)] - g[at(i, j, b, a)];
                            let value = anti
                                / gap(s.eps_occupied[i] + s.eps_occupied[j]
                                    - s.eps_virtual[a]
                                    - s.eps_virtual[b]);
                            t[at(i, j, a, b)] = value;
                            correlation += R::constant(0.25) * anti * value;
                        }
                    }
                }
            }
            same.push(t);
        }
        let (alpha, beta) = (&blocks[0], &blocks[1]);
        let (oa, va, ob, vb) = (
            alpha.eps_occupied.len(),
            alpha.eps_virtual.len(),
            beta.eps_occupied.len(),
            beta.eps_virtual.len(),
        );
        let g_ab = if oa > 0 && ob > 0 {
            block(
                &alpha.occupied,
                &beta.occupied,
                &alpha.virtuals,
                &beta.virtuals,
            )?
        } else {
            vec![]
        };
        let ab = |i: usize, j: usize, a: usize, b: usize| ((i * ob + j) * va + a) * vb + b;
        let mut t_ab = vec![R::ZERO; g_ab.len()];
        for i in 0..oa {
            for j in 0..ob {
                for a in 0..va {
                    for b in 0..vb {
                        let value = g_ab[ab(i, j, a, b)]
                            / gap(alpha.eps_occupied[i] + beta.eps_occupied[j]
                                - alpha.eps_virtual[a]
                                - beta.eps_virtual[b]);
                        t_ab[ab(i, j, a, b)] = value;
                        correlation += g_ab[ab(i, j, a, b)] * value;
                    }
                }
            }
        }
        // The second-order density of each spin in its semicanonical blocks.
        for (spin, s) in blocks.iter().enumerate() {
            let (o, v) = (s.eps_occupied.len(), s.eps_virtual.len());
            let t = &same[spin];
            let at = |i: usize, j: usize, a: usize, b: usize| ((i * o + j) * v + a) * v + b;
            let mut vir = s.t1.transpose() * &s.t1;
            let mut occ = -(&s.t1 * s.t1.transpose());
            for a in 0..v {
                for b in 0..v {
                    let mut sum = R::ZERO;
                    for i in 0..o {
                        for j in 0..o {
                            for c in 0..v {
                                sum += R::constant(0.5) * t[at(i, j, a, c)] * t[at(i, j, b, c)];
                            }
                        }
                    }
                    // The opposite-spin pairs, with this spin's virtual free.
                    if spin == 0 {
                        for i in 0..oa {
                            for j in 0..ob {
                                for c in 0..vb {
                                    sum += t_ab[ab(i, j, a, c)] * t_ab[ab(i, j, b, c)];
                                }
                            }
                        }
                    } else {
                        for i in 0..oa {
                            for j in 0..ob {
                                for c in 0..va {
                                    sum += t_ab[ab(i, j, c, a)] * t_ab[ab(i, j, c, b)];
                                }
                            }
                        }
                    }
                    vir[(a, b)] += sum;
                }
            }
            for i in 0..o {
                for j in 0..o {
                    let mut sum = R::ZERO;
                    for k in 0..o {
                        for a in 0..v {
                            for b in 0..v {
                                sum += R::constant(0.5) * t[at(i, k, a, b)] * t[at(j, k, a, b)];
                            }
                        }
                    }
                    if spin == 0 {
                        for k in 0..ob {
                            for a in 0..va {
                                for b in 0..vb {
                                    sum += t_ab[ab(i, k, a, b)] * t_ab[ab(j, k, a, b)];
                                }
                            }
                        }
                    } else {
                        for k in 0..oa {
                            for a in 0..va {
                                for b in 0..vb {
                                    sum += t_ab[ab(k, i, a, b)] * t_ab[ab(k, j, a, b)];
                                }
                            }
                        }
                    }
                    occ[(i, j)] -= sum;
                }
            }
            d_vir.push(vir);
            d_occ.push(occ);
        }
        let mut gamma = DMatrix::<R>::zeros(m, m);
        for (s, (oo, vv)) in blocks.iter().zip(d_occ.iter().zip(&d_vir)) {
            gamma += &s.occupied * oo * s.occupied.transpose()
                + &s.virtuals * vv * s.virtuals.transpose();
        }
        let gamma = (&gamma + gamma.transpose()) * R::constant(0.5);
        if !correlation.is_finite_value() || gamma.iter().any(|v| !v.is_finite_value()) {
            return Err(invalid(
                "open-shell MP2 met a vanishing orbital-energy denominator (a degenerate frontier)",
            ));
        }
        let (values, vectors) = eigen(gamma.view((high, high), (m - high, m - high)).into_owned())?;
        let mut rotation = ctx.allocate::<R>(product(&[m, m])?)?;
        for p in 0..high {
            rotation.as_mut_slice()[p * m + p] = R::ONE;
        }
        let v = m - high;
        for i in 0..v {
            for j in 0..v {
                // Descending: the most occupied natural orbital first.
                rotation.as_mut_slice()[(high + i) * m + high + j] = vectors[(i, v - 1 - j)];
            }
        }
        let mut occupied_occupations = ctx.allocate::<R>(high)?;
        let mut occupied_density = ctx.allocate::<R>(product(&[high, high])?)?;
        for p in 0..high {
            let reference = if p < low { R::constant(2.) } else { R::ONE };
            occupied_occupations.as_mut_slice()[p] = reference + gamma[(p, p)];
            for q in 0..high {
                occupied_density.as_mut_slice()[p * high + q] =
                    gamma[(p, q)] + if p == q { reference } else { R::ZERO };
            }
        }
        let mut virtual_occupations = ctx.allocate::<R>(v)?;
        for j in 0..v {
            virtual_occupations.as_mut_slice()[j] = values[v - 1 - j];
        }
        Ok(Mp2Result {
            correlation_energy: correlation,
            occupied_occupations,
            virtual_occupations,
            rotation,
            occupied_density,
        })
    })
}

/// An orbital-energy denominator, refused when it vanishes.
fn gap<R: MolecularReal>(value: R) -> R {
    if value.mag() < raised_tolerance::<R>(1e-10, TOLERANCE_UNITS) {
        R::constant(f64::NAN)
    } else {
        value
    }
}

fn conserves_momentum(
    mesh: [usize; 3],
    ki: [i64; 3],
    kj: [i64; 3],
    ka: [i64; 3],
    kb: [i64; 3],
) -> bool {
    (0..3).all(|axis| {
        let m = mesh[axis] as i64;
        (ki[axis] + kj[axis] - ka[axis] - kb[axis]).rem_euclid(m) == 0
    })
}

fn canonical_k(mesh: [usize; 3], k: [i64; 3]) -> [i64; 3] {
    let neg = [
        (-k[0]).rem_euclid(mesh[0] as i64),
        (-k[1]).rem_euclid(mesh[1] as i64),
        (-k[2]).rem_euclid(mesh[2] as i64),
    ];
    if k <= neg {
        k
    } else {
        neg
    }
}

/// Complex (or Bloch k-blocked) closed-shell MP2 natural orbitals.
pub struct ComplexMp2Result<R: MolecularReal = f64> {
    pub correlation_energy: R,
    pub occupied_occupations: Vec<R>,
    pub virtual_occupations: Vec<R>,
    pub rotation: DMatrix<Complex<R>>,
    pub occupied_density: DMatrix<Complex<R>>,
    pub virtual_momenta: Option<Vec<[i64; 3]>>,
}

/// Closed-shell MP2 natural orbitals for complex (e.g. k-space Bloch) orbitals.
/// When `momenta` is `Some((mesh, orbital_k))`, momentum conservation is enforced on `(ij|ab)` and
/// the virtual 1-RDM is diagonalized per crystal momentum `k` so every natural orbital retains
/// a pure crystal momentum.
pub fn complex_natural_orbitals<R: MolecularReal>(
    ctx: &Context,
    eri: &super::integrals::Eri<R>,
    orbitals: &DMatrix<Complex<R>>,
    energies: &[R],
    occupied: usize,
    occupied_shift: R,
    momenta: Option<([usize; 3], &[[i64; 3]])>,
) -> Result<ComplexMp2Result<R>> {
    let m = orbitals.ncols();
    if occupied == 0 || occupied >= m || orbitals.nrows() != m || energies.len() != m {
        return Err(invalid(
            "complex MP2 needs matching orbitals, energies, and occupied/virtual orbitals",
        ));
    }
    ctx.run(|| {
        let v = m - occupied;
        let _workspace = ctx.reserve(product(&[m, m, 8, 16])?)?;
        let co = orbitals.columns(0, occupied).into_owned();
        let cv = orbitals.columns(occupied, v).into_owned();
        let g = super::transform::four(ctx, eri, [&co, &co, &cv, &cv])?;
        let levels = denominator_levels(energies, occupied, occupied_shift);
        let at = |i: usize, j: usize, a: usize, b: usize| ((i * occupied + j) * v + a) * v + b;
        let smallest = raised_tolerance::<R>(1e-6, TOLERANCE_UNITS);
        let two = R::constant(2.);
        let half = Complex::new(R::constant(0.5), R::ZERO);
        let mut t = vec![Complex::<R>::default(); g.as_slice().len()];
        let mut energy = R::ZERO;
        for i in 0..occupied {
            for j in 0..occupied {
                for a in 0..v {
                    for b in 0..v {
                        if let Some((mesh, ks)) = momenta {
                            if !conserves_momentum(
                                mesh,
                                ks[i],
                                ks[j],
                                ks[occupied + a],
                                ks[occupied + b],
                            ) {
                                continue;
                            }
                        }
                        let denom = levels[i] + levels[j] - levels[occupied + a] - levels[occupied + b];
                        if !denom.is_finite_value() || denom.mag() < smallest {
                            return Err(invalid(
                                "MP2 denominator is below 1e-6 Ha or overflows; choose a multireference active space",
                            ));
                        }
                        let val = g.as_slice()[at(i, j, a, b)];
                        t[at(i, j, a, b)] = val / denom;
                    }
                }
            }
        }
        let tilde = |i, j, a, b| t[at(i, j, a, b)] * two - t[at(i, j, b, a)];
        for i in 0..occupied {
            for j in 0..occupied {
                for a in 0..v {
                    for b in 0..v {
                        energy += (tilde(i, j, a, b) * g.as_slice()[at(i, j, a, b)].conj()).re;
                    }
                }
            }
        }
        let mut occupied_density = DMatrix::<Complex<R>>::zeros(occupied, occupied);
        for i in 0..occupied {
            for j in 0..occupied {
                let mut val = Complex::<R>::default();
                for k in 0..occupied {
                    for a in 0..v {
                        for b in 0..v {
                            val -= tilde(i, k, a, b) * t[at(j, k, a, b)].conj()
                                + tilde(j, k, a, b).conj() * t[at(i, k, a, b)];
                        }
                    }
                }
                occupied_density[(i, j)] = val + if i == j { Complex::new(two, R::ZERO) } else { Complex::<R>::default() };
            }
        }
        let mut dvv = DMatrix::<Complex<R>>::zeros(v, v);
        for a in 0..v {
            for b in 0..v {
                let mut val = Complex::<R>::default();
                for i in 0..occupied {
                    for j in 0..occupied {
                        for c in 0..v {
                            val += tilde(i, j, a, c).conj() * t[at(i, j, b, c)]
                                + t[at(i, j, a, c)].conj() * tilde(i, j, b, c);
                        }
                    }
                }
                dvv[(a, b)] = val;
            }
        }
        if !energy.is_finite_value()
            || occupied_density
                .iter()
                .chain(dvv.iter())
                .any(|x| !x.re.is_finite_value() || !x.im.is_finite_value())
        {
            return Err(invalid("MP2 density or correlation energy overflows"));
        }
        let occupied_occupations: Vec<R> = (0..occupied).map(|i| occupied_density[(i, i)].re).collect();
        let mut rotation = DMatrix::<Complex<R>>::identity(m, m);
        let mut virtual_occupations = Vec::with_capacity(v);
        let mut virtual_momenta = momenta.map(|_| Vec::with_capacity(v));
        if let Some((_, ks)) = momenta {
            let mut by_k: std::collections::BTreeMap<[i64; 3], Vec<usize>> =
                std::collections::BTreeMap::new();
            for a in 0..v {
                by_k.entry(ks[occupied + a]).or_default().push(a);
            }
            let mut entries: Vec<(R, [i64; 3], usize, Vec<Complex<R>>)> = Vec::with_capacity(v);
            for (k, indices) in by_k {
                let sub = DMatrix::from_fn(indices.len(), indices.len(), |r, c| {
                    dvv[(indices[r], indices[c])]
                });
                let herm = (&sub + sub.adjoint()) * half;
                let (vals, vecs) = mandacaru_math::linalg::eigen(herm)?;
                for col in 0..indices.len() {
                    let mut full_vec = vec![Complex::<R>::default(); v];
                    for (r, &orig) in indices.iter().enumerate() {
                        full_vec[orig] = vecs[(r, col)];
                    }
                    entries.push((vals[col], k, col, full_vec));
                }
            }
            entries.sort_by(|a, b| {
                b.0.total_order(a.0)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
            });
            for (col, (occ, k, _, vec)) in entries.into_iter().enumerate() {
                virtual_occupations.push(occ);
                if let Some(ref mut vm) = virtual_momenta {
                    vm.push(k);
                }
                for r in 0..v {
                    rotation[(occupied + r, occupied + col)] = vec[r];
                }
            }
        } else {
            let herm = (&dvv + dvv.adjoint()) * half;
            let (vals, vecs) = mandacaru_math::linalg::eigen(herm)?;
            for col in 0..v {
                let src = v - 1 - col;
                virtual_occupations.push(vals[src]);
                for r in 0..v {
                    rotation[(occupied + r, occupied + col)] = vecs[(r, src)];
                }
            }
        }
        Ok(ComplexMp2Result {
            correlation_energy: energy,
            occupied_occupations,
            virtual_occupations,
            rotation,
            occupied_density,
            virtual_momenta,
        })
    })
}

/// Kramers-paired spinor MP2 natural orbitals.
pub struct SpinorMp2Result<R: MolecularReal = f64> {
    pub correlation_energy: R,
    /// Pair natural occupations (length `m`, each in `[0, 2]`).
    pub pair_occupations: Vec<R>,
    /// Unitary `2m x 2m` rotation matrix from `orbitals` to the natural spinor orbitals.
    pub rotation: DMatrix<Complex<R>>,
    /// Occupied spinor 1-RDM in the canonical occupied slots `occ_slots` (`no x no`).
    pub occupied_density: DMatrix<Complex<R>>,
    /// Occupied slot indices in `0..2m` corresponding to `occupied_density`.
    pub occ_slots: Vec<usize>,
    /// Momentum label of each slot `0..2m` after rotation, when `momenta` is provided.
    pub rotated_momenta: Option<Vec<[i64; 3]>>,
}

/// Computes Kramers-paired spinor MP2 natural orbitals from `orbitals` (`2m x 2m`, canonical
/// spinor slot layout `k` and `m + k`) and `energies` (`2m`, ordered `2k, 2k + 1` per pair `k`).
pub fn spinor_natural_orbitals<R: MolecularReal>(
    ctx: &Context,
    eri: &super::integrals::Eri<R>,
    orbitals: &DMatrix<Complex<R>>,
    energies: &[R],
    electrons: usize,
    occupied_shift: R,
    momenta: Option<([usize; 3], &[[i64; 3]])>,
) -> Result<SpinorMp2Result<R>> {
    let n = orbitals.ncols();
    if n % 2 != 0 || orbitals.nrows() != n || energies.len() != n {
        return Err(invalid(
            "spinor MP2 needs a (2m, 2m) spinor basis and 2m energies",
        ));
    }
    let m = n / 2;
    if electrons == 0 || electrons >= n {
        return Err(invalid("spinor MP2 needs occupied and virtual spinors"));
    }
    let full = electrons / 2;
    let occupied_pairs = electrons.div_ceil(2);
    ctx.run(|| {
        let _workspace = ctx.reserve(product(&[n, n, 8, 16])?)?;
        let mut occ_slots = Vec::with_capacity(electrons);
        let mut eps_occ = Vec::with_capacity(electrons);
        for k in 0..occupied_pairs {
            occ_slots.push(k);
            eps_occ.push(energies[2 * k] + occupied_shift);
        }
        for k in 0..full {
            occ_slots.push(m + k);
            eps_occ.push(energies[2 * k + 1] + occupied_shift);
        }
        let mut vir_slots = Vec::with_capacity(n - electrons);
        let mut eps_vir = Vec::with_capacity(n - electrons);
        for k in occupied_pairs..m {
            vir_slots.push(k);
            eps_vir.push(energies[2 * k]);
        }
        for k in full..m {
            vir_slots.push(m + k);
            eps_vir.push(energies[2 * k + 1]);
        }
        let (no, nv) = (occ_slots.len(), vir_slots.len());
        let v_occ = DMatrix::from_fn(n, no, |r, c| orbitals[(r, occ_slots[c])]);
        let v_vir = DMatrix::from_fn(n, nv, |r, c| orbitals[(r, vir_slots[c])]);
        let smallest = raised_tolerance::<R>(1e-6, TOLERANCE_UNITS);
        let mut g = vec![Complex::<R>::default(); product(&[no, no, nv, nv])?];
        for alpha in 0..2 {
            for beta in 0..2 {
                let ci = v_occ.rows(alpha * m, m).into_owned();
                let cj = v_occ.rows(beta * m, m).into_owned();
                let ca = v_vir.rows(alpha * m, m).into_owned();
                let cb = v_vir.rows(beta * m, m).into_owned();
                let block = super::transform::four(ctx, eri, [&ci, &cj, &ca, &cb])?;
                for (out, val) in g.iter_mut().zip(block.as_slice()) {
                    *out += *val;
                }
            }
        }
        let at = |i: usize, j: usize, a: usize, b: usize| ((i * no + j) * nv + a) * nv + b;
        let mut t = vec![Complex::<R>::default(); g.len()];
        let mut correlation = R::ZERO;
        let quarter = R::constant(0.25);
        for i in 0..no {
            for j in 0..no {
                for a in 0..nv {
                    for b in 0..nv {
                        if let Some((mesh, ks)) = momenta {
                            if !conserves_momentum(
                                mesh,
                                ks[occ_slots[i]],
                                ks[occ_slots[j]],
                                ks[vir_slots[a]],
                                ks[vir_slots[b]],
                            ) {
                                continue;
                            }
                        }
                        let denom = eps_occ[i] + eps_occ[j] - eps_vir[a] - eps_vir[b];
                        if !denom.is_finite_value() || denom.mag() < smallest {
                            return Err(invalid(
                                "MP2 denominator is below 1e-6 Ha or overflows; choose a multireference active space",
                            ));
                        }
                        let anti = g[at(i, j, a, b)] - g[at(i, j, b, a)];
                        let amp = anti / denom;
                        t[at(i, j, a, b)] = amp;
                        correlation += quarter * (anti.conj() * amp).re;
                    }
                }
            }
        }
        let half = Complex::new(R::constant(0.5), R::ZERO);
        let mut occupied_density = DMatrix::<Complex<R>>::zeros(no, no);
        for i in 0..no {
            for j in 0..no {
                let mut val = Complex::<R>::default();
                for k in 0..no {
                    for a in 0..nv {
                        for b in 0..nv {
                            val -= t[at(i, k, a, b)] * t[at(j, k, a, b)].conj();
                        }
                    }
                }
                occupied_density[(i, j)] = val * half
                    + if i == j {
                        Complex::new(R::ONE, R::ZERO)
                    } else {
                        Complex::<R>::default()
                    };
            }
        }
        occupied_density = (&occupied_density + occupied_density.adjoint()) * half;
        let mut dvv = DMatrix::<Complex<R>>::zeros(nv, nv);
        for a in 0..nv {
            for b in 0..nv {
                let mut val = Complex::<R>::default();
                for i in 0..no {
                    for j in 0..no {
                        for c in 0..nv {
                            val += t[at(i, j, a, c)].conj() * t[at(i, j, b, c)];
                        }
                    }
                }
                dvv[(a, b)] = val * half;
            }
        }
        dvv = (&dvv + dvv.adjoint()) * half;
        if !correlation.is_finite_value()
            || occupied_density
                .iter()
                .chain(dvv.iter())
                .any(|x| !x.re.is_finite_value() || !x.im.is_finite_value())
        {
            return Err(invalid("spinor MP2 density or correlation energy overflows"));
        }
        let mut pair_occupations = vec![R::ZERO; m];
        for k in 0..full {
            pair_occupations[k] =
                occupied_density[(k, k)].re + occupied_density[(occupied_pairs + k, occupied_pairs + k)].re;
        }
        if full < occupied_pairs {
            let half_vir = m - occupied_pairs;
            pair_occupations[full] =
                occupied_density[(full, full)].re + dvv[(half_vir, half_vir)].re;
        }
        let mut rotation = DMatrix::<Complex<R>>::identity(n, n);
        let mut rotated_momenta = momenta.map(|(_, ks)| ks.to_vec());
        // True virtual spinors (excluding the half-filled pair's virtual partner if odd electrons).
        let nv_pairs = m - occupied_pairs;
        if nv_pairs > 0 {
            let true_vir: Vec<usize> = (0..nv_pairs)
                .chain((nv - nv_pairs)..nv)
                .collect();
            let nv_true = true_vir.len();
            if let Some((mesh, ks)) = momenta {
                let mut by_k: std::collections::BTreeMap<[i64; 3], Vec<usize>> =
                    std::collections::BTreeMap::new();
                for &idx in &true_vir {
                    by_k.entry(ks[vir_slots[idx]]).or_default().push(idx);
                }
                let mut entries: Vec<(R, [i64; 3], [i64; 3], usize, Vec<Complex<R>>)> =
                    Vec::with_capacity(nv_true);
                for (k, indices) in by_k {
                    let sub = DMatrix::from_fn(indices.len(), indices.len(), |r, c| {
                        dvv[(indices[r], indices[c])]
                    });
                    let (vals, vecs) = mandacaru_math::linalg::eigen(sub)?;
                    let ck = canonical_k(mesh, k);
                    for col in 0..indices.len() {
                        let mut full_vec = vec![Complex::<R>::default(); nv];
                        for (r, &orig) in indices.iter().enumerate() {
                            full_vec[orig] = vecs[(r, col)];
                        }
                        entries.push((vals[col], ck, k, col, full_vec));
                    }
                }
                entries.sort_by(|a, b| {
                    b.0.total_order(a.0)
                        .then_with(|| a.1.cmp(&b.1))
                        .then_with(|| a.2.cmp(&b.2))
                        .then_with(|| a.3.cmp(&b.3))
                });
                for p in 0..nv_pairs {
                    let (occ1, _, k1, _, ref vec1) = entries[2 * p];
                    let (occ2, _, k2, _, ref vec2) = entries[2 * p + 1];
                    pair_occupations[occupied_pairs + p] = occ1 + occ2;
                    let slot1 = occupied_pairs + p;
                    let slot2 = m + occupied_pairs + p;
                    for (r, &v) in vec1.iter().enumerate() {
                        rotation[(vir_slots[r], slot1)] = v;
                    }
                    for (r, &v) in vec2.iter().enumerate() {
                        rotation[(vir_slots[r], slot2)] = v;
                    }
                    if let Some(ref mut rm) = rotated_momenta {
                        rm[slot1] = k1;
                        rm[slot2] = k2;
                    }
                }
            } else {
                let sub = DMatrix::from_fn(nv_true, nv_true, |r, c| {
                    dvv[(true_vir[r], true_vir[c])]
                });
                let (vals, vecs) = mandacaru_math::linalg::eigen(sub)?;
                for p in 0..nv_pairs {
                    let idx1 = nv_true - 1 - 2 * p;
                    let idx2 = nv_true - 2 - 2 * p;
                    pair_occupations[occupied_pairs + p] = vals[idx1] + vals[idx2];
                    let slot1 = occupied_pairs + p;
                    let slot2 = m + occupied_pairs + p;
                    for (r, &orig) in true_vir.iter().enumerate() {
                        rotation[(vir_slots[orig], slot1)] = vecs[(r, idx1)];
                        rotation[(vir_slots[orig], slot2)] = vecs[(r, idx2)];
                    }
                }
            }
        }
        Ok(SpinorMp2Result {
            correlation_energy: correlation,
            pair_occupations,
            rotation,
            occupied_density,
            occ_slots,
            rotated_momenta,
        })
    })
}

/// Post-SCF MP2 correlation energy breakdown for double-hybrid DFT, separated into
/// opposite-spin (`os_energy`) and same-spin (`ss_energy`) components.
#[derive(Debug, Clone, Copy)]
pub struct DoubleHybridMp2<R: MolecularReal = f64> {
    pub correlation_energy: R,
    pub os_energy: R,
    pub ss_energy: R,
}

/// Evaluate post-SCF MP2 correlation energy ($E_c^{\text{MP2}} = E_c^{\text{OS}} + E_c^{\text{SS}}$)
/// directly from converged Kohn–Sham orbitals and eigenvalues over the full virtual space.
///
/// Supports closed-shell (`SpinRep::Restricted`) and open-shell (`SpinRep::Unrestricted`)
/// molecular references with PAW frozen-core handling via [`super::MolecularIntegrals::require_hartree_fock_core`].
pub fn kohn_sham_mp2<R: MolecularReal>(
    integrals: &super::MolecularIntegrals<R>,
    reference: &super::MeanField<R>,
) -> Result<DoubleHybridMp2<R>> {
    use mandacaru_models::spin::SpinRep;

    integrals.require_hartree_fock_core()?;
    let ctx = &integrals.context;
    let m = integrals.m();
    let shift = R::constant(integrals.exchange_madelung()?);
    let smallest = raised_tolerance::<R>(1e-6, TOLERANCE_UNITS);
    let eri = R::whole_eri(integrals)?;

    ctx.run(|| match reference.method {
        SpinRep::Restricted => {
            let o = reference.particles[0];
            if o == 0 || o >= m {
                return Ok(DoubleHybridMp2 {
                    correlation_energy: R::ZERO,
                    os_energy: R::ZERO,
                    ss_energy: R::ZERO,
                });
            }
            let v = m - o;
            let coeffs = &reference.coefficients[0];
            let c_occ = coeffs.columns(0, o).into_owned();
            let c_vir = coeffs.columns(o, v).into_owned();
            let eps = denominator_levels(&reference.energies[0], o, shift);
            let g = super::transform::four(ctx, &eri, [&c_occ, &c_occ, &c_vir, &c_vir])?;
            real(g.as_slice())?;
            let gs = g.as_slice();
            let idx = |i: usize, j: usize, a: usize, b: usize| ((i * o + j) * v + a) * v + b;
            let mut os = R::ZERO;
            let mut ss = R::ZERO;
            for i in 0..o {
                for j in 0..o {
                    for a in 0..v {
                        for b in 0..v {
                            let denom = eps[i] + eps[j] - eps[o + a] - eps[o + b];
                            if !denom.is_finite_value() || denom.mag() < smallest {
                                return Err(invalid(
                                    "double-hybrid MP2 denominator is below 1e-6 Ha or overflows",
                                ));
                            }
                            let g_ijab = gs[idx(i, j, a, b)].re;
                            let g_ijba = gs[idx(i, j, b, a)].re;
                            os += (g_ijab * g_ijab) / denom;
                            ss += (g_ijab * (g_ijab - g_ijba)) / denom;
                        }
                    }
                }
            }
            Ok(DoubleHybridMp2 {
                correlation_energy: os + ss,
                os_energy: os,
                ss_energy: ss,
            })
        }
        SpinRep::Unrestricted => {
            if reference.coefficients.len() < 2 || reference.energies.len() < 2 {
                return Err(invalid("unrestricted MP2 requires two spin channels"));
            }
            let oa = reference.particles[0];
            let ob = reference.particles[1];
            let va = m.saturating_sub(oa);
            let vb = m.saturating_sub(ob);
            let eps_a = denominator_levels(&reference.energies[0], oa, shift);
            let eps_b = denominator_levels(&reference.energies[1], ob, shift);

            let same_spin = |spin: usize, o: usize, v: usize, eps: &[R]| -> Result<R> {
                if o == 0 || v == 0 {
                    return Ok(R::ZERO);
                }
                let coeffs = &reference.coefficients[spin];
                let c_occ = coeffs.columns(0, o).into_owned();
                let c_vir = coeffs.columns(o, v).into_owned();
                let g = super::transform::four(ctx, &eri, [&c_occ, &c_occ, &c_vir, &c_vir])?;
                real(g.as_slice())?;
                let gs = g.as_slice();
                let idx = |i: usize, j: usize, a: usize, b: usize| ((i * o + j) * v + a) * v + b;
                let quarter = R::constant(0.25);
                let mut acc = R::ZERO;
                for i in 0..o {
                    for j in 0..o {
                        for a in 0..v {
                            for b in 0..v {
                                let denom = eps[i] + eps[j] - eps[o + a] - eps[o + b];
                                if !denom.is_finite_value() || denom.mag() < smallest {
                                    return Err(invalid(
                                        "double-hybrid MP2 denominator is below 1e-6 Ha or overflows",
                                    ));
                                }
                                let anti = gs[idx(i, j, a, b)].re - gs[idx(i, j, b, a)].re;
                                acc += quarter * (anti * anti) / denom;
                            }
                        }
                    }
                }
                Ok(acc)
            };

            let ss_a = same_spin(0, oa, va, &eps_a)?;
            let ss_b = same_spin(1, ob, vb, &eps_b)?;
            let ss = ss_a + ss_b;

            let os = if oa > 0 && ob > 0 && va > 0 && vb > 0 {
                let c_occ_a = reference.coefficients[0].columns(0, oa).into_owned();
                let c_vir_a = reference.coefficients[0].columns(oa, va).into_owned();
                let c_occ_b = reference.coefficients[1].columns(0, ob).into_owned();
                let c_vir_b = reference.coefficients[1].columns(ob, vb).into_owned();
                let g_ab =
                    super::transform::four(ctx, &eri, [&c_occ_a, &c_occ_b, &c_vir_a, &c_vir_b])?;
                real(g_ab.as_slice())?;
                let gs = g_ab.as_slice();
                let ab = |i: usize, j: usize, a: usize, b: usize| ((i * ob + j) * va + a) * vb + b;
                let mut acc = R::ZERO;
                for i in 0..oa {
                    for j in 0..ob {
                        for a in 0..va {
                            for b in 0..vb {
                                let denom = eps_a[i] + eps_b[j] - eps_a[oa + a] - eps_b[ob + b];
                                if !denom.is_finite_value() || denom.mag() < smallest {
                                    return Err(invalid(
                                        "double-hybrid MP2 denominator is below 1e-6 Ha or overflows",
                                    ));
                                }
                                let val = gs[ab(i, j, a, b)].re;
                                acc += (val * val) / denom;
                            }
                        }
                    }
                }
                acc
            } else {
                R::ZERO
            };

            Ok(DoubleHybridMp2 {
                correlation_energy: os + ss,
                os_energy: os,
                ss_energy: ss,
            })
        }
        SpinRep::Spinor => Err(mandacaru_math::Error::Unsupported(
            "double-hybrid post-SCF MP2 is not implemented for spinor references".into(),
        )),
    })
}
