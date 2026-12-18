//! The matrix terms of the stress at one k-point, contracted with the density before any matrix
//! of the strain is formed (see [`super::super::strain_pulay`]): the overlap `-W dS`, the grid
//! local potential, the alias-averaged kinetic matrix, the short-range spheres and a meta-GGA's
//! kinetic-density operator, in the scalar frame.
//!
//! A spinor request arrives in the doubled frame: the spin-diagonal terms contract the spin
//! trace `H = M_aa + M_bb`, and a Pauli-channel potential `v^c` contracts the component of the
//! density it multiplies (`sigma_c x dV^c`, `tr[M (sigma_c x dV)] = tr[M^c dV]`):
//!
//! ```text
//! M^0 = M_aa + M_bb,  M^1 = M_ba + M_ab,  M^2 = i (M_ab - M_ba),  M^3 = M_aa - M_bb,
//! ```
//!
//! the transpose of the blocks [`pauli_sum`](crate::gradient::spinor::pauli_sum)
//! scatters.
use super::{StrainFields, StrainSetup};
use crate::{
    gradient::Matrix, gradient::Term, invalid, real::PeriodicReal,
    setup::basis_gradient::ShortRange, setup::projection_table::Formation, setup::pulay::block_len,
    setup::pulay::block_samples, setup::pulay::kinetic_setup, setup::pulay::KineticSetup,
    setup::shells::Sampling, setup::sphere_table::SphereTable, setup::strain_grid::VOIGT,
    setup::strain_pulay::bloch_values, setup::strain_pulay::dotc, setup::strain_pulay::hermitian,
    setup::strain_pulay::tau_strain, setup::strain_samples::weighted_derivatives_along,
    setup::strain_samples::StrainSamples, stress_terms::Direction, stress_terms::SpinMatrices,
};
use mandacaru_math::{gemm::complex_product, product, Result};
use nalgebra::{DMatrix, DMatrixView};
use num_complex::Complex;

/// What one term contracts: its form and the scalar-frame matrix against it.
#[derive(Clone, Copy)]
enum Form<'f, R> {
    Overlap,
    Local(&'f [R]),
    Kinetic,
    ShortRange,
    Tau(&'f [R]),
}

struct Item<'f, R: PeriodicReal> {
    spin: usize,
    term: usize,
    form: Form<'f, R>,
    matrix: Matrix<R>,
}

fn trace_re<R: PeriodicReal>(left: &Matrix<R>, right: &Matrix<R>) -> R {
    let (n, m) = left.shape();
    let mut sum = Complex::new(R::ZERO, R::ZERO);
    for j in 0..m {
        for i in 0..n {
            sum += left[(i, j)] * right[(j, i)];
        }
    }
    sum.re
}

impl<R: PeriodicReal> StrainSetup<'_, R> {
    /// The image-resolved short-range sphere tables of every atom, formed on first use.
    pub(super) fn sphere_tables(&self) -> Result<&[SphereTable]> {
        self.sphere_tables_as(Formation::Lazy)
    }

    pub(super) fn sphere_tables_as(&self, formation: Formation<'_>) -> Result<&[SphereTable]> {
        let sites = &self.inputs.sites;
        let spheres: Vec<ShortRange> = sites
            .atoms
            .iter()
            .zip(self.inputs.potentials)
            .map(|(atom, potential)| ShortRange {
                center: atom.center,
                potential,
                sigma: sites.sigma,
            })
            .collect();
        self.projections.short_range_as(
            formation,
            self.ctx,
            self.inputs.shells,
            self.lattice(),
            &spheres,
        )
    }

    /// The scalar-frame `(potential channel, matrix)` pairs a term contracts for one spin channel.
    fn components<'f>(
        &self,
        term: Term,
        spin: usize,
        fields: &'f StrainFields<R>,
        matrices: &[SpinMatrices<R>],
    ) -> Result<Vec<(Option<&'f [R]>, Matrix<R>)>> {
        let m = self.functions;
        let source = matrices
            .get(spin)
            .ok_or_else(|| invalid("crystal stress: one density per spin channel"))?;
        let full = if term == Term::Overlap {
            &source.weighted
        } else {
            &source.density
        };
        let potential: Option<&'f [Vec<R>]> = match term {
            Term::Local => Some(&fields.local),
            Term::KineticDensity => Some(
                fields
                    .kinetic
                    .as_ref()
                    .map(|(blocks, _)| blocks.as_slice())
                    .ok_or_else(|| {
                        invalid("crystal stress: the meta-GGA term needs the fields' v_tau")
                    })?,
            ),
            _ => None,
        };
        if !self.layout.request.spinor {
            if full.shape() != (m, m) {
                return Err(invalid("crystal stress: the density is not m x m"));
            }
            let channel = match potential {
                Some(blocks) => Some(
                    blocks
                        .get(spin)
                        .map(|v| v.as_slice())
                        .ok_or_else(|| invalid("crystal stress: one potential per spin"))?,
                ),
                None => None,
            };
            return Ok(vec![(channel, full.clone())]);
        }
        if full.shape() != (2 * m, 2 * m) {
            return Err(invalid("crystal stress: the spinor density is not 2m x 2m"));
        }
        let block = |r: usize, c: usize| full.view((r * m, c * m), (m, m)).into_owned();
        let (aa, bb, ab, ba) = (block(0, 0), block(1, 1), block(0, 1), block(1, 0));
        let i = Complex::new(R::ZERO, R::ONE);
        let parts = vec![&aa + &bb, &ba + &ab, (&ab - &ba) * i, &aa - &bb];
        Ok(match potential {
            None => vec![(None, parts[0].clone())],
            Some(blocks) if blocks.len() == 1 => {
                vec![(Some(blocks[0].as_slice()), parts[0].clone())]
            }
            Some(blocks) if blocks.len() == 4 => blocks
                .iter()
                .zip(parts)
                .map(|(v, h)| (Some(v.as_slice()), h))
                .collect(),
            Some(_) => {
                return Err(invalid(
                    "crystal stress: one (time-reversal) or four Pauli channels of the potential",
                ))
            }
        })
    }

    /// `[spin][term][direction]` of `Re tr[M_t dM_t(E)]`; see [`super::Strain::matrix_strain`].
    pub(super) fn matrix_terms(
        &self,
        k: usize,
        fields: &StrainFields<R>,
        matrices: &[SpinMatrices<R>],
        terms: &[Term],
        directions: &[Direction],
    ) -> Result<Vec<Vec<Vec<R>>>> {
        self.check_fields(fields)?;
        if matrices.len() != self.layout.spins {
            return Err(invalid("crystal stress: one density per spin channel"));
        }
        let (ctx, shells, kpoint) = (self.ctx, self.inputs.shells, self.kpoint(k)?);
        let mut items: Vec<Item<R>> = Vec::new();
        for spin in 0..self.layout.spins {
            for (index, &term) in terms.iter().enumerate() {
                for (channel, matrix) in self.components(term, spin, fields, matrices)? {
                    let form = match (term, channel) {
                        (Term::Overlap, _) => Form::Overlap,
                        (Term::Kinetic, _) => Form::Kinetic,
                        (Term::ShortRange, _) => Form::ShortRange,
                        (Term::Local, Some(v)) => Form::Local(v),
                        (Term::KineticDensity, Some(v)) => Form::Tau(v),
                        _ => return Err(invalid("crystal stress: a term without its potential")),
                    };
                    items.push(Item {
                        spin,
                        term: index,
                        form,
                        matrix: hermitian(&matrix),
                    });
                }
            }
        }
        let mut out = vec![vec![vec![R::ZERO; directions.len()]; terms.len()]; self.layout.spins];
        let strain = StrainSamples::new(shells, self.lattice(), &self.mesh, kpoint);
        // The grid forms and the kinetic forms are streamed over blocks of mesh points: the Bloch
        // sums and the tangent of each direction exist for one block at a time, and the kinetic
        // operator is applied through its real-space ket (one array of the mesh and the basis).
        let grid_items: Vec<usize> = (0..items.len())
            .filter(|&i| {
                matches!(
                    items[i].form,
                    Form::Overlap | Form::Local(_) | Form::Kinetic
                )
            })
            .collect();
        if !grid_items.is_empty() {
            let (n, m) = (self.mesh.len(), self.functions);
            let kinetic_wanted = grid_items
                .iter()
                .any(|&i| matches!(items[i].form, Form::Kinetic));
            let kinetic = if kinetic_wanted {
                Some(kinetic_setup(
                    ctx,
                    self.inputs.grid,
                    &self.mesh,
                    shells,
                    self.lattice(),
                    kpoint,
                    true,
                )?)
            } else {
                None
            };
            // The tangent-independent parts: `tr(E) Re tr[H F]` of the forms with their own `dv`,
            // and the kinetic symbol terms.
            let mut base = vec![R::ZERO; items.len()];
            let mut symbol = vec![vec![R::ZERO; directions.len()]; items.len()];
            if let Some(KineticSetup {
                moments: Some((t, symbols)),
                ..
            }) = &kinetic
            {
                // The kinetic moments are float64 geometry tables, rounded once into `R`.
                let t = &R::from_geometry(t.clone());
                let symbols: Vec<Matrix<R>> = symbols
                    .iter()
                    .map(|x| R::from_geometry(x.clone()))
                    .collect();
                for &at in &grid_items {
                    if !matches!(items[at].form, Form::Kinetic) {
                        continue;
                    }
                    let h = &items[at].matrix;
                    base[at] = trace_re(h, t);
                    for (d, e) in directions.iter().enumerate() {
                        for (a, row) in e.iter().enumerate() {
                            for (b, &weight) in row.iter().enumerate() {
                                if weight != 0. {
                                    let pair = VOIGT
                                        .iter()
                                        .position(|&(p, q)| (p, q) == (a, b) || (q, p) == (a, b))
                                        .ok_or_else(|| invalid("invalid Voigt axis pair"))?;
                                    symbol[at][d] -=
                                        R::constant(weight) * trace_re(h, &symbols[pair]);
                                }
                            }
                        }
                    }
                }
            }
            let block = block_len(m, n, grid_items.len() + 6);
            let mut start = 0;
            while start < n {
                let range = start..(start + block).min(n);
                let nb = range.len();
                let (values, _) = block_samples(
                    ctx,
                    shells,
                    self.lattice(),
                    &self.mesh,
                    kpoint,
                    &range,
                    false,
                )?;
                let element = std::mem::size_of::<Complex<R>>();
                let _held = ctx.reserve(product(&[m, nb, element, grid_items.len() + 2])?)?;
                let mut chi_scratch = Vec::new();
                let chi_rows = R::geometry(values.as_slice(), &mut chi_scratch);
                let chi = DMatrixView::from_slice(chi_rows, nb, m);
                // `Y = ket H` for each form on this block, `(point, function)`.
                let mut ys: Vec<Matrix<R>> = Vec::with_capacity(grid_items.len());
                for &at in &grid_items {
                    let h = &items[at].matrix;
                    let y = match items[at].form {
                        Form::Kinetic => {
                            let ket = &kinetic
                                .as_ref()
                                .ok_or_else(|| invalid("kinetic ket was not prepared"))?
                                .ket;
                            let mut rows = DMatrix::<Complex<R>>::zeros(0, 0);
                            let view = R::geometry_rows(ket, range.clone(), &mut rows);
                            complex_product(view, false, h.as_view())?
                        }
                        Form::Overlap | Form::Local(_) => {
                            let mut y = complex_product(chi, false, h.as_view())?;
                            for column in y.column_iter_mut() {
                                for (x, value) in column.into_iter().enumerate() {
                                    let potential = match items[at].form {
                                        Form::Local(v) => v[range.start + x],
                                        _ => R::ONE,
                                    };
                                    *value *= R::constant(self.mesh.dv) * potential;
                                }
                            }
                            // The `dv` form's own Jacobian base `Re tr[H F]`.
                            if matches!(items[at].form, Form::Overlap) {
                                base[at] += dotc(chi_rows, y.as_slice()).re;
                            }
                            y
                        }
                        _ => unreachable!("a grid item"),
                    };
                    ys.push(y);
                }
                for (d, e) in directions.iter().enumerate() {
                    let tangent = ctx.allocate::<num_complex::Complex64>(product(&[m, nb])?)?;
                    let mut tangent = tangent;
                    let all = self.mesh.points();
                    weighted_derivatives_along(
                        ctx,
                        shells,
                        &Sampling {
                            lattice: self.lattice(),
                            region: self.mesh.region(),
                            kpoints: &[kpoint],
                        },
                        [
                            &all[0][range.clone()],
                            &all[1][range.clone()],
                            &all[2][range.clone()],
                        ],
                        e,
                        tangent.as_mut_slice(),
                    )?;
                    // The tangent is a float64 geometry table, rounded once into `R`.
                    let mut tangent_scratch = Vec::new();
                    let tangent_rows = R::geometry(tangent.as_slice(), &mut tangent_scratch);
                    for (&at, y) in grid_items.iter().zip(&ys) {
                        out[items[at].spin][items[at].term][d] +=
                            R::constant(2.) * dotc(tangent_rows, y.as_slice()).re;
                    }
                }
                start = range.end;
            }
            for &at in &grid_items {
                for (d, e) in directions.iter().enumerate() {
                    let trace = e[0][0] + e[1][1] + e[2][2];
                    let jacobian = match items[at].form {
                        Form::Local(_) => R::ZERO,
                        _ => R::constant(trace) * base[at],
                    };
                    out[items[at].spin][items[at].term][d] += jacobian + symbol[at][d];
                }
            }
        }
        // The short-range spheres: one sweep for every matrix and direction.
        let sphere_items: Vec<usize> = (0..items.len())
            .filter(|&i| matches!(items[i].form, Form::ShortRange))
            .collect();
        if !sphere_items.is_empty() {
            let held: Vec<Matrix<R>> = sphere_items
                .iter()
                .map(|&i| items[i].matrix.clone())
                .collect();
            let tables = self.sphere_tables()?;
            let mut values = vec![vec![R::ZERO; directions.len()]; held.len()];
            for table in tables {
                for (to, from) in values
                    .iter_mut()
                    .zip(table.strain(kpoint, directions, &held)?)
                {
                    to.iter_mut().zip(from).for_each(|(t, f)| *t += f);
                }
            }
            for (&at, per_direction) in sphere_items.iter().zip(values) {
                for (d, v) in per_direction.into_iter().enumerate() {
                    out[items[at].spin][items[at].term][d] += v;
                }
            }
        }
        // A meta-GGA's kinetic-density operator, through its matrices.
        for item in items.iter().filter(|i| matches!(i.form, Form::Tau(_))) {
            let Form::Tau(potential) = item.form else {
                continue;
            };
            let values = bloch_values(ctx, shells, self.lattice(), &self.mesh, kpoint)?;
            let tangents = tau_strain(
                ctx,
                self.inputs.grid,
                &self.mesh,
                &strain,
                values.as_slice(),
                kpoint,
                potential,
                directions,
            )?;
            for (d, dm) in tangents.iter().enumerate() {
                out[item.spin][item.term][d] += trace_re(&item.matrix, dm);
            }
        }
        Ok(out)
    }
}
