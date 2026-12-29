//! Radial generalized PAW eigenstates on uniform interior nodes.
use super::invalid;
use mandacaru_math::{
    finite, gemm::raised_tolerance, product, separable, separable::Eigenpair, separable::Pencil,
    Context, Real, Result,
};
use nalgebra::ComplexField;

pub struct Channel<'a, R = f64> {
    pub radii: &'a [R],
    pub potential: &'a [R],
    /// Projectors in u(r)=r R(r) form, row-major (rank, nodes).
    pub projectors: &'a [R],
    pub coupling: &'a [R],
    pub overlap: &'a [R],
    pub rank: usize,
}

pub fn eigenpair<R: Real>(
    ctx: &Context,
    channel: Channel<'_, R>,
    state: usize,
    vectors: bool,
) -> Result<Eigenpair<R>> {
    let n = channel.radii.len();
    let rank = channel.rank;
    if n < 2
        || channel.potential.len() != n
        || channel.projectors.len() != product(&[n, rank])?
        || channel.coupling.len() != product(&[rank, rank])?
        || channel.overlap.len() != product(&[rank, rank])?
    {
        return Err(invalid("invalid radial PAW channel dimensions"));
    }
    finite(channel.radii, "radial PAW nodes")?;
    let radial_step = channel.radii[0];
    let spacing_tolerance = raised_tolerance::<R>(1e-10, 4);
    if radial_step <= R::ZERO
        || channel.radii.iter().enumerate().any(|(i, &r)| {
            (r - R::constant((i + 1) as f64) * radial_step).mag()
                > spacing_tolerance * (R::ONE + r.mag())
        })
    {
        return Err(invalid(
            "radial PAW nodes must be uniformly spaced interior nodes starting at radial_step",
        ));
    }
    let mut diagonal = ctx.allocate(n)?;
    let mut off = ctx.allocate(n - 1)?;
    let mut u = ctx.allocate(product(&[n, rank])?)?;
    let square = ComplexField::powi(radial_step, 2);
    let root = ComplexField::sqrt(radial_step);
    for i in 0..n {
        diagonal.as_mut_slice()[i] = R::ONE / square + channel.potential[i];
        for j in 0..rank {
            u.as_mut_slice()[i * rank + j] = root * channel.projectors[j * n + i];
        }
    }
    off.as_mut_slice().fill(R::constant(-0.5) / square);
    let mut out = separable::eigenpair_split_in::<R>(
        ctx,
        Pencil {
            diagonal: diagonal.as_slice(),
            off_diagonal: off.as_slice(),
            projectors: u.as_slice(),
            coupling: channel.coupling,
            metric: channel.overlap,
            rank,
        },
        channel.potential,
        state,
        vectors,
    )?;
    if let Some(vector) = out.vector.as_mut() {
        for v in vector.as_mut_slice() {
            *v /= root;
        }
    }
    Ok(out)
}
