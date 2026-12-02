//! The radial pieces of the PAW spheres and the run that forms them.
//!
//! The quadrature of a sphere is cut into [`SPHERE_PIECES`] radial pieces, a fixed count: the sum
//! over a sphere is its pieces' partial results added in piece order, atom after atom, so it does
//! not depend on the number of workers. The pieces of every atom are one list of
//! `atoms x SPHERE_PIECES` tasks on the context's workers ([`sphere_pieces`]).
//!
//! What the run holds is reserved from the context before it is allocated: the nodes of every
//! sphere and the window of results. A budget that cannot hold them raises `Budget`.
use mandacaru_math::{product, Context, Error, Level, Reservation, Result};
use mandacaru_paw::local_split::radial_rule_panels;
use mandacaru_paw::pair_tables::angular_rule;

/// The radial pieces a split sphere is summed in: a fixed count, so that a sum formed piece by
/// piece and added in piece order does not depend on the thread count.
pub(crate) const SPHERE_PIECES: usize = 16;

/// The nodes of one sphere, visited one radial piece at a time so that the pieces of a sphere can
/// run on separate workers ([`sphere_pieces`]).
pub(super) struct SphereNodes {
    radii: Vec<f64>,
    weights: Vec<f64>,
    angular: Vec<([f64; 3], f64)>,
}
impl SphereNodes {
    pub(super) fn new(
        radius: f64,
        panels: &[f64],
        radial: usize,
        polar: usize,
        azimuthal: usize,
    ) -> Result<Self> {
        let angular = angular_rule(polar, azimuthal)?;
        let (radii, weights) = radial_rule_panels(radius, panels, radial)?;
        Ok(Self {
            radii,
            weights,
            angular,
        })
    }
    /// An upper bound of the bytes [`SphereNodes::new`] holds at once while it builds a sphere
    /// whose radial rule has at most `edges` panel edges: per radial node the rule's point, the
    /// radii and raw weights (each possibly doubled by growth) and the final weights, 40 bytes;
    /// per angular point the three lists of the grid and the directions, 56 bytes.
    fn build_bytes(radial: usize, polar: usize, azimuthal: usize, edges: usize) -> Result<usize> {
        let radial_part = product(&[radial, edges + 1, 40])?;
        let rule = product(&[radial, 16])?;
        let angular_part = product(&[polar, azimuthal, 56])?;
        radial_part
            .checked_add(rule)
            .and_then(|bytes| bytes.checked_add(angular_part))
            .ok_or(Error::Overflow)
    }
    /// The bytes the finished nodes keep.
    fn resident_bytes(&self) -> usize {
        8 * (self.radii.capacity() + self.weights.capacity())
            + size_of::<([f64; 3], f64)>() * self.angular.capacity()
    }
    /// The radial nodes of piece `piece` of [`SPHERE_PIECES`] (contiguous, in the rule's order).
    fn range(&self, piece: usize) -> std::ops::Range<usize> {
        let n = self.radii.len();
        piece * n / SPHERE_PIECES..(piece + 1) * n / SPHERE_PIECES
    }
    /// `visit(offset, r, weight)` over the points of piece `piece`, radius by radius.
    pub(super) fn visit(
        &self,
        piece: usize,
        mut visit: impl FnMut([f64; 3], f64, f64) -> Result<()>,
    ) -> Result<()> {
        for node in self.range(piece) {
            let (r, w) = (self.radii[node], self.weights[node]);
            for (u, v) in &self.angular {
                visit(u.map(|x| x * r), r, w * v)?;
            }
        }
        Ok(())
    }
}

/// The bytes a run of [`sphere_pieces`] asks of the context's budget.
pub(super) struct PieceBytes {
    /// What a piece reserves while it runs.
    pub running: usize,
    /// What a finished piece's result holds until it is added. The window reserves it, so a
    /// result carries no reservation of its own.
    pub held: usize,
}

/// The nodes of one sphere with the bytes they are charged.
struct Charged {
    nodes: SphereNodes,
    _bytes: Reservation,
}

/// The most the results of a window hold, whatever the budget is: a result is added as soon as
/// its window ends, and the scheduling gain of a longer list saturates at a few dozen tasks.
const HELD_LIMIT: usize = 64 << 20;

/// The lanes and the window of a run of `total` pieces when `free` bytes of the budget are left:
/// at most `wanted` lanes, and as many as half of `free` holds of the pieces' running memory
/// (one, the serial route, always); a window of as many results as an eighth of what is then
/// left holds (at most [`HELD_LIMIT`]), never fewer than [`SPHERE_PIECES`] (what a single atom
/// held) or the lanes.
fn plan(free: usize, wanted: usize, bytes: &PieceBytes, total: usize) -> (usize, usize) {
    let lanes = wanted.min((free / 2 / bytes.running.max(1)).max(1));
    let spare = (free.saturating_sub(lanes.saturating_mul(bytes.running)) / 8).min(HELD_LIMIT);
    let window = (spare / bytes.held.max(1))
        .max(SPHERE_PIECES.max(lanes))
        .min(total.max(1));
    (lanes, window)
}

/// `piece(a, nodes, p)` for every atom `a` of `atoms` and radial piece `p` of its sphere
/// (`sphere(a)`: radius and panel edges): all `atoms x SPHERE_PIECES` of them are one list on the
/// context's workers, taken in order (atom after atom) as workers free up, and their results are
/// added by `add(a, result)` in that order. The sum does not depend on the thread count, and no
/// worker waits at the end of one atom's pieces for the next atom's. The list runs in windows so
/// that only a window of results is held at once ([`plan`]). The nodes of the spheres and the
/// window are reserved from the context before they are allocated, so a budget that cannot hold
/// them (the window never holds fewer results than [`plan`] gives) raises `Budget`, and the lanes
/// are cut again by what the window leaves.
pub(super) fn sphere_pieces<T: Send>(
    ctx: &Context,
    atoms: usize,
    [radial, polar, azimuthal]: [usize; 3],
    bytes: PieceBytes,
    sphere: impl Fn(usize) -> (f64, Vec<f64>),
    piece: impl Fn(usize, &SphereNodes, usize) -> Result<T> + Sync,
    mut add: impl FnMut(usize, T) -> Result<()>,
) -> Result<()> {
    let _stage = ctx.stage("PAW sphere pieces");
    let total = atoms * SPHERE_PIECES;
    if total == 0 {
        return Ok(());
    }
    // The spheres' nodes: each is reserved at the most its construction holds, then cut to what
    // it keeps.
    let _table = ctx.reserve(product(&[atoms, size_of::<Charged>()])?)?;
    let mut nodes = Vec::with_capacity(atoms);
    for a in 0..atoms {
        let (radius, edges) = sphere(a);
        let mut charge = ctx.reserve(SphereNodes::build_bytes(
            radial,
            polar,
            azimuthal,
            edges.len(),
        )?)?;
        let built = SphereNodes::new(radius, &edges, radial, polar, azimuthal)?;
        charge.shrink_to(built.resident_bytes())?;
        nodes.push(Charged {
            nodes: built,
            _bytes: charge,
        });
    }
    // A held result is its bytes and the slots that carry it to `add` (the lane's entry, the
    // table of the list and the list returned).
    let held = bytes
        .held
        .saturating_add(3 * size_of::<(usize, Result<T>)>());
    let bytes = PieceBytes {
        running: bytes.running,
        held,
    };
    let (lanes, window) = plan(
        ctx.free_budget_bytes(),
        ctx.lanes(Level::Threads, total),
        &bytes,
        total,
    );
    let _window = ctx.reserve(product(&[window, bytes.held])?)?;
    // The window took memory the pieces' own reservations need while they run.
    let lanes = lanes.min((ctx.free_budget_bytes() / 2 / bytes.running.max(1)).max(1));
    for first in (0..total).step_by(window) {
        let count = window.min(total - first);
        let parts = ctx.map_tasks(Level::Threads, &mut vec![(); lanes], count, |_, k| {
            let task = first + k;
            let atom = task / SPHERE_PIECES;
            piece(atom, &nodes[atom].nodes, task % SPHERE_PIECES)
        })?;
        for (k, part) in parts.into_iter().enumerate() {
            add((first + k) / SPHERE_PIECES, part)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sum that depends on the order of its terms, formed over `atoms` spheres on `ctx`, with
    /// the atom each result was added for, in the order they were added.
    fn run(ctx: &Context, atoms: usize, held: usize) -> (f64, Vec<usize>) {
        try_run(ctx, atoms, held).unwrap()
    }

    /// [`run`] with the error of the run returned. While a piece runs, the context holds at least
    /// the nodes of every sphere.
    fn try_run(ctx: &Context, atoms: usize, held: usize) -> Result<(f64, Vec<usize>)> {
        let (mut sum, mut order) = (0., Vec::new());
        sphere_pieces(
            ctx,
            atoms,
            [8, 4, 8],
            PieceBytes { running: 0, held },
            |_| (2., vec![1.]),
            |a, nodes, p| {
                assert!(ctx.memory_used() >= atoms * nodes.resident_bytes());
                let mut points = 0usize;
                nodes.visit(p, |_, _, _| {
                    points += 1;
                    Ok(())
                })?;
                Ok(1. / (3. + (a * SPHERE_PIECES + p) as f64) + points as f64 * 1e-9)
            },
            |a, part| {
                sum = sum * 1.000_000_1 + part;
                order.push(a);
                Ok(())
            },
        )?;
        Ok((sum, order))
    }

    #[test]
    fn the_pieces_of_all_atoms_are_added_in_atom_and_piece_order_on_any_number_of_workers() {
        let atoms = 3;
        let serial = Context::new(Some(1), 1 << 30).unwrap();
        let (reference, order) = run(&serial, atoms, 1 << 10);
        assert_eq!(order.len(), atoms * SPHERE_PIECES);
        assert!(order.windows(2).all(|pair| pair[0] <= pair[1]));
        assert_eq!(serial.workers_peak(), 0);
        // A budget whose eighth holds one result of 1 MiB: the list of 48 runs in windows of 16,
        // which the 40 MiB reserve for the 16 MiB of the window.
        for (threads, limit) in [(2, 1 << 30), (4, 1 << 30), (3, 40 << 20)] {
            let ctx = Context::new(Some(threads), limit).unwrap();
            let (sum, added) = run(&ctx, atoms, 1 << 20);
            assert_eq!(sum.to_bits(), reference.to_bits(), "{threads} threads");
            assert_eq!(added, order);
            assert!(ctx.workers_total() > 0, "{threads} threads ran no region");
            assert_eq!(ctx.memory_used(), 0);
        }
    }

    /// What a budget that cannot hold what the run reserves does: `Budget` by name, and every byte
    /// reserved up to the refusal given back.
    fn assert_refused(atoms: usize, limit: usize, held: usize) {
        let ctx = Context::new(Some(2), limit).unwrap();
        match try_run(&ctx, atoms, held) {
            Err(Error::Budget {
                requested,
                available,
            }) => assert!(requested > available),
            other => panic!("expected a refusal by the budget, got {other:?}"),
        }
        assert_eq!(ctx.memory_used(), 0);
    }

    #[test]
    fn a_budget_too_small_for_the_window_floor_or_the_nodes_raises_budget() {
        // The floor is 16 results of 1 MiB; 8 MiB are free (the list of three atoms is the same).
        assert_refused(3, 8 << 20, 1 << 20);
        // The nodes of one sphere take more than the 2000 bytes of the budget.
        assert_refused(3, 2000, 0);
        // The nodes of the first spheres fit and are kept while the next are built: the fourth
        // does not (about 2.6 KB each while built, 1.3 KB kept).
        assert_refused(5, 6000, 0);
    }

    #[test]
    fn a_tight_budget_cuts_the_window_not_below_one_atom_and_a_roomy_one_runs_it_whole() {
        let bytes = |running, held| PieceBytes { running, held };
        // Roomy: one window for the whole list, every lane wanted.
        assert_eq!(plan(1 << 30, 4, &bytes(1 << 20, 1 << 10), 80), (4, 80));
        // An eighth of the free memory holds only one result: a window is still a whole atom.
        assert_eq!(plan(10 << 20, 4, &bytes(0, 1 << 20), 80), (4, 16));
        // However much is free, a window holds at most 64 MiB: eight results of 8 MiB, so the
        // floor of one atom applies.
        assert_eq!(plan(1 << 40, 4, &bytes(0, 8 << 20), 80), (4, 16));
        assert_eq!(plan(1 << 40, 4, &bytes(0, 2 << 20), 80), (4, 32));
        // The lanes are cut by their own memory, and at least one runs.
        assert_eq!(plan(8 << 20, 4, &bytes(2 << 20, 0), 80), (2, 80));
        assert_eq!(plan(1, 4, &bytes(1 << 20, 1 << 20), 80), (1, 16));
        // No atoms: nothing to run, no zero-length step.
        assert_eq!(plan(1 << 30, 1, &bytes(0, 0), 0).1, 1);
    }
}
