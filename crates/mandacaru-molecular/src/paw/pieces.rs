//! The radial pieces of the PAW spheres and the run that forms them.
//!
//! The quadrature of a sphere is cut into [`SPHERE_PIECES`] radial pieces, a fixed count: the sum
//! over a sphere is its pieces' partial results added in piece order, atom after atom, so it does
//! not depend on the number of workers. The pieces of every atom are one list of
//! `atoms x SPHERE_PIECES` tasks on the context's workers ([`sphere_pieces`]).
//!
//! What the run holds is reserved from the context before it is allocated: the nodes of every
//! sphere and the window of results. A budget that cannot hold them raises `Budget`.
use mandacaru_math::{product, Context, Error, Level, Real, Reservation, Result};
use mandacaru_paw::local_split::radial_rule_panels;
use mandacaru_paw::pair_tables::angular_rule;
use std::sync::Arc;

/// The radial pieces a split sphere is summed in: a fixed count, so that a sum formed piece by
/// piece and added in piece order does not depend on the thread count.
pub(crate) const SPHERE_PIECES: usize = 16;

/// The directions and weights of the angular rule of a sphere, one for every sphere of a run: the
/// rule depends on the point counts alone, so the spheres share it.
pub(super) type AngularRule = Arc<Vec<([f64; 3], f64)>>;

/// The nodes of one sphere, visited one radial piece at a time so that the pieces of a sphere can
/// run on separate workers ([`sphere_pieces`]).
pub(super) struct SphereNodes {
    radii: Vec<f64>,
    weights: Vec<f64>,
    angular: AngularRule,
}
impl SphereNodes {
    /// The angular rule of `polar x azimuthal` points that spheres share.
    pub(super) fn angular_rule(polar: usize, azimuthal: usize) -> Result<AngularRule> {
        Ok(Arc::new(angular_rule(polar, azimuthal)?))
    }
    pub(super) fn new(
        radius: f64,
        panels: &[f64],
        radial: usize,
        angular: &AngularRule,
    ) -> Result<Self> {
        let (radii, weights) = radial_rule_panels(radius, panels, radial)?;
        Ok(Self {
            radii,
            weights,
            angular: Arc::clone(angular),
        })
    }
    /// An upper bound of the bytes [`SphereNodes::angular_rule`] holds at once while it builds the
    /// rule: per angular point the three lists of the grid and the directions, 56 bytes.
    fn rule_build_bytes(polar: usize, azimuthal: usize) -> Result<usize> {
        product(&[polar, azimuthal, 56])
    }
    /// The bytes a finished rule keeps.
    fn rule_bytes(rule: &AngularRule) -> usize {
        size_of::<([f64; 3], f64)>() * rule.capacity()
    }
    /// An upper bound of the bytes [`SphereNodes::new`] holds at once while it builds a sphere
    /// whose radial rule has at most `edges` panel edges: per radial node the rule's point, the
    /// radii and raw weights (each possibly doubled by growth) and the final weights, 40 bytes.
    fn build_bytes(radial: usize, edges: usize) -> Result<usize> {
        let radial_part = product(&[radial, edges + 1, 40])?;
        let rule = product(&[radial, 16])?;
        radial_part.checked_add(rule).ok_or(Error::Overflow)
    }
    /// The bytes the finished nodes keep of their own: the radial rule (the angular one is shared).
    fn resident_bytes(&self) -> usize {
        8 * (self.radii.capacity() + self.weights.capacity())
    }
    /// The radial nodes of piece `piece` of [`SPHERE_PIECES`] (contiguous, in the rule's order).
    fn range(&self, piece: usize) -> std::ops::Range<usize> {
        let n = self.radii.len();
        piece * n / SPHERE_PIECES..(piece + 1) * n / SPHERE_PIECES
    }
    /// `visit(offset, r, weight)` over the points of piece `piece`, radius by radius.
    /// In the scalar `R`: the rule's radii, weights and directions (stored
    /// numbers) are rounded once as they are visited, and the offsets and weights are formed in
    /// `R`.
    pub(super) fn visit_in<R: Real>(
        &self,
        piece: usize,
        mut visit: impl FnMut([R; 3], R, R) -> Result<()>,
    ) -> Result<()> {
        for node in self.range(piece) {
            let (r, w) = (
                R::constant(self.radii[node]),
                R::constant(self.weights[node]),
            );
            for (u, v) in self.angular.iter() {
                visit(u.map(|x| R::constant(x) * r), r, w * R::constant(*v))?;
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
/// are cut again by what the window leaves. The run is the clock stage `stage`, one per term, so
/// that the run log names which term of the spheres the time belongs to.
pub(super) fn sphere_pieces<T: Send>(
    ctx: &Context,
    stage: &'static str,
    atoms: usize,
    [radial, polar, azimuthal]: [usize; 3],
    bytes: PieceBytes,
    sphere: impl Fn(usize) -> (f64, Vec<f64>),
    piece: impl Fn(usize, &SphereNodes, usize) -> Result<T> + Sync,
    mut add: impl FnMut(usize, T) -> Result<()>,
) -> Result<()> {
    let _stage = ctx.stage(stage);
    let total = atoms * SPHERE_PIECES;
    if total == 0 {
        return Ok(());
    }
    // The angular rule is one for all the spheres, held once. The spheres' radial rules: each is
    // reserved at the most its construction holds, then cut to what it keeps.
    let _table = ctx.reserve(product(&[atoms, size_of::<Charged>()])?)?;
    let mut charge = ctx.reserve(SphereNodes::rule_build_bytes(polar, azimuthal)?)?;
    let rule = SphereNodes::angular_rule(polar, azimuthal)?;
    charge.shrink_to(SphereNodes::rule_bytes(&rule))?;
    let _rule_bytes = charge;
    let mut nodes = Vec::with_capacity(atoms);
    for a in 0..atoms {
        let (radius, edges) = sphere(a);
        let mut charge = ctx.reserve(SphereNodes::build_bytes(radial, edges.len())?)?;
        let built = SphereNodes::new(radius, &edges, radial, &rule)?;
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
    /// the radial nodes of every sphere and the one angular rule.
    fn try_run(ctx: &Context, atoms: usize, held: usize) -> Result<(f64, Vec<usize>)> {
        let (mut sum, mut order) = (0., Vec::new());
        sphere_pieces(
            ctx,
            "PAW sphere pieces",
            atoms,
            [8, 4, 8],
            PieceBytes { running: 0, held },
            |_| (2., vec![1.]),
            |a, nodes, p| {
                assert!(
                    ctx.memory_used()
                        >= atoms * nodes.resident_bytes() + SphereNodes::rule_bytes(&nodes.angular)
                );
                let mut points = 0usize;
                nodes.visit_in::<f64>(p, |_, _, _| {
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
        // The figures of the nodes of the test's spheres: the table of the spheres, the angular
        // rule (while built and kept) and a sphere's radial rule (while built and kept).
        let atoms = 4;
        let table = atoms * size_of::<Charged>();
        let rule = SphereNodes::angular_rule(4, 8).unwrap();
        let sphere = SphereNodes::new(2., &[1.], 8, &rule).unwrap();
        let (rule_built, rule_kept) = (
            SphereNodes::rule_build_bytes(4, 8).unwrap(),
            SphereNodes::rule_bytes(&rule),
        );
        let (built, kept) = (
            SphereNodes::build_bytes(8, 1).unwrap(),
            sphere.resident_bytes(),
        );
        // One byte short of the angular rule's construction.
        assert_refused(atoms, table + rule_built - 1, 0);
        // The rule and the first spheres fit and are kept while the next are built: the third
        // sphere's radial rule is one byte short.
        assert_refused(atoms, table + rule_kept + 2 * kept + built - 1, 0);
    }

    /// A run of two spheres whose pieces each reserve `running` bytes while they work, as the
    /// pieces of the gradient do.
    fn run_reserving(threads: usize, limit: usize, running: usize) -> (Result<()>, Context) {
        let ctx = Context::new(Some(threads), limit).unwrap();
        let outcome = sphere_pieces(
            &ctx,
            "PAW sphere pieces",
            2,
            [8, 4, 8],
            PieceBytes { running, held: 0 },
            |_| (2., vec![1.]),
            |_, _, _| {
                let _scratch = ctx.reserve(running)?;
                Ok(())
            },
            |_, ()| Ok(()),
        );
        (outcome, ctx)
    }

    #[test]
    fn the_scratch_of_the_pieces_cuts_the_lanes_and_a_budget_below_one_lane_raises_budget() {
        let running = 1 << 20;
        // About 4.5 MiB are free once the nodes and the window are held: half of it holds two
        // lanes of the four the context has.
        let (outcome, ctx) = run_reserving(4, (9 << 19) + 4096, running);
        outcome.unwrap();
        assert!(ctx.workers_peak() <= 2, "{} lanes", ctx.workers_peak());
        assert_eq!(ctx.memory_used(), 0);
        // Not even one lane's scratch is free: the run is refused by name, and every byte is
        // given back.
        let (outcome, ctx) = run_reserving(4, running / 2, running);
        match outcome {
            Err(Error::Budget {
                requested,
                available,
            }) => assert!(requested > available),
            other => panic!("expected a refusal by the budget, got {other:?}"),
        }
        assert_eq!(ctx.memory_used(), 0);
    }

    #[test]
    fn the_spheres_share_one_angular_rule_and_visit_the_nodes_of_an_unshared_one() {
        let (radial, polar, azimuthal, radius, edges) = (8, 4, 8, 2., vec![1.]);
        let atoms = 16;
        let ctx = Context::new(Some(2), 1 << 30).unwrap();
        // The nodes of every piece as bits, with the address of the rule the sphere holds.
        let mut visited = vec![Vec::new(); atoms * SPHERE_PIECES];
        let mut rules = std::collections::BTreeSet::new();
        sphere_pieces(
            &ctx,
            "PAW sphere pieces",
            atoms,
            [radial, polar, azimuthal],
            PieceBytes {
                running: 0,
                held: 0,
            },
            |_| (radius, edges.clone()),
            |a, nodes, p| {
                // One rule: the run's and one share of each sphere, not a rule per sphere.
                assert_eq!(Arc::strong_count(&nodes.angular), atoms + 1);
                let mut bits = Vec::new();
                nodes.visit_in::<f64>(p, |offset: [f64; 3], r: f64, weight: f64| {
                    bits.extend(offset.map(f64::to_bits));
                    bits.extend([r.to_bits(), weight.to_bits()]);
                    Ok(())
                })?;
                Ok((a, p, Arc::as_ptr(&nodes.angular) as usize, bits))
            },
            |_, (a, p, rule, bits)| {
                rules.insert(rule);
                visited[a * SPHERE_PIECES + p] = bits;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(rules.len(), 1, "every sphere holds the same rule");
        assert_eq!(ctx.memory_used(), 0);
        // The nodes of a sphere that built its own rule, as the spheres did before they shared it.
        let (r, w) = radial_rule_panels(radius, &edges, radial).unwrap();
        let own = angular_rule(polar, azimuthal).unwrap();
        for (task, bits) in visited.iter().enumerate() {
            let range = (task % SPHERE_PIECES) * r.len() / SPHERE_PIECES
                ..(task % SPHERE_PIECES + 1) * r.len() / SPHERE_PIECES;
            let mut expected = Vec::new();
            for node in range {
                for (u, v) in &own {
                    expected.extend(u.map(|x| x * r[node]).map(f64::to_bits));
                    expected.extend([r[node].to_bits(), (w[node] * v).to_bits()]);
                }
            }
            assert_eq!(bits, &expected, "task {task}");
        }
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
