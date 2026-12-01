//! Material, magnetic (Shubnikov), and spin-orbit double-group symmetry log reports for crystals.
use super::{
    catalog, classify_point_group,
    detect::{Detection, MagnetismKind, Structure},
    double_group::{CorepKind, DoubleGroup},
};
use crate::setup::kmesh::KMeshReport;
use mandacaru_math::Result;

fn corep_summary(dg: &DoubleGroup) -> String {
    let spinor: Vec<_> = dg.irreps.iter().filter(|ir| ir.spinor).collect();
    let single: Vec<_> = dg.irreps.iter().filter(|ir| !ir.spinor).collect();
    let spinor_dims: Vec<String> = spinor.iter().map(|ir| ir.dimension.to_string()).collect();
    let single_dims: Vec<String> = single.iter().map(|ir| ir.dimension.to_string()).collect();
    let mut text = format!(
        "{} spinor irreps (dims [{}]), {} single-valued irreps (dims [{}])",
        spinor.len(),
        spinor_dims.join(","),
        single.len(),
        single_dims.join(","),
    );
    if !dg.anti_unitary.is_empty() {
        let mut ta = 0usize;
        let mut tb = 0usize;
        let mut tc = 0usize;
        for ir in &spinor {
            match ir.corep {
                CorepKind::TypeA => ta += 1,
                CorepKind::TypeB => tb += 1,
                CorepKind::TypeC { .. } => tc += 1,
                CorepKind::UnitaryOnly => {}
            }
        }
        text.push_str(&format!(
            "; Herring-Wigner spinor coreps: Type a={ta}, Type b={tb} (Kramers), Type c={tc}"
        ));
    }
    text
}

/// Ordered key-value fields for the `[SYMMETRY]` log block of a periodic crystal calculation.
/// Symmetry/magnetism flags for crystal symmetry reporting.
#[derive(Clone, Copy, Debug)]
pub struct SymmetryReportFlags {
    pub magnetic: bool,
    pub spinor: bool,
    pub time_reversal: bool,
    /// What the setup did with the k mesh; `None` when the crystal carries no setup record.
    pub kmesh: Option<KMeshReport>,
    /// How many of the crystal's operations exchange the two spin channels
    /// (`Crystal::flipped_operations`): the crystal's own count, which a crystal loaded from a
    /// snapshot has as well as one the setup built. The one owner of the count the block prints
    /// (the `kmesh_symmetry` line and the magnetic group's lines alike); the detection supplies
    /// the group's other counts, which the real-space grid may reduce.
    pub flipped_operations: usize,
}

/// The `kmesh_symmetry` line: what the setup did, from the counts it holds (a request for
/// symmetry that kept no operation, or a mesh of explicit points, reads as it ran). The number of
/// listed points and the mesh are `[ELECTRONS]`' (`k-points: 4x4x4 ..., 8 in the calculation`),
/// not repeated here; this line says how the mesh came to that list. Whether time reversal could
/// have reduced it is the setup's own record (`KMeshReport::time_reversal`), not the run's
/// physical time reversal: a mesh the setup does not halve is never credited to it. The
/// operations that exchange the spin channels are the crystal's (`flipped`); the setup adds why a
/// magnet that has some does not use them.
pub fn kmesh_text(kmesh: Option<KMeshReport>, flipped: usize) -> String {
    let text = reduction_text(kmesh);
    if flipped > 0 {
        return format!("{text}; {flipped} of the kept operations exchange the spin channels");
    }
    match kmesh.and_then(|report| report.spin_flip_declined) {
        Some(reason) => format!(
            "{text}; the operations that exchange the spin channels are not used ({reason})"
        ),
        None => text,
    }
}

fn reduction_text(kmesh: Option<KMeshReport>) -> String {
    let Some(report) = kmesh else {
        return "not recorded (the crystal carries no setup)".into();
    };
    let kept = match report.kept_operations {
        Some(n) => format!("{n} kept operations"),
        None => "no operation kept".into(),
    };
    let (Some(size), Some(baseline)) = (report.mesh, report.time_reversal_listed) else {
        return format!("explicit k points, no mesh to reduce ({kept})");
    };
    let whole: usize = size.iter().product();
    if report.listed >= whole {
        format!("whole mesh ({kept})")
    } else if !report.time_reversal {
        // Without time reversal only the kept operations can reduce a mesh: a list below the whole
        // mesh with none kept is not something the setup does.
        if report.kept_operations.is_some() {
            format!("reduced by the magnetic group ({kept})")
        } else {
            format!(
                "unexplained reduction ({kept}; the setup halves nothing by time reversal here, \
                 yet the mesh is not whole)"
            )
        }
    } else if report.kept_operations.is_some() && report.listed != baseline {
        format!("reduced by crystal symmetry ({kept}; time reversal alone would list {baseline} points)")
    } else if report.listed == baseline {
        match report.kept_operations {
            Some(_) => format!("reduced by time reversal alone ({kept}, none reducing it further)"),
            None => format!("reduced by time reversal alone ({kept})"),
        }
    } else {
        // No operation was kept and the list is neither whole nor what time reversal leaves: the
        // setup cannot produce it (without operations a mesh is whole or halved), so say so.
        format!("unexplained reduction ({kept}; the list is neither the whole mesh nor what time reversal alone leaves)")
    }
}

/// The `[SYMMETRY]` fields of a crystal run, from the detection the calculation used (and the
/// `structure` it was made for): the log names the group the setup kept, never a second search.
pub fn crystal_symmetry_fields(
    detection: &Detection,
    structure: &Structure,
    flags: SymmetryReportFlags,
) -> Result<Vec<(String, String)>> {
    let SymmetryReportFlags {
        magnetic,
        spinor,
        time_reversal,
        kmesh,
        flipped_operations,
    } = flags;
    let ops = &detection.operations;
    let id = detection.identify(structure)?;
    let pg = catalog::lookup(id.number)
        .map(|row| row.point_group)
        .unwrap_or(ops.point_group.symbol);
    let system = ops.point_group.crystal_system.name();
    let laue = ops.point_group.laue_class;
    let total_ops = ops.rotations.len();
    let n_rot = ops.n_distinct_rotations;
    let n_pure = ops.n_pure_translations;
    let mut fields = vec![
        ("system_kind".into(), "periodic crystal".into()),
        (
            "space_group".into(),
            format!("{} (No. {})", id.symbol, id.number),
        ),
        ("crystal_system".into(), system.into()),
        ("point_group".into(), pg.into()),
        ("laue_class".into(), laue.into()),
        (
            "space_group_operations".into(),
            format!("{total_ops} ({n_rot} rotational cosets, {n_pure} pure translations)"),
        ),
        ("kmesh_symmetry".into(), kmesh_text(kmesh, flipped_operations)),
        (
            "material_symmetry_discussion".into(),
            format!(
                "Crystal belongs to the {system} space group {} (No. {}, point group {pg}, \
                 Laue class {laue}, {total_ops} operations); Bloch wavefunctions and Brillouin-zone \
                 stars transform under these crystallographic symmetries.",
                id.symbol, id.number
            ),
        ),
    ];

    let moments_read = detection.magnetism != MagnetismKind::None;
    if moments_read {
        // The moments' group, as the setup keeps it: a collinear start keeps the operations that
        // map every atom onto one of its species and moment (so no operation reverses a moment:
        // Type I) and, when the setup kept them, those that reverse every moment with the
        // channels exchanged; an axial one the unitary and anti-unitary operations of its moment
        // vectors.
        let unitary_rots = detection.unitary_rotations();
        let (n_u, n_a) = detection.counts();
        let u_pg = classify_point_group(&unitary_rots)
            .map(|info| info.symbol)
            .unwrap_or("1");
        // The crystal's count, the one `kmesh_symmetry` prints: the detection may hold a flip
        // the real-space grid then dropped, and the block says what the calculation averages with.
        let flipped = flipped_operations;
        let (group_type, tr_text) = if n_a > 0 {
            (
                "Type III/IV black-white Shubnikov group (anti-unitary T*g cosets preserved)",
                "preserved via anti-unitary T*g operations",
            )
        } else if flipped > 0 {
            (
                "Type III/IV black-white Shubnikov group (spin-flip cosets preserved: operations \
                 that map each atom onto an atom of the opposite moment, with the up and down \
                 channels exchanged)",
                "preserved via the operations that exchange the spin channels",
            )
        } else {
            (
                "Type I unitary magnetic group (time reversal T broken)",
                "broken",
            )
        };
        fields.push(("magnetic_symmetry".into(), "present".into()));
        fields.push(("magnetic_group_type".into(), group_type.into()));
        fields.push(("magnetic_point_group".into(), u_pg.into()));
        let exchanging = if flipped > 0 {
            format!(" ({flipped} exchanging the spin channels)")
        } else {
            String::new()
        };
        fields.push((
            "magnetic_operations".into(),
            format!("{n_u} unitary{exchanging}, {n_a} anti-unitary"),
        ));
        fields.push(("time_reversal".into(), tr_text.into()));
        let moment_kind = detection.magnetism.name();
        let leaving = if flipped > 0 {
            format!(
                "leaving the {moment_kind} spin moments invariant, {flipped} of them only after \
                 the exchange of the two spin channels"
            )
        } else {
            format!("leaving the {moment_kind} spin moments invariant")
        };
        fields.push((
            "magnetic_symmetry_discussion".into(),
            format!(
                "Magnetization lowers the crystal symmetry to its {group_type} \
                 (unitary point group {u_pg}, {n_u} unitary and {n_a} anti-unitary operations \
                 {leaving}; time reversal is {tr_text})."
            ),
        ));
    } else if magnetic {
        // A magnetic run that gave no initial moment: nothing orients the operations, so the group
        // acts on the species only. No moment is invented for it.
        fields.push((
            "magnetic_symmetry".into(),
            "no initial moments: the operations above act on the species only".into(),
        ));
    } else if time_reversal {
        fields.push((
            "time_reversal".into(),
            "preserved (Type II gray crystallographic symmetry)".into(),
        ));
    }

    if spinor {
        let lattice = structure.lattice();
        let dg = if moments_read {
            let kept: Vec<usize> = detection.kept().map(|(s, _)| s).collect();
            let full_flags: Vec<bool> = detection
                .filter
                .iter()
                .map(|f| f.unwrap_or(false))
                .collect();
            let mut coset_kept = Vec::new();
            let mut seen_rot = vec![false; ops.n_distinct_rotations];
            for &s in &kept {
                let (rot_idx, pure_idx) = ops.op_factors[s];
                if pure_idx == 0 && !seen_rot[rot_idx] {
                    seen_rot[rot_idx] = true;
                    coset_kept.push(s);
                }
            }
            let selected = if coset_kept.is_empty() {
                &kept
            } else {
                &coset_kept
            };
            DoubleGroup::from_raw_operations(
                &ops.rotations,
                &ops.translations,
                selected,
                lattice,
                Some(&full_flags),
                [0.; 3],
            )?
        } else {
            DoubleGroup::from_operations(ops, lattice, None, None)?
        };
        let n_u_dg = dg.unitary.len();
        let n_a_dg = if !moments_read && !magnetic && time_reversal {
            n_u_dg
        } else {
            dg.anti_unitary.len()
        };
        let irreps_line = corep_summary(&dg);
        fields.push((
            "spin_orbit_double_group".into(),
            "present (SU(2) double cover with 2*pi spin rotation bar_E)".into(),
        ));
        fields.push((
            "double_group_order".into(),
            format!("{n_u_dg} unitary, {n_a_dg} anti-unitary"),
        ));
        fields.push(("double_group_irreps".into(), irreps_line));
        fields.push((
            "double_group_discussion".into(),
            format!(
                "Spin-orbit coupling couples spatial operations R in O(3) to SU(2) spin rotations \
                 +-U(R), lifting the symmetry group to its SU(2) double group ({n_u_dg} unitary, \
                 {n_a_dg} anti-unitary elements including bar_E = (E, -1)). Bloch spinors \
                 transform in double-valued spinor irreps (chi(bar_E) = -d), splitting j = l +- 1/2 \
                 manifolds and enforcing Kramers pairing when time-reversal or T*g holds."
            ),
        ));
    }

    Ok(fields)
}
