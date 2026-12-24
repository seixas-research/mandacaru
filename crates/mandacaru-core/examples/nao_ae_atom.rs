//! The free-atom total energy of a NAO-AE basis (a spin-polarized or closed-shell atom alone in a
//! box, optionally with a ghost partner for a counterpoise energy), to compare with the radial
//! reference atom of `nao_ae_refatom` / `nao_ae_nist` (the radial and basis energies agree to
//! well under a milliHartree at integration level 2 and the default radial table).
//! Environment: `NAO_POINTS` is the number of radial table points (default 4000); `NAO_DIFFUSE`
//! the number of diffuse shells (default 0); `NAO_REFERENCE_XC` the functional of the reference
//! atom the basis is built from (default `lda`).
//! `nao_ae_atom Z UP DOWN ZETA,POLARIZATION LEVEL RELATIVITY XC ONSET_ANGSTROM VALENCE_TAIL [polarization on|off] [GHOST_DISTANCE_ANGSTROM]`
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let z = a[1].parse::<u8>()?;
    let electrons = [a[2].parse::<usize>()?, a[3].parse::<usize>()?];
    let (n_zeta, n_pol) = {
        let mut it = a[4].split(',');
        (
            it.next().unwrap().parse::<u8>()?,
            it.next().unwrap().parse::<u8>()?,
        )
    };
    let diffuse: u8 = std::env::var("NAO_DIFFUSE")
        .ok()
        .map_or(0, |v| v.parse().unwrap());
    let level = a[5].parse::<u8>()?;
    let (relativity, xc) = (a[6].as_str(), a[7].as_str());
    let onset: f64 = a[8].parse()?;
    let tail = a[9].clone();
    let polarization = a.get(10).is_none_or(|v| v != "off");
    let ctx = Context::new(Some(3), 4usize << 30)?;
    let points: usize = std::env::var("NAO_POINTS")
        .ok()
        .map_or(4000, |v| v.parse().unwrap());
    let reference = std::env::var("NAO_REFERENCE_XC").unwrap_or_else(|_| "lda".to_string());
    let (on, width, end) = mandacaru_basis::nao_ae::wall_radii(onset, 1.0);
    let spec = format!(
        r#"{{"name":"NAO-AE","n_zeta":{n_zeta},"n_polarization":{n_pol},"diffuse":{diffuse},"onset":{on},"width":{width},"wall_radius":{end},"scale":1.0,"points":{points},"r_max":25.0,"linear_dependence_tol":0.0001,"tail_norm":0.0001,"integration_level":{level},"relativity":"{relativity}","extra":null,"valence_tail":{tail},"outer_polarization":{polarization},"reference_functional":"{reference}"}}"#
    );
    // Half the cell edge (Bohr); `NAO_BOX_HALF` enlarges it for diffuse functions.
    let c: f64 = std::env::var("NAO_BOX_HALF")
        .ok()
        .map_or(12.0, |v| v.parse().unwrap());
    // An optional ghost partner at this distance (Angstrom): the counterpoise energy of the atom.
    let ghost: Option<f64> = a.get(11).map(|v| v.parse()).transpose()?;
    let bohr = LengthUnit::Angstrom.to_bohr(1.0);
    let mut numbers = vec![z];
    let mut positions = vec![[c, c, c]];
    let mut flags = vec![false];
    if let Some(d) = ghost {
        numbers.push(z);
        positions.push([c, c, c + d * bohr]);
        flags.push(true);
    }
    let geometry = Geometry::new(
        numbers,
        positions,
        [[2. * c, 0., 0.], [0., 2. * c, 0.], [0., 0., 2. * c]],
        [false; 3],
        LengthUnit::Bohr,
    )?
    .with_ghosts(flags)?;
    let grid = SpatialGrid::from_geometry(&geometry, [1.4; 3], false, false)?;
    let integrals = MolecularIntegrals::new(&ctx, geometry, grid, &spec, "spectral", None)?;
    let options = ScfOptions {
        tolerance: 1e-8,
        ..Default::default()
    };
    let state = integrals.kohn_sham(xc, electrons, electrons[0] != electrons[1], &options)?;
    assert!(state.converged);
    println!(
        "Z={z} {electrons:?} size={n_zeta},{n_pol} diffuse={diffuse} level={level} {relativity} {xc} onset={onset} tail={tail}: E={:.6} Ha",
        state.electronic_energy + integrals.nuclear
    );
    // The highest occupied level of each spin channel (Hartree).
    let homo: Vec<String> = (0..2)
        .filter(|s| electrons[*s] > 0)
        .map(|s| {
            let levels = state.energies.get(s).unwrap_or(&state.energies[0]);
            format!("{:.4}", levels[electrons[s] - 1])
        })
        .collect();
    println!("  HOMO (Ha) up/down: {}", homo.join(" "));
    Ok(())
}
