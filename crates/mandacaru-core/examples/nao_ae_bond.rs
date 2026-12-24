//! The equilibrium bond length of a NAO-AE diatomic from the analytic force (secant on the axial
//! gradient of the Rust molecular engine, no Python). The optional trailing arguments are
//! `VALENCE_TAIL` (a fraction or `null`), `outer_polarization` (`on`/`off`) and a JSON `extra`.
//! `nao_ae_bond Z1 Z2 UP DOWN ZETA,POLARIZATION LEVEL RELATIVITY XC R0_ANGSTROM ONSET_ANGSTROM`
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let numbers = vec![a[1].parse::<u8>()?, a[2].parse::<u8>()?];
    let electrons = [a[3].parse::<usize>()?, a[4].parse::<usize>()?];
    let (n_zeta, n_pol) = {
        let mut it = a[5].split(',');
        (
            it.next().unwrap().parse::<u8>()?,
            it.next().unwrap().parse::<u8>()?,
        )
    };
    let diffuse: u8 = std::env::var("NAO_DIFFUSE")
        .ok()
        .map_or(0, |v| v.parse().unwrap());
    let level = a[6].parse::<u8>()?;
    let (relativity, xc) = (a[7].as_str(), a[8].as_str());
    let r0: f64 = a[9].parse()?;
    let onset: f64 = a[10].parse()?;
    let tail = a.get(11).cloned().unwrap_or_else(|| "null".to_string());
    let polarization = a.get(12).is_none_or(|v| v != "off");
    let extra = a.get(13).cloned().unwrap_or_else(|| "null".to_string());
    let unrestricted = electrons[0] != electrons[1];
    let ctx = Context::new(Some(3), 4usize << 30)?;
    let (on, width, end) = mandacaru_basis::nao_ae::wall_radii(onset, 1.0);
    let spec = format!(
        r#"{{"name":"NAO-AE","n_zeta":{n_zeta},"n_polarization":{n_pol},"diffuse":{diffuse},"onset":{on},"width":{width},"wall_radius":{end},"scale":1.0,"points":4000,"r_max":25.0,"linear_dependence_tol":0.0001,"tail_norm":0.0001,"integration_level":{level},"relativity":"{relativity}","extra":{extra},"valence_tail":{tail},"outer_polarization":{polarization}}}"#
    );
    let bohr = LengthUnit::Angstrom.to_bohr(1.0);
    let force = |d: f64| -> Result<(f64, f64), Box<dyn std::error::Error>> {
        let c = 12.0;
        let geometry = Geometry::new(
            numbers.clone(),
            vec![[c, c, c - 0.5 * d * bohr], [c, c, c + 0.5 * d * bohr]],
            [[2. * c, 0., 0.], [0., 2. * c, 0.], [0., 0., 2. * c]],
            [false; 3],
            LengthUnit::Bohr,
        )?;
        let grid = SpatialGrid::from_geometry(&geometry, [1.4; 3], false, false)?;
        let integrals = MolecularIntegrals::new(&ctx, geometry, grid, &spec, "spectral", None)?;
        let options = ScfOptions {
            tolerance: 1e-8,
            ..Default::default()
        };
        let state = integrals.kohn_sham(xc, electrons, unrestricted, &options)?;
        assert!(state.converged);
        let gradient = integrals.gradient(&state)?;
        let g = gradient.total.as_slice();
        // dE/d(distance) = (g_z(atom 1) - g_z(atom 0)) / 2 per Bohr
        let slope = 0.5 * (g[5] - g[2]);
        Ok((slope, state.electronic_energy + integrals.nuclear))
    };
    // Secant on dE/dd = 0 (Ha per Bohr), step of 0.05 Angstrom.
    let (mut d0, mut d1) = (r0, r0 + 0.05);
    let (mut g0, _) = force(d0)?;
    let (mut g1, mut e1) = force(d1)?;
    for _ in 0..8 {
        if (g1 - g0).abs() < 1e-14 {
            break;
        }
        let d2 = d1 - g1 * (d1 - d0) / (g1 - g0);
        let d2 = d2.clamp(d1 - 0.15, d1 + 0.15);
        d0 = d1;
        g0 = g1;
        d1 = d2;
        (g1, e1) = force(d1)?;
        if g1.abs() < 2e-4 && (d1 - d0).abs() < 2e-3 {
            break;
        }
    }
    println!(
        "Z={}-{} size={n_zeta},{n_pol} diffuse={diffuse} level={level} {relativity} {xc} onset={onset}: r_e={d1:.4} A (dE/dd {g1:.2e} Ha/Bohr) E={e1:.6} Ha",
        numbers[0], numbers[1]
    );
    Ok(())
}
