use super::*;

/// One root row of an `[EXCITED STATES]` block.
#[derive(Clone, Debug)]
pub struct ExcitationRoot {
    pub energy: f64,
    pub wavelength: f64,
    pub oscillator_strength: f64,
    pub velocity_oscillator_strength: f64,
    pub residual: f64,
    pub spin_squared: Option<f64>,
    pub one_center_hartree: Option<f64>,
    pub one_center_xc: Option<f64>,
    /// The irrep of the root in an Abelian subgroup of the point group; `None` without labels.
    pub irrep: Option<String>,
    pub transitions: String,
}

/// Inputs for rendering an `[EXCITED STATES]` block.
#[derive(Clone, Debug)]
pub struct ExcitationsBlock<'a> {
    pub energy_unit: &'a str,
    pub approximation: &'a str,
    pub spin: &'a str,
    pub kernel: &'a str,
    pub functional: Option<&'a str>,
    pub requested: i64,
    pub added: i64,
    pub tolerance: f64,
    pub iterations: i64,
    pub applications: i64,
    /// What the solve did besides applying the operator: the orbital-pair multiply-adds, and the
    /// lanes built, grid passes, Hartree solves and exchange-correlation evaluations of the
    /// whole-grid pipeline (`Excitations::products`, `Excitations::work`).
    pub pair_products: i64,
    pub grid_lanes: i64,
    pub grid_passes: i64,
    pub poisson_solves: i64,
    pub xc_evaluations: i64,
    /// The subgroup the roots are labeled in, the transitions per irrep, and whether the operator
    /// was applied by irrep or why not (`ExcitationSymmetry::summary`).
    pub irreps: &'a str,
    pub reference_spin_squared: Option<f64>,
    pub has_spin_squared: bool,
    pub has_one_center_hartree: bool,
    pub has_one_center_xc: bool,
    pub roots: &'a [ExcitationRoot],
}

/// Render an `[EXCITED STATES]` block.
pub fn render_excitations(e: &ExcitationsBlock<'_>) -> Vec<String> {
    let unit = e.energy_unit;
    let kernel = match e.functional {
        Some(f) if e.kernel == "adiabatic" => format!("adiabatic ({f})"),
        _ => e.kernel.to_string(),
    };
    let reference = match e.functional {
        None => "hartree-fock".to_string(),
        Some(f) => format!("kohn-sham {f}"),
    };
    let mut keys = vec![
        format!("approximation: {}", e.approximation),
        format!("spin: {}", e.spin),
        format!("kernel: {kernel}"),
        format!("reference: {reference}"),
        format!("roots_requested: {}", e.requested),
        format!("roots_added_for_multiplets: {}", e.added),
        format!("tolerance: {}", exponential(e.tolerance, 1)),
        format!("iterations: {}", e.iterations),
        format!("operator_applications: {}", e.applications),
        format!(
            "operator_work: pair_products {}; grid lanes {}, passes {}, poisson solves {}, \
             xc evaluations {}",
            e.pair_products, e.grid_lanes, e.grid_passes, e.poisson_solves, e.xc_evaluations
        ),
        format!("irreps: {}", e.irreps),
        "orbitals: 0-based indices of the reference in ascending energy".to_string(),
    ];
    let has_irreps = e.roots.iter().any(|r| r.irrep.is_some());
    if let Some(s2) = e.reference_spin_squared {
        keys.push(format!("reference_spin_squared: {}", fixed(s2, 6)));
    }
    if e.has_one_center_hartree {
        keys.push(format!(
            "one_center_{unit}: first-order shift of each root from the one-center \
             Hartree kernel the linearized PAW one-center energy omits"
        ));
    }
    if e.has_one_center_xc {
        keys.push(format!(
            "one_center_xc_{unit}: the same from its one-center exchange-correlation \
             kernel, at the spherical reference atom"
        ));
    }
    let mut heading = vec![
        "root".to_string(),
        format!("energy_{unit}"),
        "wavelength_nm".to_string(),
        "oscillator_strength".to_string(),
        "f_velocity".to_string(),
        "residual".to_string(),
    ];
    if e.has_spin_squared {
        heading.push("spin_squared".to_string());
    }
    if e.has_one_center_hartree {
        heading.push(format!("one_center_{unit}"));
    }
    if e.has_one_center_xc {
        heading.push(format!("one_center_xc_{unit}"));
    }
    if has_irreps {
        heading.push("irrep".to_string());
    }
    heading.push("transitions".to_string());

    let mut rows = vec![heading
        .iter()
        .enumerate()
        .map(|(k, h)| if k == 0 { rjust(h, 4) } else { rjust(h, 20) })
        .collect::<Vec<_>>()
        .join(" ")];

    for (idx, r) in e.roots.iter().enumerate() {
        let mut cells = vec![
            rjust(&(idx + 1).to_string(), 4),
            rjust(&fixed(r.energy, 8), 20),
            rjust(&fixed(r.wavelength, 3), 20),
            rjust(&fixed(r.oscillator_strength, 8), 20),
            rjust(&fixed(r.velocity_oscillator_strength, 8), 20),
            rjust(&exponential(r.residual, 2), 20),
        ];
        if e.has_spin_squared {
            cells.push(rjust(&fixed(r.spin_squared.unwrap_or(0.0), 6), 20));
        }
        if e.has_one_center_hartree {
            cells.push(rjust(&fixed(r.one_center_hartree.unwrap_or(0.0), 8), 20));
        }
        if e.has_one_center_xc {
            cells.push(rjust(&fixed(r.one_center_xc.unwrap_or(0.0), 8), 20));
        }
        if has_irreps {
            cells.push(rjust(r.irrep.as_deref().unwrap_or("-"), 20));
        }
        cells.push(r.transitions.clone());
        rows.push(cells.join(" "));
    }

    let mut out = vec![String::new(), "[EXCITED STATES]".to_string()];
    out.extend(indent_lines(keys, 1));
    out.extend(indent_lines(["roots:".to_string()], 1));
    out.extend(indent_lines(rows, 2));
    out.push(BANNER.to_string());
    out
}

/// Periodic extra fields for `[REAL TIME]`.
#[derive(Clone, Debug)]
pub struct RealTimePeriodic<'a> {
    pub kernel: &'a str,
    pub mesh: &'a [i64],
    pub kpoints: i64,
    pub electrons: f64,
    pub diamagnetic: &'a [f64],
    pub deficit: &'a [f64],
    pub diamagnetic_source: &'a str,
    pub momentum_residual: Option<f64>,
    /// What the run used of the space group, as the run recorded it.
    pub symmetry: &'a str,
}

/// Inputs for rendering `[REAL TIME]`.
#[derive(Clone, Debug)]
pub struct RealTimeBlock<'a> {
    pub energy_unit: &'a str,
    pub time_unit: &'a str,
    pub length_unit: &'a str,
    pub functional: Option<&'a str>,
    pub propagator: &'a str,
    pub time_step: f64,
    pub steps: i64,
    pub duration: f64,
    pub corrector_tolerance: Option<f64>,
    pub effective_corrector_tolerance: Option<f64>,
    pub corrector_iterations: Option<i64>,
    pub builds: i64,
    pub kick: &'a str,
    pub gauge: &'a str,
    pub direction: &'a [f64],
    pub strength: f64,
    pub width: Option<f64>,
    pub step_width: Option<f64>,
    pub step_width_bound: Option<f64>,
    pub aliased_weight: Option<f64>,
    pub kick_energy: Option<f64>,
    pub energy_drift: Option<f64>,
    pub max_energy_drift: Option<&'a str>,
    pub worst_norm_error: f64,
    pub periodic: Option<RealTimePeriodic<'a>>,
    pub seconds: f64,
    /// A step longer than the stability bound that ran all the same.
    pub warning: Option<&'a str>,
}

/// Render a `[REAL TIME]` block.
pub fn render_real_time(r: &RealTimeBlock<'_>) -> Vec<String> {
    let reference = match r.functional {
        None => "hartree-fock".to_string(),
        Some(f) => format!("kohn-sham {f}"),
    };
    let dir = r
        .direction
        .iter()
        .map(|&v| fixed(v, 6))
        .collect::<Vec<_>>()
        .join(" ");
    let mut keys = vec![
        format!("propagator: {}", r.propagator),
        format!("time_step_{}: {}", r.time_unit, general(r.time_step, 6)),
        format!("steps: {}", r.steps),
        format!("duration_{}: {}", r.time_unit, general(r.duration, 6)),
    ];
    // An entry a route does not compute is left out.
    keys.extend(
        r.corrector_tolerance
            .map(|v| format!("corrector_tolerance: {}", exponential(v, 1))),
    );
    keys.extend(
        r.effective_corrector_tolerance
            .map(|v| format!("effective_corrector_tolerance: {}", exponential(v, 3))),
    );
    keys.extend(
        r.corrector_iterations
            .map(|v| format!("corrector_iterations_max: {v}")),
    );
    keys.extend([
        format!("fock_builds: {}", r.builds),
        format!("kick: {}", r.kick),
        format!("gauge: {}", r.gauge),
        format!("direction: {dir}"),
        format!("strength_per_{}: {}", r.length_unit, general(r.strength, 6)),
        format!("reference: {reference}"),
    ]);
    keys.extend(
        r.width
            .map(|v| format!("basis_width_{}: {}", r.energy_unit, fixed(v, 6))),
    );
    keys.extend(r.step_width.map(|v| format!("step_width: {}", fixed(v, 4))));
    keys.extend(
        r.step_width_bound
            .map(|v| format!("step_width_bound: {}", g(v))),
    );
    keys.extend(
        r.aliased_weight
            .map(|v| format!("aliased_weight: {}", exponential(v, 3))),
    );
    keys.extend(
        r.kick_energy
            .map(|v| format!("kick_energy_{}: {}", r.energy_unit, exponential(v, 6))),
    );
    keys.extend(
        r.energy_drift
            .map(|v| format!("energy_drift: {}", exponential(v, 3))),
    );
    keys.extend(r.max_energy_drift.map(|v| format!("max_energy_drift: {v}")));
    keys.push(format!(
        "worst_norm_error: {}",
        exponential(r.worst_norm_error, 3)
    ));
    keys.extend(r.warning.map(|v| format!("WARNING: {v}")));
    if let Some(p) = &r.periodic {
        let mesh = p
            .mesh
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(" ");
        let dia = p
            .diamagnetic
            .iter()
            .map(|&v| fixed(v, 6))
            .collect::<Vec<_>>()
            .join(" ");
        let def = p
            .deficit
            .iter()
            .map(|&v| fixed(v, 6))
            .collect::<Vec<_>>()
            .join(" ");
        keys.push(format!("kernel: {}", p.kernel));
        keys.push(format!("mesh: {mesh}"));
        keys.push(format!("kpoints: {}", p.kpoints));
        keys.push(format!("symmetry: {}", p.symmetry));
        keys.push(format!("electrons: {}", fixed(p.electrons, 6)));
        keys.push(format!("diamagnetic_sum: {dia}"));
        keys.push(format!("diamagnetic_deficit: {def}"));
        keys.push(format!("diamagnetic_source: {}", p.diamagnetic_source));
        keys.extend(
            p.momentum_residual
                .map(|v| format!("momentum_residual: {}", exponential(v, 3))),
        );
    }
    keys.push(format!("wall_time_s: {}", fixed(r.seconds, 2)));

    let mut out = vec![String::new(), "[REAL TIME]".to_string()];
    out.extend(indent_lines(keys, 1));
    out.push(BANNER.to_string());
    out
}

/// One sample row of `[QUANTUM ECHOES]`.
#[derive(Clone, Copy, Debug)]
pub struct EchoSample {
    pub time: f64,
    pub tau_p: f64,
    pub perturbation_bound: f64,
    pub fidelity: f64,
    pub amplitude_real: f64,
    pub amplitude_imag: f64,
    pub response: f64,
    pub correlation_real: f64,
    pub correlation_imag: f64,
}

/// Optional spectrum summary for `[QUANTUM ECHOES]`.
#[derive(Clone, Debug)]
pub struct EchoSpectrumInfo<'a> {
    pub file: &'a str,
    pub window: &'a str,
    pub num_samples: usize,
    pub time_step: f64,
    pub last_time: f64,
    pub resolution_ha: f64,
    pub nyquist_ha: f64,
    pub elastic: f64,
    pub steps_per_sample: Option<i64>,
    /// `(energy_ha, magnitude, fft_real, fft_imag)` per peak.
    pub peaks: Vec<(f64, f64, f64, f64)>,
}

/// Inputs for rendering `[QUANTUM ECHOES]`.
#[derive(Clone, Debug)]
pub struct QuantumEchoesBlock<'a> {
    pub order: i64,
    pub steps: i64,
    pub kick_steps: i64,
    pub max_perturbation: f64,
    pub field: Option<&'a [f64]>,
    pub field_direction: Option<&'a [f64]>,
    pub orbital_reference: Option<(f64, f64, f64)>,
    pub samples: &'a [EchoSample],
    pub spectrum: Option<&'a EchoSpectrumInfo<'a>>,
}

/// Render a `[QUANTUM ECHOES]` block.
pub fn render_quantum_echoes(q: &QuantumEchoesBlock<'_>) -> Result<Vec<String>> {
    let mut keys = vec![
        "protocol: U(t)^dagger exp(-i tau_p V) U(t)".to_string(),
        "propagator: Suzuki-Trotter".to_string(),
        format!("order: {}", q.order),
        format!("steps: {}", q.steps),
        format!("kick_steps: {}", q.kick_steps),
        "time_unit: atomic time".to_string(),
        "response_unit: Hartree".to_string(),
        "correlation_unit: Hartree^2".to_string(),
        format!("max_perturbation: {}", exponential(q.max_perturbation, 12)),
        "perturbation_bound: abs(tau_p) sum_P abs(v_P)".to_string(),
    ];
    if let Some(field) = q.field {
        let joined = field
            .iter()
            .map(|&v| exponential(v, 12))
            .collect::<Vec<_>>()
            .join(" ");
        let field_norm = field.iter().map(|v| v * v).sum::<f64>().sqrt();
        keys.push(format!("field_au: {joined}"));
        keys.push(format!(
            "field_strength_au: {}",
            exponential(field_norm, 12)
        ));
    }
    if let Some(dir) = q.field_direction {
        let joined = dir
            .iter()
            .map(|&v| exponential(v, 12))
            .collect::<Vec<_>>()
            .join(" ");
        keys.push(format!("field_direction: {joined}"));
    }
    if let Some((homo, lumo, gap)) = q.orbital_reference {
        keys.push("orbital_reference: RHF canonical orbitals".to_string());
        keys.push(format!("homo_energy_ha: {}", exponential(homo, 12)));
        keys.push(format!("lumo_energy_ha: {}", exponential(lumo, 12)));
        keys.push(format!("homo_lumo_gap_ha: {}", exponential(gap, 12)));
        keys.push(format!(
            "homo_lumo_gap_ev: {}",
            exponential(from_hartree(gap, "eV")?, 12)
        ));
    }
    if let Some(sp) = q.spectrum {
        keys.push(format!("spectrum_file: {}", sp.file));
        keys.push("spectrum_method: FFT of connected <V V(t)> (linear response)".to_string());
        keys.push("spectrum_energy: excitation gaps, not absolute total energies".to_string());
        keys.push("spectrum_intensity: Fourier magnitude (Hartree), not absorption".to_string());
        keys.push(format!("spectrum_window: {}", sp.window));
        keys.push(format!("spectrum_num_samples: {}", sp.num_samples));
        keys.push(format!(
            "spectrum_time_step: {}",
            exponential(sp.time_step, 12)
        ));
        keys.push(format!(
            "spectrum_last_time: {}",
            exponential(sp.last_time, 12)
        ));
        keys.push(format!(
            "spectrum_resolution_ha: {}",
            exponential(sp.resolution_ha, 12)
        ));
        keys.push(format!(
            "spectrum_resolution_ev: {}",
            exponential(from_hartree(sp.resolution_ha, "eV")?, 12)
        ));
        keys.push(format!(
            "spectrum_nyquist_ha: {}",
            exponential(sp.nyquist_ha, 12)
        ));
        keys.push(format!("spectrum_elastic: {}", exponential(sp.elastic, 12)));
        keys.push("peak_relative_threshold: 5.000000000000e-02".to_string());
        if let Some(sps) = sp.steps_per_sample {
            keys.push(format!("spectrum_steps_per_sample: {sps}"));
        }
    }

    let sample_rows: Vec<Vec<String>> = q
        .samples
        .iter()
        .map(|r| {
            vec![
                general(r.time, 6),
                general(r.tau_p, 4),
                exponential(r.perturbation_bound, 4),
                general(r.fidelity, 10),
                general(r.amplitude_real, 10),
                exponential(r.amplitude_imag, 4),
                exponential(r.response, 4),
                exponential(r.correlation_real, 4),
                exponential(r.correlation_imag, 4),
            ]
        })
        .collect();

    let mut out = vec![String::new(), "[QUANTUM ECHOES]".to_string()];
    out.extend(indent_lines(keys, 1));
    out.extend(indent_lines(["samples:".to_string()], 1));
    out.extend(indent_lines(
        ascii_table(
            &[
                "time",
                "tau_p",
                "pulse_bound",
                "fidelity",
                "amplitude_real",
                "amplitude_imag",
                "response",
                "correlation_real",
                "correlation_imag",
            ],
            &sample_rows,
        ),
        2,
    ));
    if let Some(sp) = q.spectrum {
        let mut peak_rows = Vec::with_capacity(sp.peaks.len());
        for &(e_ha, mag, re, im) in &sp.peaks {
            let e_ev = from_hartree(e_ha, "eV")?;
            peak_rows.push(vec![
                exponential(e_ha, 12),
                exponential(e_ev, 12),
                exponential(mag, 12),
                exponential(re, 12),
                exponential(im, 12),
            ]);
        }
        out.extend(indent_lines(["peaks:".to_string()], 1));
        out.extend(indent_lines(
            ascii_table(
                &[
                    "energy_ha",
                    "energy_ev",
                    "magnitude",
                    "fft_real",
                    "fft_imag",
                ],
                &peak_rows,
            ),
            2,
        ));
    }
    out.push(BANNER.to_string());
    Ok(out)
}

/// One sample row of `[NESTED OTOC]`.
#[derive(Clone, Copy, Debug)]
pub struct OtocSample {
    pub time: f64,
    pub otoc_order: i64,
    pub c_real: f64,
    pub c_imag: f64,
    pub m_mean: f64,
}

/// Optional spectrum summary for `[NESTED OTOC]`.
#[derive(Clone, Debug)]
pub struct OtocSpectrumInfo<'a> {
    pub file: &'a str,
    pub otoc_order: i64,
    pub num_samples: usize,
    pub time_step: f64,
    pub window: &'a str,
    pub resolution_ha: f64,
    pub nyquist_ha: f64,
    pub steps_per_sample: Option<i64>,
}

/// Inputs for rendering `[NESTED OTOC]`.
#[derive(Clone, Debug)]
pub struct NestedOtocBlock<'a> {
    pub trotter_order: i64,
    pub steps: i64,
    pub butterfly: &'a str,
    pub measurement: &'a str,
    pub samples: &'a [OtocSample],
    pub spectrum: Option<&'a OtocSpectrumInfo<'a>>,
}

/// Render a `[NESTED OTOC]` block.
pub fn render_nested_otoc(n: &NestedOtocBlock<'_>) -> Vec<String> {
    let mut keys = vec![
        "protocol: C^(2k) = <[B(t) M]^(2k)>".to_string(),
        format!("butterfly: {}", n.butterfly),
        format!("measurement: {}", n.measurement),
        format!("trotter_order: {}", n.trotter_order),
        format!("steps: {}", n.steps),
        "time_unit: atomic time".to_string(),
        "correlator_unit: dimensionless".to_string(),
        "readout: C = m * <M> for an initial M eigenstate; otherwise two branches".to_string(),
    ];
    if let Some(sp) = n.spectrum {
        keys.push(format!("spectrum_file: {}", sp.file));
        keys.push(format!("spectrum_otoc_order: {}", sp.otoc_order));
        keys.push(format!("spectrum_num_samples: {}", sp.num_samples));
        keys.push(format!("spectrum_time_step: {}", general(sp.time_step, 6)));
        keys.push(format!("spectrum_window: {}", sp.window));
        keys.push(format!(
            "spectrum_resolution_ha: {}",
            general(sp.resolution_ha, 6)
        ));
        keys.push(format!(
            "spectrum_nyquist_ha: {}",
            general(sp.nyquist_ha, 6)
        ));
        keys.push(
            "spectrum_frequency: sums of energy differences; not excitation gaps".to_string(),
        );
        keys.push("spectrum_amplitude_unit: atomic time".to_string());
        if let Some(sps) = sp.steps_per_sample {
            keys.push(format!("spectrum_steps_per_sample: {sps}"));
        }
    }
    let rows: Vec<Vec<String>> = n
        .samples
        .iter()
        .map(|r| {
            vec![
                general(r.time, 6),
                r.otoc_order.to_string(),
                general(r.c_real, 6),
                exponential(r.c_imag, 4),
                general(r.m_mean, 6),
            ]
        })
        .collect();

    let mut out = vec![String::new(), "[NESTED OTOC]".to_string()];
    out.extend(indent_lines(keys, 1));
    out.extend(indent_lines(["samples:".to_string()], 1));
    out.extend(indent_lines(
        ascii_table(&["time", "otoc_order", "C_real", "C_imag", "M_mean"], &rows),
        2,
    ));
    out.push(BANNER.to_string());
    out
}
