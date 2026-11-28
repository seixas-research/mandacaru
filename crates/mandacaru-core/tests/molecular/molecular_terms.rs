//! The terms of the molecular mean-field energy (`molecular::terms`, `molecular::spinor_terms`,
//! REFACTOR P4): one closed-shell state in its three forms, restricted (`[D]`), unrestricted
//! (`[D, D]`) and spinor (`blockdiag(D, D)`), has the same energy in every term. The synthetic
//! hydrogen species (`paw_forces_support::synthetic`) carries a `d` shell, so the `+U` term of a
//! `d` channel is among them (LDA and PBE; the screened hybrid runs without it).
use crate::paw_forces_support;

use mandacaru_math::{storage::Precision, Context, C64};
use mandacaru_models::term::EnergySlot;
use mandacaru_molecular::spinor_dft::spinor_response;
use paw_forces_support::synthetic::{integrals_with, H2};

type Matrix = nalgebra::DMatrix<C64>;

const SLOTS: [EnergySlot; 6] = [
    EnergySlot::OneBody,
    EnergySlot::Hartree,
    EnergySlot::Xc,
    EnergySlot::ExactExchange,
    EnergySlot::Constant,
    EnergySlot::Hubbard,
];

#[test]
fn every_term_agrees_across_the_restricted_unrestricted_and_spinor_forms_of_a_state() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        let hubbard = r#"{"H": {"l": "d", "U": 400.0, "J": 0.0, "form": "dudarev"}}"#;
        // The synthetic species' spheres are PBE's; the hybrid reads them as the SCF does. The
        // spinor hybrid takes no `+U` (owner decision 2026-11-24): it runs on its own integrals.
        let corrected = integrals_with(&ctx, &H2, "pbe", Precision::Float64, 2, Some(hubbard));
        let plain = integrals_with(&ctx, &H2, "pbe", Precision::Float64, 2, None);
        let m = corrected.m();
        let d = Matrix::from_fn(m, m, |i, j| {
            let value = if i == j && i < 2 {
                0.9 - 0.3 * i as f64
            } else if i + j == 1 {
                0.1
            } else {
                0.
            };
            C64::new(value, 0.)
        });
        let mut spinor = Matrix::zeros(2 * m, 2 * m);
        spinor.view_mut((0, 0), (m, m)).copy_from(&d);
        spinor.view_mut((m, m), (m, m)).copy_from(&d);
        for (name, base) in [("lda", &corrected), ("pbe", &corrected), ("hse06", &plain)] {
            let restricted = base
                .kohn_sham_terms(name, std::slice::from_ref(&d))
                .unwrap();
            let unrestricted = base.kohn_sham_terms(name, &[d.clone(), d.clone()]).unwrap();
            let lifted = spinor_response(base, &spinor, name, None).unwrap().terms;
            if std::ptr::eq(base, &corrected) {
                assert!(
                    restricted.get(EnergySlot::Hubbard).is_some_and(|e| e > 0.),
                    "{name}"
                );
            }
            for slot in SLOTS {
                let r = restricted.get(slot).unwrap_or(0.);
                for (form, other) in [("unrestricted", &unrestricted), ("spinor", &lifted)] {
                    let o = other.get(slot).unwrap_or(0.);
                    assert!(
                        (r - o).abs() <= 1e-10 * r.abs().max(1.),
                        "{name} {slot:?}: restricted {r:e}, {form} {o:e}"
                    );
                }
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}
