//! TEMPORARY (deleted after use): the record-level span-preserving re-basis of a stored PAW file.
//! `rebase_file IN OUT SCALE [XC]` (with XC the atom energies before and after, in memory, are compared) prints, per channel, the references (energy, occupation), the singular
//! values of the Vanderbilt matrix with the singular vectors of the smallest, and the condition before
//! and after; OUT is written at stride 1 (the grid as read). `SCALE` is a number, or `auto` (channels above 1000 at the best norm); 0 only reports and writes nothing.
use mandacaru_math::Context;
use mandacaru_paw::{
    generate::rebasis::{rebase_dataset, Rebase},
    record::{PawDataset, WriteSpec},
};
use nalgebra::DMatrix;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let ctx = Context::new(Some(2), 4usize << 30)?;
    let mut ds = PawDataset::read(&ctx, std::path::Path::new(&a[1]))?;
    let how = match a[3].as_str() {
        "auto" => Rebase::Auto { above: 1000. },
        // read and write only: the file round trip of the tables, no channel re-based
        "copy" => Rebase::Auto { above: f64::MAX },
        s => Rebase::Scale(s.parse()?),
    };
    let scale = if matches!(how, Rebase::Scale(s) if s == 0.) {
        0.
    } else {
        1.
    };
    for (l, c) in &ds.channels {
        let count = c.reference_energies.data().len();
        let b = DMatrix::from_row_slice(count, count, c.vanderbilt.data());
        let svd = b.clone().svd(true, true);
        let k = (0..count)
            .min_by(|&i, &j| {
                svd.singular_values[i]
                    .partial_cmp(&svd.singular_values[j])
                    .unwrap()
            })
            .unwrap();
        let u = svd.u.as_ref().unwrap().column(k).into_owned();
        let v = svd.v_t.as_ref().unwrap().row(k).transpose();
        if count == 2 {
            // the condition of diag(1, a) B diag(1, a): what a norm change of the second (bound) wave alone would give
            let scan: Vec<String> = [0.1, 0.2, 0.3, 0.5, 1., 2., 3., 5., 10., 20., 30., 50., 100.]
                .iter()
                .map(|&x| {
                    let d = DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![1., x]));
                    let v = (&d * &b * &d).svd(false, false).singular_values;
                    format!("a={x}:{:.3e}", v.max() / v.min())
                })
                .collect();
            println!(
                "DIAG {} l={l} B {:?} {}",
                ds.symbol,
                b.iter().map(|x| format!("{x:+.4e}")).collect::<Vec<_>>(),
                scan.join(" ")
            );
        }
        let refs: Vec<String> = (0..count)
            .map(|i| {
                format!(
                    "[{i}: e {:+.4} occ {:.2}]",
                    c.reference_energies.data()[i],
                    c.occupations.data()[i]
                )
            })
            .collect();
        println!("MODES {} l={l} refs {}", ds.symbol, refs.join(" "));
        println!(
            "MODES {} l={l} sigma {:?} cond {:.4e}",
            ds.symbol,
            svd.singular_values
                .iter()
                .map(|x| format!("{x:.3e}"))
                .collect::<Vec<_>>(),
            svd.singular_values.max() / svd.singular_values.min()
        );
        println!(
            "MODES {} l={l} smallest: left {:?} right {:?}",
            ds.symbol,
            u.iter().map(|x| format!("{x:+.3}")).collect::<Vec<_>>(),
            v.iter().map(|x| format!("{x:+.3}")).collect::<Vec<_>>()
        );
    }
    let before = a
        .get(4)
        .map(|xc| mandacaru_core::engine_check::atom_energies(&ctx, &ds, xc));
    if scale > 0. {
        let notes = rebase_dataset(&ctx, &mut ds, how)?;
        for n in &notes {
            println!(
                "REBASED {} l={} refs {} fixed {} scale {:?} cond {:.4e} -> {:.4e}",
                ds.symbol, n.l, n.count, n.fixed, n.scale, n.before, n.after
            );
        }
        if let (Some(before), Some(xc)) = (before, a.get(4)) {
            let after = mandacaru_core::engine_check::atom_energies(&ctx, &ds, xc);
            for (x, y) in before.iter().zip(&after) {
                if let (Ok(x), Ok(y)) = (x, y) {
                    println!(
                        "INMEMORY {} atom energy before {x:.12} after {y:.12} difference {:.3e} Ha",
                        ds.symbol,
                        y - x
                    );
                }
            }
        }
        ds.write(
            &ctx,
            std::path::Path::new(&a[2]),
            &WriteSpec {
                stride: 1,
                codec: mandacaru_parquet::Codec::Zstd,
            },
        )?;
        println!("WRITTEN {}", a[2]);
    }
    Ok(())
}
