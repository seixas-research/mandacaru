//! The nonspherical check of the one-center terms for one dataset file, term by term (Hartree and
//! exchange-correlation, engine against direct integration): `nonspherical FILE.parquet`.
use mandacaru_math::Context;
use mandacaru_paw::{record::PawDataset, validate::nonspherical};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let ctx = Context::new(Some(2), 3usize << 30)?;
    let ds = PawDataset::read(&ctx, std::path::Path::new(&a[1]))?;
    let t = std::time::Instant::now();
    for r in nonspherical::check(&ctx, &ds)? {
        println!("{}", r.label);
        let by: Vec<String> = r
            .hartree_numeric_by_l
            .iter()
            .map(|(l, e)| format!("L={l}: {:.9}", e))
            .collect();
        println!("  Hartree numeric {:.9} Ha ({}), engine {:.9}, residue {:.3e} Ha (extrapolation of the numeric {:.1e})", r.hartree_numeric(), by.join(", "), r.hartree_engine, r.hartree_residue(), r.hartree_extrapolation);
        println!("  xc  AE {:.9}  smooth {:.9}  numeric {:.9} | engine(17) {:.9}  engine(47) {:.9} | implementation {:.3e}  quadrature {:.3e} Ha", r.xc_ae, r.xc_smooth, r.xc_numeric(), r.xc_engine, r.xc_engine_fine, r.xc_implementation(), r.xc_quadrature());
    }
    println!("{:.1}s", t.elapsed().as_secs_f64());
    Ok(())
}
