//! TEMPORARY (deleted after use): list the columns of PAW parquet files with row counts and a checksum of the values.
//! `inspect_parquet FILE...` prints `name rows min max`, and the metadata keys with their text length.
use mandacaru_math::Context;
use mandacaru_parquet::read::read_table;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = Context::new(Some(2), 2usize << 30)?;
    for path in std::env::args().skip(1) {
        let table = read_table(&ctx, std::path::Path::new(&path))?;
        println!(
            "FILE {path} columns {} rows {}",
            table.columns.len(),
            table.num_rows()
        );
        for (name, col) in &table.columns {
            match col.as_f64() {
                Some(v) => {
                    let nz = v.iter().filter(|x| **x != 0.0).count();
                    let (lo, hi) = v
                        .iter()
                        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| {
                            (a.min(*x), b.max(*x))
                        });
                    println!(
                        "COL {name:34} double rows {:6} nonzero {:6} min {lo:.4e} max {hi:.4e}",
                        v.len(),
                        nz
                    );
                }
                None => println!("COL {name:34} utf8   rows {:6}", col.len()),
            }
        }
        for (k, v) in &table.metadata {
            println!("META {k:30} {} bytes", v.len());
        }
    }
    Ok(())
}
