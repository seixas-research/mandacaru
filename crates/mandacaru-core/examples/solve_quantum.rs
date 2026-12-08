//! Run with `cargo run -p mandacaru-core --example solve_quantum -- CACHE [adapt]`.
use mandacaru_core::{persistence::Document, persistence::HAMILTONIAN};
use mandacaru_math::Context;
use mandacaru_quantum::SolveOptions;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: solve_quantum CACHE [adapt]")?;
    let context = Context::new(Some(1), 512 * 1024 * 1024)?;
    let problem = Document::read(&context, std::path::Path::new(&path), HAMILTONIAN)?
        .problem::<f64>(&context, true, false, true)?;
    let options = SolveOptions {
        adapt: std::env::args().nth(2).as_deref() == Some("adapt"),
        ..Default::default()
    };
    let result = problem.solve(&options, None)?;
    println!(
        "{}",
        serde_json::json!({"energy_ha":result.energy,"reference_ha":result.reference,"success":result.success,"message":result.message,"parameters":result.parameters,"operators":result.labels,"optimizer_steps":result.optimizer_steps,"num_evaluations":result.history.len(),"dimension":problem.register("the example").unwrap().len(),"memory_peak_bytes":context.memory_peak(),"elapsed_seconds":result.elapsed_seconds})
    );
    if !result.success {
        std::process::exit(1);
    }
    Ok(())
}
