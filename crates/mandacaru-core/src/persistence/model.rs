//! The qubit-Hamiltonian document of a molecular [`Model`]: the molecular layer builds the model,
//! `persistence` writes it (JSON or Parquet), so the writers live here as an extension trait.
use super::{invalid, snapshot_table, Document, HAMILTONIAN};
use mandacaru_math::{Context, Result};
use mandacaru_molecular::real::MolecularReal;
use mandacaru_molecular::transform::Model;

/// The file forms of a molecular [`Model`]'s qubit Hamiltonian.
pub trait ModelDocument {
    /// The qubit-Hamiltonian document (terms and native term groups), validated.
    fn document(&self, ctx: &Context, mapping: &str) -> Result<Document>;
    /// [`ModelDocument::document`] written as JSON at `path`.
    fn save(&self, ctx: &Context, path: &std::path::Path, mapping: &str) -> Result<()>;
    /// The same document as Parquet, written atomically straight from the operator.
    fn save_parquet(
        &self,
        ctx: &Context,
        path: &std::path::Path,
        mapping: &str,
        codec: mandacaru_parquet::Codec,
    ) -> Result<()>;
}

/// The numbers of the file leave the scalar of the model as the `f64` the JSON and Parquet formats
/// hold (the outside interface: `report`).
impl<R: MolecularReal> ModelDocument for Model<R> {
    /// The qubit-Hamiltonian document of this model (terms and native term
    /// groups), validated, without a JSON text in between.
    fn document(&self, ctx: &Context, mapping: &str) -> Result<Document> {
        let operator = self.operator(ctx, mapping)?;
        let terms: Vec<_> = operator
            .labels()
            .into_iter()
            .map(|(s, c)| serde_json::json!([s, c.re.report(), c.im.report()]))
            .collect();
        let groups:Vec<_>=operator.decomposition.iter().map(|g|serde_json::json!({"num_qubits":g.n,"terms":g.labels().into_iter().map(|(s,c)|serde_json::json!([s,c.re.report(),c.im.report()])).collect::<Vec<_>>()})).collect();
        let mut value = serde_json::json!({"format":"mandacaru-qubit-hamiltonian","version":1 + u64::from(self.spinor),"num_qubits":operator.n,"mapping":mapping,"num_particles":self.particles,"n_spatial_orbitals":self.m,"metadata":{"energy_unit":"Ha","source_engine":"rust","groups":groups},"terms":terms});
        if self.spinor {
            value["metadata"]["spinor"] = true.into();
        }
        if let Some(record) = self.two_body_record() {
            value["metadata"]["two_body"] = record;
        }
        Document::from_value(ctx, value, HAMILTONIAN)
    }
    fn save(&self, ctx: &Context, path: &std::path::Path, mapping: &str) -> Result<()> {
        self.document(ctx, mapping)?.save(path)
    }
    /// Writes the same document as Parquet, atomically, straight from the
    /// operator: no JSON payload is built, so the memory is the term list and
    /// the three columns, not a JSON tree of every term (twice, with the
    /// groups). The file equals `document(..).save_parquet(..)`.
    fn save_parquet(
        &self,
        ctx: &Context,
        path: &std::path::Path,
        mapping: &str,
        codec: mandacaru_parquet::Codec,
    ) -> Result<()> {
        use std::fmt::Write as _;
        let operator = self.operator(ctx, mapping)?;
        let text = |label: &str, c: &num_complex::Complex<R>| {
            serde_json::to_string(&(label, c.re.report(), c.im.report()))
                .map_err(|e| invalid(e.to_string()))
        };
        // Compact JSON of {"energy_unit","groups","source_engine"}, keys in
        // the order serde_json gives a map.
        let mut metadata_json = String::from(r#"{"energy_unit":"Ha","groups":["#);
        for (i, group) in operator.decomposition.iter().enumerate() {
            if i > 0 {
                metadata_json.push(',');
            }
            write!(metadata_json, r#"{{"num_qubits":{},"terms":["#, group.n)
                .map_err(|e| invalid(e.to_string()))?;
            for (j, (label, c)) in group.labels().into_iter().enumerate() {
                if !c.re.report().is_finite() || !c.im.report().is_finite() {
                    return Err(invalid("real coefficient must be finite"));
                }
                if j > 0 {
                    metadata_json.push(',');
                }
                metadata_json.push_str(&text(&label, &c)?);
            }
            metadata_json.push_str("]}");
        }
        metadata_json.push_str(r#"],"source_engine":"rust""#);
        if self.spinor {
            metadata_json.push_str(r#","spinor":true"#);
        }
        if let Some(record) = self.two_body_record() {
            metadata_json.push_str(r#","two_body":"#);
            metadata_json
                .push_str(&serde_json::to_string(&record).map_err(|e| invalid(e.to_string()))?);
        }
        metadata_json.push('}');
        let terms = operator
            .labels()
            .into_iter()
            .map(|(label, c)| (label, c.re.report(), c.im.report()))
            .collect();
        let table = snapshot_table::table_from_terms(
            ctx,
            &snapshot_table::TermsHeader {
                num_qubits: operator.n,
                mapping,
                num_particles: Some(self.particles),
                n_spatial_orbitals: Some(self.m),
                spinor: self.spinor,
                metadata_json,
            },
            terms,
        )?;
        mandacaru_parquet::write_table(
            ctx,
            path,
            &table,
            &mandacaru_parquet::WriteOptions {
                codec,
                ..mandacaru_parquet::WriteOptions::default()
            },
        )
    }
}
