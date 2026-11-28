//! Embedded bibliography database (`data/bibliography.json`).
//!
//! The citation records live in a single JSON data file embedded at compile time so wheel
//! packaging requires no extra data-file configuration and Python stays free of ~2.4k LOC
//! of static BibTeX strings.

/// Raw JSON array of bibliography records in canonical database order.
///
/// Each element is an object with keys:
/// `category` (`"algorithms" | "pools" | "mappings" | "bases" | "optimizers" | "codes"`),
/// `key`, `entry`, `note`, `verified`, and `topics`.
pub const RECORDS_JSON: &str = include_str!("../data/bibliography.json");

/// Return the embedded bibliography database as a JSON string.
pub fn records_json() -> &'static str {
    RECORDS_JSON
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_bibliography_is_nonempty_json_array() {
        let raw = records_json().trim();
        assert!(raw.starts_with('[') && raw.ends_with(']'));
        assert!(raw.contains("\"Roothaan1951\""));
        assert!(raw.contains("\"Mandacaru\""));
        assert!(raw.contains("\"Bloechl1994\""));
    }
}
