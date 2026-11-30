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

/// The references of an architecture-search run (`vasqa`, `valsqa` and their `subspace-` forms):
/// the keys of the method itself, and of its annealing schedule, in no particular order.
///
/// Every search method cites the variational ansatz, the ADAPT operator growth, the Metropolis
/// acceptance and the annealed temperature; a subspace objective adds the subspace-search VQE, a
/// learned method the graph network and the pairwise ranker, and a logarithmic `schedule` the
/// convergence theory of its inverse-logarithmic curve. Any other method returns nothing, and an
/// unknown `schedule` name is refused, as the search refuses it.
pub fn search_citations(
    method: Option<&str>,
    schedule: Option<&str>,
) -> mandacaru_math::Result<Vec<&'static str>> {
    use mandacaru_quantum::search::vasqa::Schedule;
    let schedule = schedule.map(Schedule::parse).transpose()?;
    let Some(capability) = method
        .and_then(|name| crate::methods::METHODS.iter().find(|m| m.name == name))
        .filter(|m| m.solver == "search")
    else {
        return Ok(Vec::new());
    };
    let mut keys = vec![
        "Peruzzo2014",
        "Grimsley2019",
        "Metropolis1953",
        "Hastings1970",
        "Kirkpatrick1983",
    ];
    if capability.objective == "subspace" {
        keys.push("Nakanishi2019");
    }
    if capability.learned {
        keys.extend(["Gilmer2017", "BradleyTerry1952"]);
    }
    if schedule == Some(Schedule::Logarithmic) {
        keys.extend(["Geman1984", "Hajek1988"]);
    }
    Ok(keys)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_search_key_is_in_the_database() {
        let raw = records_json();
        for method in ["vasqa", "valsqa", "subspace-vasqa", "subspace-valsqa"] {
            for key in search_citations(Some(method), Some("logarithmic")).unwrap() {
                assert!(
                    raw.contains(&format!("\"key\": \"{key}\"")),
                    "{method}: {key}"
                );
            }
        }
    }

    #[test]
    fn every_key_of_every_pool_is_in_the_database() {
        let raw = records_json();
        let names = mandacaru_quantum::pools::names();
        assert!(!names.is_empty());
        for name in names {
            let keys = mandacaru_quantum::pools::citations(name).unwrap();
            assert!(!keys.is_empty(), "pool {name} cites nothing");
            for key in keys {
                assert!(
                    raw.contains(&format!("\"key\": \"{key}\"")),
                    "pool {name}: {key}"
                );
            }
        }
    }

    #[test]
    fn a_logarithmic_schedule_adds_its_theory_to_every_search_method_and_only_then() {
        for method in ["vasqa", "valsqa", "subspace-vasqa", "subspace-valsqa"] {
            let plain = search_citations(Some(method), None).unwrap();
            let geometric = search_citations(Some(method), Some("geometric")).unwrap();
            let logarithmic = search_citations(Some(method), Some("logarithmic")).unwrap();
            assert_eq!(plain, geometric);
            assert!(plain.contains(&"Kirkpatrick1983"));
            assert!(!plain.contains(&"Geman1984") && !plain.contains(&"Hajek1988"));
            assert_eq!(logarithmic.len(), plain.len() + 2);
            assert!(logarithmic.contains(&"Geman1984") && logarithmic.contains(&"Hajek1988"));
        }
    }

    #[test]
    fn the_subspace_and_learned_forms_add_their_own_papers() {
        let keys = |name| search_citations(Some(name), None).unwrap();
        assert!(!keys("vasqa").contains(&"Nakanishi2019"));
        assert!(keys("subspace-vasqa").contains(&"Nakanishi2019"));
        assert!(!keys("subspace-vasqa").contains(&"Gilmer2017"));
        assert!(keys("valsqa").contains(&"BradleyTerry1952"));
        assert!(keys("subspace-valsqa").contains(&"Nakanishi2019"));
        assert!(keys("subspace-valsqa").contains(&"Gilmer2017"));
    }

    #[test]
    fn another_method_cites_nothing_here_and_an_unknown_schedule_is_refused() {
        assert!(search_citations(Some("vqe"), Some("logarithmic"))
            .unwrap()
            .is_empty());
        assert!(search_citations(None, None).unwrap().is_empty());
        assert!(search_citations(Some("vasqa"), Some("Logarithmic")).is_err());
        assert!(search_citations(Some("vqe"), Some("linear")).is_err());
    }

    #[test]
    fn embedded_bibliography_is_nonempty_json_array() {
        let raw = records_json().trim();
        assert!(raw.starts_with('[') && raw.ends_with(']'));
        assert!(raw.contains("\"Roothaan1951\""));
        assert!(raw.contains("\"Mandacaru\""));
        assert!(raw.contains("\"Bloechl1994\""));
    }
}
