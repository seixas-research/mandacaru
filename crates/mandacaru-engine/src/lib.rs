//! The calculation engine: the facade the interface calls. A calculation's request
//! is parsed and validated here once (`request`), against the one table of methods (`methods`),
//! with the messages written as the user reads them (`format`); whole calculations run from one
//! request in `session`, and the keyed lines of the run log's blocks are written in `run_log`.

pub mod bibliography;
pub mod embedding;
pub mod finite_size_state;
pub mod format;
pub mod methods;
pub mod plane_waves;
pub mod ranks;
pub mod request;
pub mod run_log;
pub mod session;
pub mod workflows;

/// A refused request, with the Python exception class the interface raises it as.
#[derive(Clone, Debug, PartialEq)]
pub enum RequestError {
    /// A value outside what the option accepts (`ValueError`).
    Value(String),
    /// A value of the wrong type (`TypeError`).
    Type(String),
    /// An error of the engine below (its own class).
    Engine(mandacaru_math::Error),
}

impl std::fmt::Display for RequestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RequestError::Value(m) | RequestError::Type(m) => f.write_str(m),
            RequestError::Engine(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for RequestError {}

impl From<mandacaru_math::Error> for RequestError {
    fn from(e: mandacaru_math::Error) -> Self {
        RequestError::Engine(e)
    }
}
