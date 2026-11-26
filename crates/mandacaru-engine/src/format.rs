//! The text forms the user-facing messages print, written as the Python interface printed them
//! (`repr` of a string, `format(x, "g")` of a float), so a message moved into the engine reads
//! the same word for word.

/// `repr(s)` of a Python string: single quotes, or double quotes when the text holds a single
/// quote and no double one; backslashes, the quote and control characters escaped.
pub fn repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// `format(x, "g")`: six significant digits, trailing zeros dropped, the exponent form below
/// `1e-4` and from `1e6` on (`1e-05`, `1.5e+06`).
pub fn g(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0. { "inf".into() } else { "-inf".into() };
    }
    if x == 0. {
        return if x.is_sign_negative() {
            "-0".into()
        } else {
            "0".into()
        };
    }
    const P: i32 = 6;
    // The exponent after rounding to P significant digits.
    let scientific = format!("{:.*e}", (P - 1) as usize, x);
    let (mantissa, exponent) = scientific
        .split_once('e')
        .expect("Rust's exponent form has an `e`");
    let exponent: i32 = exponent.parse().expect("an integer exponent");
    if (-4..P).contains(&exponent) {
        let decimals = (P - 1 - exponent).max(0) as usize;
        strip(&format!("{x:.decimals$}"))
    } else {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", strip(mantissa), exponent.abs())
    }
}

/// Trailing zeros of a decimal fraction, and a bare point, removed.
fn strip(text: &str) -> String {
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        text.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g_prints_what_python_prints() {
        for (x, want) in [
            (1e-5, "1e-05"),
            (2.5e-5, "2.5e-05"),
            (1e-4, "0.0001"),
            (0.1, "0.1"),
            (1.0, "1"),
            (123456.0, "123456"),
            (1234567.0, "1.23457e+06"),
            (1e-12, "1e-12"),
            (-3.25, "-3.25"),
            (0.000123456789, "0.000123457"),
            (999999.5, "1e+06"),
            (0.0, "0"),
            (6.103515625e-05, "6.10352e-05"),
        ] {
            assert_eq!(g(x), want, "{x}");
        }
    }

    #[test]
    fn repr_quotes_as_python_does() {
        assert_eq!(repr("dft"), "'dft'");
        assert_eq!(repr("it's"), "\"it's\"");
        assert_eq!(repr("a\\b"), "'a\\\\b'");
    }
}
