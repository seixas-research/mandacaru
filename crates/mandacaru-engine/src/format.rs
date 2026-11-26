//! The text forms the user-facing messages and the run log print, written as the Python interface
//! printed them (`repr` of a string, `str` of a float or a bool, the format specifications `g`,
//! `.Ng`, `.Nf` and `.Ne`), so a message or a log line moved into the engine reads the same
//! character for character.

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

/// `str(b)` of a Python bool: `True` or `False`.
pub fn boolean(b: bool) -> &'static str {
    if b {
        "True"
    } else {
        "False"
    }
}

/// The text of a value that is not a finite number, as Python writes it (`nan`, `inf`, `-inf`),
/// or `None` for a finite one.
fn non_finite(x: f64) -> Option<String> {
    if x.is_nan() {
        Some("nan".into())
    } else if x.is_infinite() {
        Some(if x > 0. { "inf" } else { "-inf" }.into())
    } else {
        None
    }
}

/// `format(x, "g")`: six significant digits, trailing zeros dropped, the exponent form below
/// `1e-4` and from `1e6` on (`1e-05`, `1.5e+06`).
pub fn g(x: f64) -> String {
    general(x, 6)
}

/// `format(x, ".{precision}g")`: `precision` significant digits (a precision of zero is one),
/// trailing zeros and a bare point dropped, the exponent form below `1e-4` and from
/// `10^precision` on, with at least two exponent digits.
pub fn general(x: f64, precision: usize) -> String {
    if let Some(text) = non_finite(x) {
        return text;
    }
    let p = precision.max(1) as i32;
    if x == 0. {
        return if x.is_sign_negative() {
            "-0".into()
        } else {
            "0".into()
        };
    }
    // The exponent after rounding to p significant digits.
    let scientific = format!("{:.*e}", (p - 1) as usize, x);
    let (mantissa, exponent) = scientific
        .split_once('e')
        .expect("Rust's exponent form has an `e`");
    let exponent: i32 = exponent.parse().expect("an integer exponent");
    if (-4..p).contains(&exponent) {
        let decimals = (p - 1 - exponent).max(0) as usize;
        strip(&format!("{x:.decimals$}"))
    } else {
        format!("{}{}", strip(mantissa), exponent_text(exponent))
    }
}

/// `format(x, ".{decimals}f")`: fixed point, rounded half to even on the exact binary value as
/// Python rounds it.
pub fn fixed(x: f64, decimals: usize) -> String {
    non_finite(x).unwrap_or_else(|| format!("{x:.decimals$}"))
}

/// `format(x, ".{decimals}e")`: one digit, `decimals` decimals and a signed exponent of at least
/// two digits (`1.000e-06`, where Rust alone writes `1.000e-6`).
pub fn exponential(x: f64, decimals: usize) -> String {
    if let Some(text) = non_finite(x) {
        return text;
    }
    let text = format!("{x:.decimals$e}");
    let (mantissa, exponent) = text
        .split_once('e')
        .expect("Rust's exponent form has an `e`");
    format!(
        "{mantissa}{}",
        exponent_text(exponent.parse().expect("an integer exponent"))
    )
}

/// `str(x)` (and `repr(x)`) of a Python float: the shortest digits that read back as `x`, in
/// fixed point from `1e-4` up to `1e16` (with `.0` on an integral value) and in exponent form
/// outside it (`1e-05`, `1.5e+16`).
pub fn float(x: f64) -> String {
    if let Some(text) = non_finite(x) {
        return text;
    }
    // Rust's exponent form without a precision is the shortest round-trip representation.
    let text = format!("{x:e}");
    let (mantissa, exponent) = text
        .split_once('e')
        .expect("Rust's exponent form has an `e`");
    let exponent: i32 = exponent.parse().expect("an integer exponent");
    let (sign, mantissa) = match mantissa.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", mantissa),
    };
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    // Where the decimal point falls, counted from the first digit.
    let point = exponent + 1;
    if !(-4 < point && point <= 16) {
        let tail = &digits[1..];
        let fraction = if tail.is_empty() {
            String::new()
        } else {
            format!(".{tail}")
        };
        return format!(
            "{sign}{}{fraction}{}",
            &digits[..1],
            exponent_text(exponent)
        );
    }
    let length = digits.len() as i32;
    let body = if point <= 0 {
        format!("0.{}{digits}", "0".repeat((-point) as usize))
    } else if point >= length {
        format!("{digits}{}.0", "0".repeat((point - length) as usize))
    } else {
        let (whole, fraction) = digits.split_at(point as usize);
        format!("{whole}.{fraction}")
    };
    format!("{sign}{body}")
}

/// `e+NN` / `e-NN`: the exponent with its sign and at least two digits.
fn exponent_text(exponent: i32) -> String {
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("e{sign}{:02}", exponent.unsigned_abs())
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

    // Every expected string below was printed by CPython 3.14 for the same value and
    // specification.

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
    fn general_takes_the_precision_python_takes() {
        for (x, p, want) in [
            (0.0036749322175655, 6, "0.00367493"),
            (0.003674932217565499, 10, "0.003674932218"),
            (0.3416558442745723, 10, "0.3416558443"),
            (1.2345678901234568e17, 10, "1.23456789e+17"),
            (5e-324, 10, "4.940656458e-324"),
            (1e300, 10, "1e+300"),
            (-0.0, 10, "-0"),
            (0.125, 2, "0.12"),
            (0.375, 2, "0.38"),
            (2.5, 1, "2"),
            (2.5, 0, "2"),
            (1e16, 10, "1e+16"),
            (1234567890.0, 10, "1234567890"),
            (12345678901.0, 10, "1.23456789e+10"),
            (-1.8374661087827495e-05, 10, "-1.837466109e-05"),
            (f64::NAN, 10, "nan"),
            (f64::INFINITY, 10, "inf"),
            (f64::NEG_INFINITY, 6, "-inf"),
        ] {
            assert_eq!(general(x, p), want, "{x} .{p}g");
        }
    }

    #[test]
    fn fixed_rounds_ties_to_even_as_python_does() {
        for (x, d, want) in [
            (0.125, 2, "0.12"),
            (0.375, 2, "0.38"),
            (-0.125, 2, "-0.12"),
            (2.5, 0, "2"),
            (1.5, 0, "2"),
            (-0.0, 10, "-0.0000000000"),
            (0.0, 6, "0.000000"),
            (-27.211386245988, 10, "-27.2113862460"),
            (0.9999993814, 10, "0.9999993814"),
            (1e-7, 4, "0.0000"),
            (123456789012345680.0, 2, "123456789012345680.00"),
            (0.529177210903, 4, "0.5292"),
            (f64::NAN, 10, "nan"),
            (f64::INFINITY, 6, "inf"),
            (f64::NEG_INFINITY, 6, "-inf"),
        ] {
            assert_eq!(fixed(x, d), want, "{x} .{d}f");
        }
    }

    #[test]
    fn exponential_writes_two_exponent_digits_as_python_does() {
        for (x, d, want) in [
            (1e-6, 3, "1.000e-06"),
            (0.0, 3, "0.000e+00"),
            (-0.0, 3, "-0.000e+00"),
            (0.125, 3, "1.250e-01"),
            (2.5, 3, "2.500e+00"),
            (1.5e16, 3, "1.500e+16"),
            (1e300, 3, "1.000e+300"),
            (5e-324, 3, "4.941e-324"),
            (-2.4766e-13, 3, "-2.477e-13"),
            (1.0005, 3, "1.000e+00"),
            (1.0015, 3, "1.002e+00"),
            (f64::NAN, 3, "nan"),
            (f64::INFINITY, 3, "inf"),
            (f64::NEG_INFINITY, 3, "-inf"),
        ] {
            assert_eq!(exponential(x, d), want, "{x} .{d}e");
        }
    }

    #[test]
    fn float_is_python_str_of_a_float() {
        for (x, want) in [
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (1.0, "1.0"),
            (-2.0, "-2.0"),
            (0.1, "0.1"),
            (0.125, "0.125"),
            (0.3416558442745723, "0.3416558442745723"),
            (1e-4, "0.0001"),
            (1.5e-4, "0.00015"),
            (1e-5, "1e-05"),
            (1e-7, "1e-07"),
            (-2.5e-7, "-2.5e-07"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (1.5e16, "1.5e+16"),
            (123456789012345680.0, "1.2345678901234568e+17"),
            (1e300, "1e+300"),
            (5e-324, "5e-324"),
            (12345.678, "12345.678"),
            (f64::NAN, "nan"),
            (f64::INFINITY, "inf"),
            (f64::NEG_INFINITY, "-inf"),
        ] {
            assert_eq!(float(x), want, "{x:e}");
        }
    }

    #[test]
    fn a_bool_is_written_as_python_writes_it() {
        assert_eq!(boolean(true), "True");
        assert_eq!(boolean(false), "False");
    }

    #[test]
    fn repr_quotes_as_python_does() {
        assert_eq!(repr("dft"), "'dft'");
        assert_eq!(repr("it's"), "\"it's\"");
        assert_eq!(repr("a\\b"), "'a\\\\b'");
    }
}
