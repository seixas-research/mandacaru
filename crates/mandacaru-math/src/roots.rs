//! Bracketed scalar root finding (Brent's method).
use crate::{Error, Real, Result};
use nalgebra::RealField;

/// Root of `f` in `[a, b]` by Brent's method with scipy's stopping rule,
/// `|x - x*| <= (xtol + rtol |x|) / 2`. The endpoints must bracket a sign change.
pub fn brent(
    f: impl FnMut(f64) -> Result<f64>,
    a: f64,
    b: f64,
    xtol: f64,
    rtol: f64,
    max_iterations: usize,
) -> Result<f64> {
    brent_in::<f64>(f, a, b, xtol, rtol, max_iterations)
}

/// [`brent`] in the arithmetic of `R`; the caller gives tolerances `R` resolves.
pub fn brent_in<R: Real>(
    mut f: impl FnMut(R) -> Result<R>,
    a: R,
    b: R,
    xtol: R,
    rtol: R,
    max_iterations: usize,
) -> Result<R> {
    let zero = R::ZERO;
    let (two, three) = (R::constant(2.), R::constant(3.));
    let (mut xpre, mut xcur) = (a, b);
    let (mut xblk, mut fblk) = (zero, zero);
    let (mut spre, mut scur) = (zero, zero);
    let mut fpre = f(xpre)?;
    let mut fcur = f(xcur)?;
    if fpre == zero {
        return Ok(xpre);
    }
    if fcur == zero {
        return Ok(xcur);
    }
    if fpre * fcur > zero {
        return Err(Error::Invalid("the root is not bracketed".into()));
    }
    for _ in 0..max_iterations {
        if fpre != zero && fcur != zero && fpre.is_sign_negative() != fcur.is_sign_negative() {
            xblk = xpre;
            fblk = fpre;
            spre = xcur - xpre;
            scur = spre;
        }
        if fblk.mag() < fcur.mag() {
            xpre = xcur;
            xcur = xblk;
            xblk = xpre;
            fpre = fcur;
            fcur = fblk;
            fblk = fpre;
        }
        let delta = (xtol + rtol * xcur.mag()) / two;
        let sbis = (xblk - xcur) / two;
        if fcur == zero || sbis.mag() < delta {
            return Ok(xcur);
        }
        if spre.mag() > delta && fcur.mag() < fpre.mag() {
            let stry = if xpre == xblk {
                -fcur * (xcur - xpre) / (fcur - fpre)
            } else {
                let dpre = (fpre - fcur) / (xpre - xcur);
                let dblk = (fblk - fcur) / (xblk - xcur);
                -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
            };
            if two * stry.mag() < RealField::min(spre.mag(), three * sbis.mag() - delta) {
                spre = scur;
                scur = stry;
            } else {
                spre = sbis;
                scur = sbis;
            }
        } else {
            spre = sbis;
            scur = sbis;
        }
        xpre = xcur;
        fpre = fcur;
        xcur += if scur.mag() > delta {
            scur
        } else if sbis > zero {
            delta
        } else {
            -delta
        };
        fcur = f(xcur)?;
    }
    Err(Error::Invalid("Brent iteration did not converge".into()))
}
