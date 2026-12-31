//! Dawson's integral D(x) = e^{-x²} ∫₀ˣ e^{t²} dt.
//!
//! Ported from `src/Dawson.jl` of FewSpecialFunctions.jl
//! (<https://github.com/MartinMikkelsen/FewSpecialFunctions.jl>, MIT license),
//! commit e787df3b36a238dfc2df3a4e14a603613cabbce0.
//! The Julia code is adapted from M. R. Zaghloul, *Numerical Algorithms* **95**,
//! 1291-1308 (2023), <https://doi.org/10.1007/s11075-023-01608-8>, and its
//! reference code <https://github.com/mofrehzaghloul/Dawson> (MIT license; the
//! notice is in `LICENSES/Dawson-MIT.txt`).
//!
//! The leading term 1/(2x) for large x is from that code. The rest of the range
//! is evaluated from polynomials computed for this crate from the definition by
//! `scripts/generate_dawson_coefficients.py`:
//!
//! - x ≤ 1: D(x)/x as a polynomial in x²;
//! - 1 < x < 5: D(x) on 16 equal intervals of x;
//! - x ≥ 5: x D(x) on 4 equal intervals of 1/x².

mod tables;

use crate::SpecialError;
use tables::{LARGE, MIDDLE, SMALL};

/// Lower end of the intervals in 1/x².
const LARGE_START: f64 = 5.0;

/// Threshold at or above which the leading asymptotic term 1/(2x) suffices.
fn dawson_asymptotic_start() -> f64 {
    1.0 / f64::EPSILON.sqrt()
}

/// D(x) for finite x > 0.
fn dawson_positive(x: f64) -> f64 {
    if x <= 1.0 {
        x * polynomial(&SMALL, x * x)
    } else if x < LARGE_START {
        piecewise(&MIDDLE, 4.0 * (x - 1.0))
    } else if x < dawson_asymptotic_start() {
        let inverse = 1.0 / x;
        inverse * piecewise(&LARGE, 100.0 * inverse * inverse)
    } else {
        1.0 / (x + x)
    }
}

/// The polynomial of interval `⌊position⌋`, at the position within it scaled
/// to [-1, 1].
fn piecewise<const N: usize, const M: usize>(table: &[[f64; N]; M], position: f64) -> f64 {
    let interval = (position as usize).min(M - 1);
    polynomial(&table[interval], 2.0 * (position - interval as f64) - 1.0)
}

/// Σ cₖ xᵏ, with the even and the odd powers summed separately.
fn polynomial<const N: usize>(coefficients: &[f64; N], x: f64) -> f64 {
    let square = x * x;
    let mut sums = [0.0; 2];
    for k in (0..N).rev() {
        sums[k % 2] = sums[k % 2] * square + coefficients[k];
    }
    sums[0] + x * sums[1]
}

/// Dawson's integral
///
/// ```text
/// D(x) = e^{-x²} ∫₀ˣ e^{t²} dt
/// ```
///
/// evaluated from piecewise polynomial approximations, and from the leading
/// asymptotic term 1/(2x) for large x.
///
/// `D` is an odd function; signed zeros, `NaN`, and `±∞` are propagated exactly
/// as in the Julia reference (`D(±∞) = ±0`).
///
/// # Examples
///
/// ```
/// use few_special_functions::dawson::dawson;
///
/// // D(1) ≈ 0.5380795069127684 (maximum of the integral)
/// assert!((dawson(1.0) - 0.5380795069127684).abs() < 1e-14);
/// assert_eq!(dawson(0.0), 0.0);
/// assert_eq!(dawson(-2.0), -dawson(2.0));
/// ```
pub fn dawson(x: f64) -> f64 {
    dawson_checked(x).unwrap_or(f64::NAN)
}

/// [`dawson`], reporting a numerical failure instead of returning NaN.
///
/// # Errors
///
/// None at present: no argument needs an iteration.
///
/// # Examples
///
/// ```
/// use few_special_functions::dawson::{dawson, dawson_checked};
///
/// assert_eq!(dawson_checked(1.0), Ok(dawson(1.0)));
/// ```
pub fn dawson_checked(x: f64) -> Result<f64, SpecialError> {
    if x.is_nan() {
        return Ok(x);
    }
    if x == 0.0 {
        return Ok(x); // preserves the sign of a signed zero
    }
    if x.is_infinite() {
        return Ok(1.0 / (x + x)); // D(±∞) = ±0
    }

    Ok(dawson_positive(x.abs()).copysign(x))
}
