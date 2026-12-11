//! Struve functions `H_ν(x)` and modified Struve functions `L_ν(x)` of real
//! order and real argument.
//!
//! Written for this crate from DLMF chapter 11; no code was ported:
//!
//! - the power series 11.2.1 and 11.2.2, summed as long as the cancellation
//!   they suffer (estimated from their largest term) keeps the result within
//!   `16 ε`; `L_ν` has positive terms for `ν > −3/2` and never cancels;
//! - for larger `x`, `H_ν(x) = Y_ν(x) + I_ν(x)` (11.5.2), with
//!   `I_ν(x) = 2(x/2)^ν/(√π Γ(ν+1/2)) ∫₀^∞ e^{−xt} (1+t²)^{ν−1/2} dt`, a
//!   positive, non-oscillatory integral evaluated by adaptive Gauss–Kronrod
//!   quadrature, and `Y_ν` from the crate's real-order Bessel functions;
//! - where both cancel (`x` near `ν`, `ν > 1/2`), the finite integral 11.5.1,
//!   split at the zeros of `sin(xt)`.
//!
//! # Domain
//!
//! `x ≥ 0` for every real `ν`. For integer `ν`, negative `x` follows from
//! `H_ν(−x) = (−1)^{ν+1} H_ν(x)` (and the same for `L_ν`); for non-integer `ν`
//! the functions are complex there and NaN is returned, as in SciPy. At
//! `x = 0` the value is `0` for `ν > −1`, `2/π` for `ν = −1`, and NaN below.
//!
//! # Accuracy
//!
//! The prefactor `(x/2)^{ν+1}/Γ(ν+3/2)` is formed as `exp` of a sum of
//! logarithms, so the relative error grows with their size, about
//! `|ν ln(x/ν)| ε`. Against the mpmath table in `tests/reference/struve.tsv`
//! the median relative error is `1e-15`, the maximum `6.6e-14` for `|ν| ≤ 50`
//! and `3.7e-13` at `ν = 300` (SciPy 1.18.1: `3.0e-13` on the same points).
//!
//! # Iteration cap and tolerance
//!
//! Each series stops when a term falls below `ε/4` of the sum, after at most
//! 100 000 terms; the quadrature uses a relative tolerance of `ε` and at most
//! 10 000 subintervals. The `*_checked` forms return
//! [`SpecialError::NoConvergence`] when a cap is reached.

use crate::SpecialError;
use crate::bessel::{bessel_jy, sin_pi};
use crate::error::iteration_cap;
use crate::numerics::{integrate, log_gamma_complex};
use num_complex::Complex64;
use std::f64::consts::PI;

const FAMILY: &str = "struve";
const MAX_TERMS: usize = 100_000;
const MAX_INTERVALS: usize = 10_000;

/// `(ln|Γ(z)|, sign Γ(z))` for real `z` that is not a pole.
pub(crate) fn log_gamma_signed(z: f64) -> (f64, f64) {
    if z > 0.0 {
        return (log_gamma_complex(Complex64::new(z, 0.0)).re, 1.0);
    }
    // Γ(z) = π / (sin(πz) Γ(1 − z)).
    let s = sin_pi(z);
    let (lg, _) = log_gamma_signed(1.0 - z);
    (PI.ln() - s.abs().ln() - lg, s.signum())
}

fn is_nonpositive_integer(z: f64) -> bool {
    z <= 0.0 && z == z.round()
}

/// `Σ_{k≥k₀} s^k (x/2)^{2k+ν+1} / (Γ(k+3/2) Γ(k+ν+3/2))`, `s = −1` for `H`,
/// `+1` for `L`, with an estimate of its relative rounding error.
/// `k₀` skips the leading terms where `1/Γ(k+ν+3/2) = 0`.
fn series(nu: f64, x: f64, sign: f64) -> Result<(f64, f64), SpecialError> {
    let shift = nu + 1.5;
    let k0 = if is_nonpositive_integer(shift) {
        (1.0 - shift) as usize
    } else {
        0
    };
    let k0f = k0 as f64;
    let half_x = 0.5 * x;
    let (lg1, s1) = log_gamma_signed(k0f + 1.5);
    let (lg2, s2) = log_gamma_signed(k0f + shift);
    let log_first = (2.0 * k0f + nu + 1.0) * half_x.ln() - lg1 - lg2;
    let first_sign = s1 * s2 * if k0 % 2 == 1 { sign } else { 1.0 };
    // Sum the terms relative to the first one, then scale.
    let q = half_x * half_x;
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    let mut largest = 1.0_f64;
    let cap = iteration_cap(MAX_TERMS);
    for i in 0..cap {
        let k = k0f + i as f64;
        term *= sign * q / ((k + 1.5) * (k + shift));
        sum += term;
        largest = largest.max(term.abs());
        if term.abs() <= 0.25 * f64::EPSILON * sum.abs() && k + 1.5 > half_x {
            let value = first_sign * sum.signum() * (log_first + sum.abs().ln()).exp();
            let error = 2.0 * f64::EPSILON * largest / sum.abs();
            return Ok((value, error));
        }
    }
    Err(SpecialError::no_convergence(FAMILY, cap))
}

/// `I_ν(x) = H_ν(x) − Y_ν(x)` by DLMF 11.5.2, for `x > 0`.
fn h_minus_y(nu: f64, x: f64) -> Result<f64, SpecialError> {
    if is_nonpositive_integer(nu + 0.5) {
        return Ok(0.0);
    }
    // With s = x t: I = 2(x/2)^ν/(√π Γ(ν+1/2) x) ∫₀^∞ e^{−s} (1 + s²/x²)^{ν−1/2} ds.
    // The exponent of the integrand is scaled by its maximum m.
    let exponent = |s: f64| -s + (nu - 0.5) * (s / x).mul_add(s / x, 1.0).ln();
    let s_peak = if nu > 0.5 && nu - 0.5 > x {
        // d/ds: −1 + (ν − 1/2) 2s / (x² + s²) = 0 at the larger root.
        let a = nu - 0.5;
        a + (a * a - x * x).max(0.0).sqrt()
    } else {
        0.0
    };
    let m = exponent(s_peak);
    let mut upper = s_peak + 64.0;
    while exponent(upper) - m > -45.0 {
        upper *= 2.0;
    }
    let mut points = vec![0.0];
    if s_peak > 0.0 {
        points.push(s_peak);
    }
    points.push(upper);
    let mut integral = 0.0;
    for window in points.windows(2) {
        integral += integrate(
            |s| (exponent(s) - m).exp(),
            window[0],
            window[1],
            f64::EPSILON,
            MAX_INTERVALS,
            FAMILY,
        )?;
    }
    let (lg, sg) = log_gamma_signed(nu + 0.5);
    let log_prefactor = 2f64.ln() + nu * (0.5 * x).ln() - 0.5 * PI.ln() - lg - x.ln();
    Ok(sg * (log_prefactor + m + integral.ln()).exp())
}

fn integer_parity(nu: f64, x: f64) -> Option<f64> {
    if x >= 0.0 {
        return Some(1.0);
    }
    if nu != nu.round() {
        return None;
    }
    // (−1)^{ν+1}
    Some(if (nu + 1.0).rem_euclid(2.0) == 0.0 {
        1.0
    } else {
        -1.0
    })
}

fn at_zero(nu: f64) -> f64 {
    if nu > -1.0 {
        0.0
    } else if nu == -1.0 {
        2.0 / PI
    } else {
        f64::NAN
    }
}

/// Struve function `H_ν(x)`, reporting non-convergence.
///
/// # Errors
///
/// [`SpecialError::NoConvergence`] if a series, the quadrature or the
/// underlying Bessel evaluation reaches its iteration cap.
///
/// # Examples
///
/// ```
/// use few_special_functions::struve::struve_h_checked;
///
/// // H_{1/2}(x) = √(2/(πx)) (1 − cos x).
/// let x: f64 = 2.0;
/// let exact = (2.0 / (std::f64::consts::PI * x)).sqrt() * (1.0 - x.cos());
/// assert!((struve_h_checked(0.5, x).unwrap() - exact).abs() < 1e-15);
/// ```
pub fn struve_h_checked(nu: f64, x: f64) -> Result<f64, SpecialError> {
    if nu.is_nan() || x.is_nan() || nu.is_infinite() {
        return Ok(f64::NAN);
    }
    let Some(parity) = integer_parity(nu, x) else {
        return Ok(f64::NAN);
    };
    let x = x.abs();
    if x == 0.0 {
        return Ok(parity * at_zero(nu));
    }
    if x.is_infinite() {
        // Y_ν → 0 and H_ν − Y_ν ~ (x/2)^{ν−1}/(√π Γ(ν+1/2)) (DLMF 11.6.1).
        return Ok(parity
            * if nu < 1.0 {
                0.0
            } else if nu == 1.0 {
                2.0 / PI
            } else {
                f64::INFINITY
            });
    }
    // Three routes, chosen by their estimated rounding error relative to H:
    // the series (cancellation by its largest term), Y + I (cancellation of
    // Y against I) and, for ν > 1/2, the finite integral 11.5.1.
    let mut best = (f64::NAN, f64::INFINITY);
    if x <= 40.0_f64.max(nu) || x * x <= 8.0 * (nu + 1.5).max(0.0) {
        let (value, error) = series(nu, x, -1.0)?;
        if error <= 16.0 * f64::EPSILON || !value.is_finite() {
            return Ok(parity * value);
        }
        best = (value, error);
    }
    let (_, y) = bessel_jy(nu, x)?;
    // For large ν the quadrature may not reach ε; 11.5.1 then takes over.
    match h_minus_y(nu, x) {
        Ok(i) => {
            let value = y + i;
            let error = 8.0 * f64::EPSILON * (y.abs() + i.abs()) / value.abs();
            if error < best.1 {
                best = (value, error);
            }
        }
        Err(error) if nu <= 0.5 => return Err(error),
        Err(_) => {}
    }
    if best.1 > 16.0 * f64::EPSILON && nu > 0.5 {
        return Ok(parity * finite_integral(nu, x)?);
    }
    Ok(parity * best.0)
}

/// `H_ν(x) = 2(x/2)^ν/(√π Γ(ν+1/2)) ∫₀¹ (1−t²)^{ν−1/2} sin(xt) dt`
/// (DLMF 11.5.1), for `ν > 1/2`, split at the zeros of `sin(xt)`.
fn finite_integral(nu: f64, x: f64) -> Result<f64, SpecialError> {
    let mut points = vec![0.0];
    let half_periods = (x / PI).floor() as usize;
    points.extend((1..=half_periods).map(|j| j as f64 * PI / x));
    points.push(1.0);
    let mut integral = 0.0;
    for window in points.windows(2) {
        integral += integrate(
            |t| ((nu - 0.5) * (-t * t).ln_1p()).exp() * (x * t).sin(),
            window[0],
            window[1],
            f64::EPSILON,
            MAX_INTERVALS,
            FAMILY,
        )?;
    }
    let (lg, sg) = log_gamma_signed(nu + 0.5);
    let log_prefactor = 2f64.ln() + nu * (0.5 * x).ln() - 0.5 * PI.ln() - lg;
    Ok(sg * integral.signum() * (log_prefactor + integral.abs().ln()).exp())
}

/// Struve function `H_ν(x)` of real order and argument.
///
/// NaN outside the domain described in the [module documentation](self) and
/// where [`struve_h_checked`] reports non-convergence.
///
/// # Examples
///
/// ```
/// use few_special_functions::struve::struve_h;
///
/// // H_{-1/2}(x) = √(2/(πx)) sin x.
/// let x: f64 = 3.0;
/// let exact = (2.0 / (std::f64::consts::PI * x)).sqrt() * x.sin();
/// assert!((struve_h(-0.5, x) - exact).abs() < 1e-15);
/// ```
pub fn struve_h(nu: f64, x: f64) -> f64 {
    struve_h_checked(nu, x).unwrap_or(f64::NAN)
}

/// Modified Struve function `L_ν(x)`, reporting non-convergence.
///
/// # Errors
///
/// [`SpecialError::NoConvergence`] if the series reaches its term cap.
///
/// # Examples
///
/// ```
/// use few_special_functions::struve::struve_l_checked;
///
/// // L_{1/2}(x) = √(2/(πx)) (cosh x − 1).
/// let x: f64 = 2.0;
/// let exact = (2.0 / (std::f64::consts::PI * x)).sqrt() * (x.cosh() - 1.0);
/// assert!((struve_l_checked(0.5, x).unwrap() - exact).abs() < 1e-14);
/// ```
pub fn struve_l_checked(nu: f64, x: f64) -> Result<f64, SpecialError> {
    if nu.is_nan() || x.is_nan() || nu.is_infinite() {
        return Ok(f64::NAN);
    }
    let Some(parity) = integer_parity(nu, x) else {
        return Ok(f64::NAN);
    };
    let x = x.abs();
    if x == 0.0 {
        return Ok(parity * at_zero(nu));
    }
    if x.is_infinite() {
        return Ok(parity * f64::INFINITY);
    }
    let (value, _) = series(nu, x, 1.0)?;
    Ok(parity * value)
}

/// Modified Struve function `L_ν(x)` of real order and argument.
///
/// NaN outside the domain described in the [module documentation](self).
/// Overflows to infinity for `x` beyond about 710.
///
/// # Examples
///
/// ```
/// use few_special_functions::struve::struve_l;
///
/// // L_{-1/2}(x) = √(2/(πx)) sinh x.
/// let x: f64 = 1.5;
/// let exact = (2.0 / (std::f64::consts::PI * x)).sqrt() * x.sinh();
/// assert!((struve_l(-0.5, x) - exact).abs() < 1e-14);
/// ```
pub fn struve_l(nu: f64, x: f64) -> f64 {
    struve_l_checked(nu, x).unwrap_or(f64::NAN)
}
