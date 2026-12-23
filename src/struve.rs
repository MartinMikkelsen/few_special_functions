//! Struve functions `H_ν(x)` and modified Struve functions `L_ν(x)` of real
//! order and real argument.
//!
//! Written for this crate from DLMF chapter 11; no code was ported:
//!
//! - the power series 11.2.1 and 11.2.2, summed as long as the cancellation
//!   they suffer (estimated from their largest term) keeps the result within
//!   `16 ε`; `L_ν` has positive terms for `ν > −3/2` and never cancels;
//! - for `ν < −3/2`, where the first terms of `L_ν` alternate,
//!   `L_ν(x) = I_{−ν}(x) − 2(x/2)^ν/(√π Γ(ν+1/2)) ∫₀^∞ (1+t²)^{ν−1/2} sin(xt) dt`
//!   (11.5.6), with the integral on a contour through its saddle point;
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
//! `x = 0` the value is the limit from the right: `0` for `ν > −1`, `2/π` for
//! `ν = −1`, and below that `±∞` with the sign of `Γ(ν + 3/2)`, except `0` at
//! `ν = −3/2, −5/2, …`, where the functions are Bessel functions of order
//! `−ν`. Results outside the range of `f64` are `±∞` or `0`.
//!
//! # Accuracy
//!
//! The prefactor `(x/2)^{ν+1}/Γ(ν+3/2)` is formed as `exp` of a sum of
//! logarithms, so the relative error grows with their size, about
//! `|ν ln(x/ν)| ε`. Next to a zero of `H_ν`, and of `L_ν` for `ν < −3/2`, the
//! error is absolute. Against the mpmath table in `tests/reference/struve.tsv`
//! the median relative error is `1e-15`, the maximum `6.6e-14` for `|ν| ≤ 50`
//! and `3.7e-13` at `ν = 300` (SciPy 1.18.1: `3.0e-13` on the same points).
//! For `100 < |ν| ≤ 10000` (`tests/reference/struve_large_order.tsv`) the
//! maximum is `1.4e-11`.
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

/// `sign · exp(log)`: a value that may lie outside the range of `f64`.
#[derive(Clone, Copy)]
struct Scaled {
    sign: f64,
    log: f64,
}

impl Scaled {
    fn new(sign: f64, value: f64, log_factor: f64) -> Self {
        Self {
            sign: sign * value.signum(),
            log: value.abs().ln() + log_factor,
        }
    }

    fn value(self) -> f64 {
        self.sign * self.log.exp()
    }

    /// `self + other`, and the estimated relative error of the sum when each
    /// operand has the relative error `ε`.
    fn add(self, other: Self) -> (Self, f64) {
        let top = self.log.max(other.log);
        if top == f64::NEG_INFINITY {
            return (self, 0.0);
        }
        let a = self.sign * (self.log - top).exp();
        let b = other.sign * (other.log - top).exp();
        let sum = a + b;
        let error = f64::EPSILON * (a.abs() + b.abs()) / sum.abs();
        (Self::new(1.0, sum, top), error)
    }
}

/// Sums `Σ_i t_i` with `t_0 = 1` and `t_{i+1} = ratio(i) t_i`, rescaled so
/// that no partial sum overflows. Stops at a term below `ε/4` of the sum once
/// `settled(i)` holds. Returns the sum as (value, logarithm of its scale) and
/// the largest term relative to the sum.
fn ratio_series(
    ratio: impl Fn(f64) -> f64,
    settled: impl Fn(f64) -> bool,
) -> Result<(f64, f64, f64), SpecialError> {
    const BIG: f64 = 1e250;
    let (mut term, mut sum, mut largest) = (1.0_f64, 1.0_f64, 1.0_f64);
    let mut log_scale = 0.0;
    let cap = iteration_cap(MAX_TERMS);
    for i in 0..cap {
        let i = i as f64;
        term *= ratio(i);
        sum += term;
        largest = largest.max(term.abs());
        if term.abs() <= 0.25 * f64::EPSILON * sum.abs() && settled(i) {
            return Ok((sum, log_scale, largest / sum.abs()));
        }
        if largest > BIG {
            term /= BIG;
            sum /= BIG;
            largest /= BIG;
            log_scale += BIG.ln();
        }
    }
    Err(SpecialError::no_convergence(FAMILY, cap))
}

/// `Σ_{k≥k₀} s^k (x/2)^{2k+ν+1} / (Γ(k+3/2) Γ(k+ν+3/2))`, `s = −1` for `H`,
/// `+1` for `L`, with an estimate of its relative rounding error.
/// `k₀` skips the leading terms where `1/Γ(k+ν+3/2) = 0`.
fn series(nu: f64, x: f64, sign: f64) -> Result<(f64, f64), SpecialError> {
    let shift = nu + 1.5;
    let k0 = if is_nonpositive_integer(shift) {
        1.0 - shift
    } else {
        0.0
    };
    let half_x = 0.5 * x;
    let (lg1, s1) = log_gamma_signed(k0 + 1.5);
    let (lg2, s2) = log_gamma_signed(k0 + shift);
    let log_first = (2.0 * k0 + nu + 1.0) * half_x.ln() - lg1 - lg2;
    let first_sign = s1 * s2 * if k0.rem_euclid(2.0) == 1.0 { sign } else { 1.0 };
    // Sum the terms relative to the first one, then scale. Below the pole of
    // Γ at k = −shift the terms can shrink and then grow again.
    let q = half_x * half_x;
    let (sum, log_scale, largest) = ratio_series(
        |i| sign * q / ((k0 + i + 1.5) * (k0 + i + shift)),
        |i| k0 + i + 1.5 > half_x && k0 + i + shift > 0.0,
    )?;
    let value = Scaled::new(first_sign, sum, log_first + log_scale).value();
    Ok((value, 2.0 * f64::EPSILON * largest))
}

/// `I_n(x) = Σ (x/2)^{2k+n} / (k! Γ(k+n+1))` (DLMF 10.25.2), `n ≥ 0`.
fn bessel_i(n: f64, x: f64) -> Result<Scaled, SpecialError> {
    let half_x = 0.5 * x;
    let q = half_x * half_x;
    let (sum, log_scale, _) =
        ratio_series(|i| q / ((i + 1.0) * (i + 1.0 + n)), |i| i + 1.0 > half_x)?;
    let log_first = n * half_x.ln() - log_gamma_signed(n + 1.0).0;
    Ok(Scaled::new(1.0, sum, log_first + log_scale))
}

/// `L_ν(x) = I_{−ν}(x) − 2(x/2)^ν/(√π Γ(ν+1/2)) S` for `ν < −3/2`, with
/// `S = ∫₀^∞ (1+t²)^{−a} sin(xt) dt`, `a = 1/2 − ν` (DLMF 11.5.6), and an
/// estimate of its relative rounding error.
///
/// `S = Im ∫ e^{ixt} (1+t²)^{−a} dt` is taken from 0 up the imaginary axis to
/// the saddle point `iσ`, `σ = x/(a + √(a²+x²)) < 1`, and then parallel to the
/// real axis. The first part is a positive integral of a decreasing function;
/// on the second the phase starts with a cubic term, so it is a small
/// correction. `S` itself does not cancel, unlike the integral over real `t`.
fn l_from_bessel_i(nu: f64, x: f64) -> Result<(f64, f64), SpecialError> {
    let a = 0.5 - nu;
    let sigma = x / (a + a.hypot(x));
    let on_axis = |v: f64| (-x * v - a * (-v * v).ln_1p()).exp();
    // The integrand falls from 1 at least as fast as exp(−xv/2).
    let near = sigma.min(4.0 / x);
    let far = sigma.min(90.0 / x);
    let mut integral = integrate(
        on_axis,
        0.0,
        near,
        f64::EPSILON * near,
        MAX_INTERVALS,
        FAMILY,
    )?;
    if far > near {
        let tolerance = f64::EPSILON * near;
        integral += integrate(on_axis, near, far, tolerance, MAX_INTERVALS, FAMILY)?;
    }
    // t = u + iσ: 1 + t² = d + u² + 2iσu with d = 1 − σ².
    let d = (1.0 - sigma) * (1.0 + sigma);
    let at_saddle = on_axis(sigma);
    let log_modulus = |u: f64| {
        let w = u * u / d;
        -0.5 * a * (w * (2.0 + w) + 4.0 * sigma * sigma * w / d).ln_1p()
    };
    let mut upper = (d / a).sqrt();
    while log_modulus(upper) > -45.0 {
        upper *= 1.5;
    }
    if at_saddle * upper > 0.25 * f64::EPSILON * integral {
        integral += at_saddle
            * integrate(
                |u| {
                    let phase = x * u - a * (2.0 * sigma * u).atan2(d + u * u);
                    log_modulus(u).exp() * phase.sin()
                },
                0.0,
                upper,
                f64::EPSILON * integral / at_saddle,
                MAX_INTERVALS,
                FAMILY,
            )?;
    }
    let (lg, sg) = log_gamma_signed(nu + 0.5);
    let log_prefactor = 2f64.ln() + nu * (0.5 * x).ln() - 0.5 * PI.ln() - lg;
    let (value, error) = bessel_i(-nu, x)?.add(Scaled::new(-sg, integral, log_prefactor));
    Ok((value.value(), 8.0 * error))
}

/// `I_ν(x) = H_ν(x) − Y_ν(x)` by DLMF 11.5.2, for `x > 0`.
fn h_minus_y(nu: f64, x: f64) -> Result<f64, SpecialError> {
    if is_nonpositive_integer(nu + 0.5) {
        return Ok(0.0);
    }
    // With s = x t: I = 2(x/2)^ν/(√π Γ(ν+1/2) x) ∫₀^∞ e^{−s} (1 + s²/x²)^{ν−1/2} ds.
    // The exponent of the integrand is scaled by its maximum m.
    let exponent = |s: f64| -s + (nu - 0.5) * ((s / x) * (s / x)).ln_1p();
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

/// The limit for `x → 0+`, from the first non-vanishing term of the series,
/// `(x/2)^{ν+1} / (Γ(3/2) Γ(ν+3/2))` unless `ν + 3/2` is a pole of `Γ`.
fn at_zero(nu: f64) -> f64 {
    if nu > -1.0 || is_nonpositive_integer(nu + 1.5) {
        0.0
    } else if nu == -1.0 {
        2.0 / PI
    } else {
        log_gamma_signed(nu + 1.5).1 * f64::INFINITY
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
        if error <= 16.0 * f64::EPSILON || (value.is_infinite() && error < 0.01) {
            return Ok(parity * value);
        }
        best = (value, error);
    }
    let (_, y) = bessel_jy(nu, x)?;
    // For large ν the quadrature may not reach ε; 11.5.1 then takes over.
    match h_minus_y(nu, x) {
        // I overflows and Y does not: x is beyond the region where they cancel.
        Ok(i) if nu > 0.0 && i.is_infinite() && y.is_finite() => return Ok(parity * i),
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
    let settled = best.1 <= 16.0 * f64::EPSILON; // false for NaN
    if x <= -nu && x > 40.0 && !settled {
        // Y and I overflow or cancel; the first −ν terms of the series have
        // one sign. (Where Y + I works it is preferred: the prefactor of the
        // series carries the error of its logarithm.)
        let (value, error) = series(nu, x, -1.0)?;
        if error < best.1 {
            best = (value, error);
        }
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
    if x > 1e4 && x > 2.0 * nu.abs() {
        // L_ν ~ I_|ν|, far beyond the range of f64 (and of the term cap).
        return Ok(parity * f64::INFINITY);
    }
    if nu >= -1.5 || is_nonpositive_integer(nu + 0.5) {
        // All terms are positive.
        return Ok(parity * series(nu, x, 1.0)?.0);
    }
    // The first terms alternate. Take the route with the smaller estimated error.
    let first = series(nu, x, 1.0)?;
    if first.1 <= 16.0 * f64::EPSILON {
        return Ok(parity * first.0);
    }
    let second = l_from_bessel_i(nu, x)?;
    Ok(parity
        * if second.1 < first.1 {
            second.0
        } else {
            first.0
        })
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
