//! Jahnke–Emden lambda function `Λ_ν(x) = Γ(ν+1) (2/x)^ν J_ν(x)` and its
//! derivative, for real order and argument.
//!
//! Written for this crate; no code was ported. `Λ_ν(x) = ₀F₁(; ν+1; −x²/4)`
//! (Jahnke & Emde, *Tables of Functions*, 1945; DLMF 10.16.9), so it is an even,
//! entire function of `x`, with `Λ_ν(0) = 1`, and
//! `Λ_ν'(x) = −x Λ_{ν+1}(x) / (2(ν+1))`.
//!
//! - The hypergeometric series is summed while its cancellation (estimated
//!   from its largest term) keeps the result within `16 ε`.
//! - Beyond that, `Γ(ν+1)(2/x)^ν` is formed from logarithms and multiplied by
//!   `J_ν(x)` from the crate's real-order Bessel functions.
//!
//! # Domain
//!
//! Every real `x` and every real `ν` except the negative integers, where
//! `Γ(ν+1)` has poles and NaN is returned. SciPy's `scipy.special.lmbda`
//! computes the same function (for `ν ≥ 0`, `x ≥ 0`) together with all orders
//! `ν − ⌊ν⌋, …, ν`.
//!
//! # Accuracy
//!
//! Near the zeros of `J_ν` the error is absolute, about `ε` times the size of
//! `Λ_ν` around them, rather than relative. Elsewhere it grows with the size
//! of the logarithms forming the prefactor, as for the Struve functions.
//!
//! # Iteration cap
//!
//! The series stops when a term falls below `ε/4` of the sum, after at most
//! 100 000 terms. The `*_checked` forms return
//! [`SpecialError::NoConvergence`] when a cap is reached.

use crate::SpecialError;
use crate::bessel::bessel_jy;
use crate::error::iteration_cap;
use crate::struve::log_gamma_signed;

const FAMILY: &str = "jahnke_emden";
const MAX_TERMS: usize = 100_000;

/// `₀F₁(; b; −x²/4)` with its estimated relative rounding error.
fn series(b: f64, x: f64) -> Result<(f64, f64), SpecialError> {
    let q = -0.25 * x * x;
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    let mut largest = 1.0_f64;
    let cap = iteration_cap(MAX_TERMS);
    for k in 0..cap {
        let kf = k as f64;
        term *= q / ((kf + 1.0) * (b + kf));
        sum += term;
        largest = largest.max(term.abs());
        if term.abs() <= 0.25 * f64::EPSILON * sum.abs() && (kf + 1.0) * (b + kf).abs() > -q {
            return Ok((sum, 2.0 * f64::EPSILON * largest / sum.abs()));
        }
    }
    Err(SpecialError::no_convergence(FAMILY, cap))
}

/// Jahnke–Emden lambda function `Λ_ν(x)`, reporting non-convergence.
///
/// # Errors
///
/// [`SpecialError::NoConvergence`] if the series or the Bessel evaluation
/// reaches its iteration cap.
///
/// # Examples
///
/// ```
/// use few_special_functions::jahnke_emden::lambda_checked;
///
/// // Λ_{1/2}(x) = sin(x)/x.
/// let x: f64 = 2.5;
/// assert!((lambda_checked(0.5, x).unwrap() - x.sin() / x).abs() < 1e-15);
/// ```
pub fn lambda_checked(nu: f64, x: f64) -> Result<f64, SpecialError> {
    if nu.is_nan() || x.is_nan() || nu.is_infinite() {
        return Ok(f64::NAN);
    }
    let b = nu + 1.0;
    if b <= 0.0 && b == b.round() {
        return Ok(f64::NAN);
    }
    let x = x.abs();
    if x == 0.0 {
        return Ok(1.0);
    }
    if x.is_infinite() {
        // Λ_ν(x) ~ x^{−ν−1/2}: tends to 0 for ν > −1/2 only.
        return Ok(if nu > -0.5 { 0.0 } else { f64::NAN });
    }
    // The largest term grows like e^x once x exceeds |ν+1|, so only smaller
    // x can pass the cancellation test.
    if x < 4.0 + b.abs() {
        let (value, error) = series(b, x)?;
        if error <= 16.0 * f64::EPSILON {
            return Ok(value);
        }
    }
    let (j, _) = bessel_jy(nu, x)?;
    let (lg, sg) = log_gamma_signed(b);
    Ok(sg * j * (lg + nu * (2.0 / x).ln()).exp())
}

/// Jahnke–Emden lambda function `Λ_ν(x) = Γ(ν+1) (2/x)^ν J_ν(x)`.
///
/// NaN outside the domain described in the [module documentation](self) and
/// where [`lambda_checked`] reports non-convergence.
///
/// # Examples
///
/// ```
/// use few_special_functions::jahnke_emden::lambda;
///
/// // Λ_{−1/2}(x) = cos x.
/// assert!((lambda(-0.5, 1.2) - 1.2_f64.cos()).abs() < 1e-15);
/// ```
pub fn lambda(nu: f64, x: f64) -> f64 {
    lambda_checked(nu, x).unwrap_or(f64::NAN)
}

/// Derivative `Λ_ν'(x) = −x Λ_{ν+1}(x) / (2(ν+1))`, reporting non-convergence.
///
/// # Errors
///
/// As [`lambda_checked`].
///
/// # Examples
///
/// ```
/// use few_special_functions::jahnke_emden::lambda_derivative_checked;
///
/// // d/dx cos x = −sin x.
/// let d = lambda_derivative_checked(-0.5, 0.8).unwrap();
/// assert!((d + 0.8_f64.sin()).abs() < 1e-15);
/// ```
pub fn lambda_derivative_checked(nu: f64, x: f64) -> Result<f64, SpecialError> {
    let b = nu + 1.0;
    if b <= 0.0 && b == b.round() {
        return Ok(f64::NAN);
    }
    if x == 0.0 {
        return Ok(if nu.is_nan() { f64::NAN } else { 0.0 });
    }
    if x.is_infinite() {
        // Λ_ν'(x) ~ x^{−ν−1/2}.
        return Ok(if nu > -0.5 { 0.0 } else { f64::NAN });
    }
    Ok(-0.5 * x / b * lambda_checked(b, x)?)
}

/// Derivative `Λ_ν'(x)` of the Jahnke–Emden lambda function.
///
/// NaN where [`lambda_derivative_checked`] fails or outside the domain.
///
/// # Examples
///
/// ```
/// use few_special_functions::jahnke_emden::lambda_derivative;
///
/// assert_eq!(lambda_derivative(1.0, 0.0), 0.0);
/// ```
pub fn lambda_derivative(nu: f64, x: f64) -> f64 {
    lambda_derivative_checked(nu, x).unwrap_or(f64::NAN)
}
