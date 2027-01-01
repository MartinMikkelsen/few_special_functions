//! Whittaker M and W functions on the principal complex branch.
//!
//! Ported from `src/Whittaker.jl` of FewSpecialFunctions.jl
//! (<https://github.com/MartinMikkelsen/FewSpecialFunctions.jl>, MIT license),
//! commit b909e7b22696e942762f800ddad34a70d5b9d51d.
//! The Julia code follows DLMF 13.14.2–3, 13.14.33 and 13.19.3, and
//! I. J. Thompson and A. R. Barnett, J. Comput. Phys. 64, 490 (1986),
//! <https://doi.org/10.1016/0021-9991(86)90046-X>. The real-argument `W`
//! (integral representation, terminating series) and the methods that `W` shares
//! for real and complex arguments (connection formula, integration of Kummer's
//! equation, κ-recurrence; DLMF sections 13.2, 13.3 and 13.14–13.18) are written
//! for this crate.
//!
//! # Iteration caps and tolerances
//!
//! | Method | Stops when | Cap |
//! |---|---|---|
//! | Kummer series for `M` | term below `4 ε max(1, \|sum\|)` | 100 000 terms |
//! | Radial Runge–Kutta propagation for `M` (`\|z\| > 10` off the positive axis) | fixed step 0.002 | 10⁷ steps (`\|z\|` up to about 20 000) |
//! | Taylor integration of Kummer's equation for `W` | term below `ε/4` of the sum | 10⁶ steps of 500 terms |
//! | Quadrature of the integral representation of `W` | absolute error `1e-15` of an O(1) integrand | 20 000 subintervals |
//! | Recurrence in `κ` for `W` | after `⌈κ − µ − 1/2⌉` steps | 1 000 steps, then not used |
//!
//! Reaching a cap gives [`SpecialError::NoConvergence`] from the `*_checked`
//! functions and NaN from the others. For `M` and `M'`, and for `W` and `W'`,
//! they also give [`SpecialError::LossOfAccuracy`] and NaN when the available
//! Kummer paths or the Whittaker methods estimate that few or no digits would
//! be correct.
//!
//! The large-`z` asymptotic series are summed until a term falls below `ε/16` of
//! the sum; where the terms start to grow, or 1 000 terms are not enough, another
//! method is used instead. The terminating series of `W` is summed exactly for
//! orders up to 1 000, but only where its terms do not cancel.

use crate::SpecialError;
use crate::error::iteration_cap;
use crate::numerics::{
    ErrorGrowth, KUMMER_ESTIMATE_TIE_FACTOR, MAX_KUMMER_LOSS, accurate_next_to_zero, cancels,
    gamma_complex, integrate, integrate_power_singularity, is_nonpositive_integer,
    kummer_m_estimate, kummer_m_series, kummer_m_terms_may_cancel, log_gamma_complex,
    reciprocal_gamma, reciprocal_gamma_offset, tricomi_u_with_loss,
};
use num_complex::Complex64;
use std::f64::consts::PI;

const FAMILY: &str = "whittaker";
/// Terms of the large-`z` asymptotic series tried before another method.
const ASYMPTOTIC_TERMS: usize = 1000;
/// Largest order of the terminating series of `W`.
const MAX_TERMINATING_ORDER: usize = 1000;
/// Cap on the Runge–Kutta steps of the radial propagation.
const MAX_PROPAGATION_STEPS: usize = 10_000_000;
/// Step of the radial propagation.
const PROPAGATION_STEP: f64 = 0.002;
/// Cap on the subintervals of the quadrature of the integral representation.
const MAX_QUADRATURE_INTERVALS: usize = 20_000;
/// Cap on the steps of the recurrence in `kappa`.
const MAX_RECURRENCE_STEPS: usize = 1000;
/// Peak-term-to-value ratio above which a cancelling direct Kummer sum may lose digits.
const MAX_M_SERIES_LOSS: f64 = 1024.0;
/// Maximum estimated loss accepted for Whittaker M and its derivative.
/// A stricter limit leaves margin for conditioning not captured by a single
/// Kummer series' term-size estimate. It is also the point where an alternate
/// Kummer method is tried before rejecting the direct sum.
const MAX_WHITTAKER_M_LOSS: f64 = 1e12;
/// Loss up to which the Kummer formula for M at large negative `z` is used
/// without trying the slower [`propagate_m`], whose relative error is seldom
/// below `1e-10`.
const MAX_LARGE_M_FORMULA_LOSS: f64 = 1e5;
/// Largest estimated loss accepted from [`propagate_m`]. Once the error is as
/// large as M, the integration follows another solution and the estimate stops
/// growing, at about `1e12`; the limit must stay well below that.
const MAX_PROPAGATION_LOSS: f64 = 1e9;
/// Bound for the omitted algebraic branch of the Whittaker M asymptotic form.
const MAX_M_ASYMPTOTIC_SECONDARY: f64 = 1e-14;

const NAN: Complex64 = Complex64::new(f64::NAN, f64::NAN);

fn finite(z: Complex64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

fn is_integer(z: Complex64) -> bool {
    z.im == 0.0 && z.re == z.re.round()
}

/// Whether the complex functions cover these arguments: all finite, `z != 0`,
/// and for M no parameter pole at a negative integer `2 mu`.
fn in_complex_domain(kappa: Complex64, mu: Complex64, z: Complex64, is_m: bool) -> bool {
    if !(finite(kappa) && finite(mu) && finite(z)) || z == Complex64::new(0.0, 0.0) {
        return false;
    }
    let twice_mu = 2.0 * mu.re;
    !(is_m && mu.im == 0.0 && twice_mu <= -1.0 && twice_mu == twice_mu.round())
}

/// Whether the real functions cover these arguments: all finite and `z > 0`.
fn in_real_domain(kappa: f64, mu: f64, z: f64) -> bool {
    kappa.is_finite() && mu.is_finite() && z.is_finite() && z > 0.0
}

fn m_asymptotic(kappa: Complex64, mu: Complex64, z: Complex64) -> Option<Complex64> {
    let a = mu - kappa + 0.5;
    let b = 2.0 * mu + 1.0;
    let mut term = Complex64::new(1.0, 0.0);
    let mut sum = term;
    for n in 1..=ASYMPTOTIC_TERMS {
        let previous = (n - 1) as f64;
        let next = term * (b - a + previous) * (1.0 - a + previous) / (n as f64 * z);
        if next.norm() > term.norm() {
            return None;
        }
        sum += next;
        term = next;
        if term.norm() <= f64::EPSILON * sum.norm() / 16.0 {
            let scale =
                (z / 2.0 - kappa * z.ln() + log_gamma_complex(b) - log_gamma_complex(a)).exp();
            return Some(scale * sum);
        }
    }
    None
}

/// `1/2 + mu - kappa` as the rounded sum and its rounding error.
///
/// Next to a nonpositive integer, `1/Γ` of this and the factors of the Kummer
/// series after the one next to zero are proportional to the distance from that
/// integer, so there the rounding error is not negligible.
fn half_plus_difference(mu: Complex64, kappa: Complex64) -> (Complex64, Complex64) {
    let two_sum = |x: f64, y: f64| {
        let sum = x + y;
        let y_part = sum - x;
        (sum, (x - (sum - y_part)) + (y - y_part))
    };
    let (half_plus_mu, error_1) = two_sum(0.5, mu.re);
    let (re, error_2) = two_sum(half_plus_mu, -kappa.re);
    let (im, error_im) = two_sum(mu.im, -kappa.im);
    let error = Complex64::new(error_1 + error_2, error_im);
    let sum = Complex64::new(re, im);
    // Renormalized, so that the error is not larger than half an ulp of the sum.
    let rounded = sum + error;
    (rounded, error - (rounded - sum))
}

/// Whether the algebraic branch omitted by [`m_asymptotic`] is negligible.
///
/// Its leading ratio to the exponential branch is
/// `exp(-z + 2 kappa log(z)) Gamma(a) / Gamma(b-a)`, with the phase factor
/// `exp(±i pi a)`. Use the larger phase magnitude so this test is conservative
/// in either half-plane.
fn m_asymptotic_secondary_is_small(kappa: Complex64, mu: Complex64, z: Complex64) -> bool {
    let (a, a_error) = half_plus_difference(mu, kappa);
    let (b_minus_a, b_minus_a_error) = half_plus_difference(mu, -kappa);
    let a = a + a_error;
    let b_minus_a = b_minus_a + b_minus_a_error;
    let log_ratio = -z + 2.0 * kappa * z.ln() + log_gamma_complex(a) - log_gamma_complex(b_minus_a);
    finite(log_ratio) && log_ratio.re + PI * a.im.abs() < MAX_M_ASYMPTOTIC_SECONDARY.ln()
}

/// Whether a parameter from [`half_plus_difference`] makes the Kummer series of
/// `z` a polynomial. For `|z| > 10` this allows for its rounding error: the
/// methods for other parameters would lose the polynomial there, as it can be
/// exponentially smaller than their intermediate values.
fn terminates((parameter, error): (Complex64, Complex64), z: Complex64) -> bool {
    is_nonpositive_integer(parameter) && (error == Complex64::new(0.0, 0.0) || z.norm() > 10.0)
}

/// Whether M is `exp(-z/2)` or `exp(z/2)` times `z^(mu+1/2)` and a polynomial.
fn m_is_polynomial(kappa: Complex64, mu: Complex64, z: Complex64) -> bool {
    terminates(half_plus_difference(mu, kappa), z)
        || terminates(half_plus_difference(mu, -kappa), z)
}

/// A value and an absolute scale used to estimate relative loss. For a direct
/// series this is the larger of its largest term's magnitude and the sum's
/// magnitude; other methods may use an absolute error scale instead.
#[derive(Clone, Copy)]
struct Estimate {
    value: Complex64,
    size: f64,
}

impl Estimate {
    fn with_loss(value: Complex64, loss: f64) -> Self {
        Self {
            value,
            size: loss * value.norm(),
        }
    }

    /// The size relative to the value; infinite if either is not finite.
    fn loss(&self) -> f64 {
        let loss = self.size / self.value.norm();
        if finite(self.value) && loss.is_finite() {
            loss
        } else {
            f64::INFINITY
        }
    }
}

impl std::ops::Add for Estimate {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self {
            value: self.value + other.value,
            size: self.size + other.size,
        }
    }
}

impl std::ops::Mul<Estimate> for Complex64 {
    type Output = Estimate;
    fn mul(self, estimate: Estimate) -> Estimate {
        Estimate {
            value: self * estimate.value,
            size: self.norm() * estimate.size,
        }
    }
}

/// The value of M, or of M' if `derivative`, if `estimate` is accurate. Next to
/// a zero its error is compared with the other of the two functions, from `other`.
fn checked_m_estimate(
    estimate: Estimate,
    (kappa, mu, z): (Complex64, Complex64, Complex64),
    derivative: bool,
    other: MFormula,
) -> Result<Complex64, SpecialError> {
    if !finite(estimate.value)
        || estimate.value == Complex64::new(0.0, 0.0)
        || estimate.loss() <= MAX_WHITTAKER_M_LOSS
    {
        return Ok(estimate.value);
    }
    let wave_number = local_wave_number(kappa, mu, z);
    let unit = if derivative {
        wave_number
    } else {
        1.0 / wave_number
    };
    if let Ok(other) = other(kappa, mu, z)
        && accurate_next_to_zero(
            (estimate.value.norm(), estimate.size),
            (other.value.norm(), other.size),
            unit,
            MAX_WHITTAKER_M_LOSS,
        )
    {
        return Ok(estimate.value);
    }
    Err(SpecialError::LossOfAccuracy { family: FAMILY })
}

/// The scale of `d/dz` in Whittaker's equation
/// `W'' = (1/4 - kappa/z + (mu^2 - 1/4)/z^2) W`.
fn local_wave_number(kappa: Complex64, mu: Complex64, z: Complex64) -> f64 {
    (0.25 - kappa / z + (mu * mu - 0.25) / (z * z))
        .norm()
        .sqrt()
        + 1.0 / z.norm()
}

/// `exp(-z/2) M(a, b, z)` for `a` and `b - a` from [`half_plus_difference`].
fn scaled_kummer_m(
    a: (Complex64, Complex64),
    b_minus_a: (Complex64, Complex64),
    b: Complex64,
    z: Complex64,
    use_stable_kummer: bool,
) -> Result<Estimate, SpecialError> {
    // Kummer's transformation (DLMF 13.2.39) gives a series without
    // cancellation on the negative real axis. A polynomial is summed as it is:
    // the infinite series of the other form can cancel.
    let transform = if terminates(a, z) {
        false
    } else {
        terminates(b_minus_a, z) || z.re < 0.0
    };
    let ((parameter, error), z) = if transform { (b_minus_a, -z) } else { (a, z) };
    let error = if is_nonpositive_integer(parameter) && z.norm() > 10.0 {
        Complex64::new(0.0, 0.0)
    } else {
        error
    };
    let direct = kummer_m_series(parameter, error, b, z, FAMILY)
        .map(|(value, size)| Estimate { value, size });
    let stable = use_stable_kummer
        && z.norm() > 10.0
        && !terminates((parameter, error), z)
        && match &direct {
            Ok(estimate) => {
                let loss = estimate.loss();
                loss > MAX_KUMMER_LOSS || (kummer_m_terms_may_cancel(z) && loss > MAX_M_SERIES_LOSS)
            }
            Err(_) => true,
        };
    let (value, size) = if stable {
        // The term-size estimate avoids switching for moderate complex
        // arguments where the series is still accurate. Use the shared
        // regularized Kummer path once it has lost digits; it includes both
        // large-z branches and continues from a small argument if their
        // asymptotic forms cancel. Keep its estimated error so the caller can
        // compare this formula with its other methods.
        let stable = kummer_m_estimate(parameter + error, b, z, FAMILY);
        match (direct, stable) {
            (Ok(direct), Ok(stable)) => {
                if direct.size * KUMMER_ESTIMATE_TIE_FACTOR < stable.size {
                    (direct.value, direct.size)
                } else {
                    (stable.value, stable.size)
                }
            }
            (Ok(direct), Err(_)) if finite(direct.value) => (direct.value, direct.size),
            (Err(_), Ok(stable)) => (stable.value, stable.size),
            (Ok(_), Err(_)) => return Err(SpecialError::LossOfAccuracy { family: FAMILY }),
            (Err(SpecialError::LossOfAccuracy { .. }), Err(_))
            | (Err(_), Err(SpecialError::LossOfAccuracy { .. })) => {
                return Err(SpecialError::LossOfAccuracy { family: FAMILY });
            }
            (Err(error), Err(_)) => return Err(error),
        }
    } else {
        let direct = direct?;
        (direct.value, direct.size)
    };
    Ok((-z / 2.0).exp() * Estimate { value, size })
}

fn m_formula(kappa: Complex64, mu: Complex64, z: Complex64) -> Result<Estimate, SpecialError> {
    m_formula_with_stable_kummer(kappa, mu, z, false)
}

fn m_formula_for_m(
    kappa: Complex64,
    mu: Complex64,
    z: Complex64,
) -> Result<Estimate, SpecialError> {
    m_formula_with_stable_kummer(kappa, mu, z, true)
}

fn m_formula_with_stable_kummer(
    kappa: Complex64,
    mu: Complex64,
    z: Complex64,
    use_stable_kummer: bool,
) -> Result<Estimate, SpecialError> {
    let a = half_plus_difference(mu, kappa);
    let b_minus_a = half_plus_difference(mu, -kappa);
    let power = ((mu + 0.5) * z.ln()).exp();
    Ok(power * scaled_kummer_m(a, b_minus_a, 2.0 * mu + 1.0, z, use_stable_kummer)?)
}

fn d_m_formula(kappa: Complex64, mu: Complex64, z: Complex64) -> Result<Estimate, SpecialError> {
    d_m_formula_with_stable_kummer(kappa, mu, z, false)
}

fn d_m_formula_for_m(
    kappa: Complex64,
    mu: Complex64,
    z: Complex64,
) -> Result<Estimate, SpecialError> {
    d_m_formula_with_stable_kummer(kappa, mu, z, true)
}

fn d_m_formula_with_stable_kummer(
    kappa: Complex64,
    mu: Complex64,
    z: Complex64,
    use_stable_kummer: bool,
) -> Result<Estimate, SpecialError> {
    let a = half_plus_difference(mu, kappa);
    let b_minus_a = half_plus_difference(mu, -kappa);
    let b = 2.0 * mu + 1.0;
    let power = ((mu + 0.5) * z.ln()).exp();
    let value = scaled_kummer_m(a, b_minus_a, b, z, use_stable_kummer)?;
    // dM(a, b, z)/dz = (a/b) M(a + 1, b + 1, z)
    let factor = (a.0 + a.1) / b;
    let mut sum = (-0.5 + (mu + 0.5) / z) * value;
    if factor != Complex64::new(0.0, 0.0) {
        sum = sum
            + factor * scaled_kummer_m((a.0 + 1.0, a.1), b_minus_a, b + 1.0, z, use_stable_kummer)?;
    }
    Ok(power * sum)
}

/// M and M' by Runge–Kutta integration of Whittaker's equation outward along
/// the ray through `z`, with their estimated errors.
///
/// Where M decreases relative to the other solutions along the ray, as it can
/// for `Re mu < 0`, they amplify its errors. The estimate follows a second
/// solution over segments of several steps; above [`MAX_PROPAGATION_LOSS`] the
/// result is [`SpecialError::LossOfAccuracy`].
fn propagate_m(
    kappa: Complex64,
    mu: Complex64,
    z: Complex64,
) -> Result<[Estimate; 2], SpecialError> {
    /// Steps over which one growth factor of the error is measured.
    const STEPS_PER_SEGMENT: usize = 500;

    let radius = z.norm();
    let direction = z / radius;
    let start = 4.0;
    let max_steps = iteration_cap(MAX_PROPAGATION_STEPS);
    if (radius - start) / PROPAGATION_STEP > max_steps as f64 {
        return Err(SpecialError::no_convergence(FAMILY, max_steps));
    }
    let initial_z = direction * start;
    let initial_value = m_formula(kappa, mu, initial_z)?;
    let initial_derivative = d_m_formula(kappa, mu, initial_z)?;
    let acceleration = |radial_position: f64, amplitude: Complex64| {
        let argument = direction * radial_position;
        direction
            * direction
            * (0.25 - kappa / argument - (0.25 - mu * mu) / (argument * argument))
            * amplitude
    };
    let advance = |position: f64, step: f64, (value, derivative): (Complex64, Complex64)| {
        let k1_value = derivative;
        let k1_derivative = acceleration(position, value);
        let k2_value = derivative + step * k1_derivative / 2.0;
        let k2_derivative = acceleration(position + step / 2.0, value + step * k1_value / 2.0);
        let k3_value = derivative + step * k2_derivative / 2.0;
        let k3_derivative = acceleration(position + step / 2.0, value + step * k2_value / 2.0);
        let k4_value = derivative + step * k3_derivative;
        let k4_derivative = acceleration(position + step, value + step * k3_value);
        (
            value + step * (k1_value + 2.0 * k2_value + 2.0 * k3_value + k4_value) / 6.0,
            derivative
                + step
                    * (k1_derivative + 2.0 * k2_derivative + 2.0 * k3_derivative + k4_derivative)
                    / 6.0,
        )
    };

    let unit = local_wave_number(kappa, mu, initial_z);
    let initial_loss = (initial_value.size + initial_derivative.size / unit)
        / initial_value
            .value
            .norm()
            .max(initial_derivative.value.norm() / unit);
    let mut growth = ErrorGrowth::from_error(initial_loss.max(1.0));
    let mut solution = (initial_value.value, direction * initial_derivative.value);
    let steps = ((radius - start) / PROPAGATION_STEP).ceil() as usize;
    // Computed from the index, so that its rounding errors do not accumulate.
    let position = |index: usize| (start + index as f64 * PROPAGATION_STEP).min(radius);
    for first in (0..steps).step_by(STEPS_PER_SEGMENT) {
        let last = (first + STEPS_PER_SEGMENT).min(steps);
        // The pairs (w, w') are measured in units of the local wave number.
        let unit = local_wave_number(kappa, mu, direction * position(first));
        let across = ErrorGrowth::across((solution.0, solution.1 / unit));
        let mut other = (across.0, across.1 * unit);
        for index in first..last {
            let from = position(index);
            let step = position(index + 1) - from;
            solution = advance(from, step, solution);
            other = advance(from, step, other);
        }
        // Rounding, and the first term that the Runge–Kutta step omits.
        let truncation = (unit * PROPAGATION_STEP).powi(5) / 120.0;
        let error = (last - first) as f64 * (1.0 + truncation / f64::EPSILON);
        growth.record_with_error(
            (solution.0, solution.1 / unit),
            (other.0, other.1 / unit),
            error,
        );
    }

    let loss = growth.loss();
    if loss > MAX_PROPAGATION_LOSS {
        return Err(SpecialError::LossOfAccuracy { family: FAMILY });
    }
    let unit = local_wave_number(kappa, mu, z);
    let size = loss * solution.0.norm().max(solution.1.norm() / unit);
    Ok([
        Estimate {
            value: solution.0,
            size,
        },
        Estimate {
            value: solution.1 / direction,
            size: size * unit,
        },
    ])
}

/// M, or M' if `derivative`, for `|z| > 300` and `Re z < 0`: from the Kummer
/// formula, or from [`propagate_m`] where that has the smaller estimated error.
fn large_negative_m(
    kappa: Complex64,
    mu: Complex64,
    z: Complex64,
    derivative: bool,
) -> Result<Complex64, SpecialError> {
    let (formula, other): (MFormula, MFormula) = if derivative {
        (d_m_formula_for_m, m_formula_for_m)
    } else {
        (m_formula_for_m, d_m_formula_for_m)
    };
    let from_formula = formula(kappa, mu, z)
        .ok()
        .filter(|estimate| finite(estimate.value));
    if let Some(estimate) = from_formula
        && estimate.loss() <= MAX_LARGE_M_FORMULA_LOSS
    {
        return Ok(estimate.value);
    }
    let part = usize::from(derivative);
    let propagated = propagate_m(kappa, mu, z).map(|estimates| estimates[part]);
    match (from_formula, propagated) {
        (Some(estimate), Ok(propagated))
            if finite(propagated.value) && propagated.size < estimate.size =>
        {
            Ok(propagated.value)
        }
        (Some(estimate), _) => checked_m_estimate(estimate, (kappa, mu, z), derivative, other),
        (None, propagated) => Ok(propagated?.value),
    }
}

fn m_core(kappa: Complex64, mu: Complex64, z: Complex64) -> Result<Complex64, SpecialError> {
    // A polynomial can lack the exponentially growing part, for which the
    // asymptotic form and the propagation are meant.
    if !m_is_polynomial(kappa, mu, z) {
        if z.re > 0.0
            && z.norm() > 300.0
            && m_asymptotic_secondary_is_small(kappa, mu, z)
            && let Some(value) = m_asymptotic(kappa, mu, z)
        {
            return Ok(value);
        }
        if z.norm() > 300.0 && z.re < 0.0 {
            return large_negative_m(kappa, mu, z, false);
        }
    }
    checked_m_estimate(
        m_formula_for_m(kappa, mu, z)?,
        (kappa, mu, z),
        false,
        d_m_formula_for_m,
    )
}

/// Loss up to which the result of the first method, [`w_connection`], is used.
const SMALL_LOSS: f64 = 16.0;
/// Loss above which W is reported as [`SpecialError::LossOfAccuracy`], if it is
/// not next to a zero.
const MAX_LOSS: f64 = 1e13;

type MFormula = fn(Complex64, Complex64, Complex64) -> Result<Estimate, SpecialError>;

/// W from its expression in M (DLMF 13.14.33), or W' if `m` gives M'. `None` at
/// integer `2 mu`, where the terms have Gamma-function poles.
///
/// Both terms grow like `exp(z/2)` while W decays for `Re z > 0`, so they cancel
/// at large `z`, as they do next to the poles.
fn w_connection(
    kappa: Complex64,
    mu: Complex64,
    z: Complex64,
    m: MFormula,
) -> Result<Option<Estimate>, SpecialError> {
    if is_integer(2.0 * mu) {
        return Ok(None);
    }
    let (a, error) = half_plus_difference(mu, kappa);
    let (a_reflected, error_reflected) = half_plus_difference(-mu, kappa);
    let first_m = match m(kappa, mu, z) {
        Ok(estimate) => estimate,
        Err(_) => return Ok(None),
    };
    let second_m = match m(kappa, -mu, z) {
        Ok(estimate) => estimate,
        Err(_) => return Ok(None),
    };
    let first =
        gamma_complex(-2.0 * mu) * reciprocal_gamma_offset(a_reflected, error_reflected) * first_m;
    let second = gamma_complex(2.0 * mu) * reciprocal_gamma_offset(a, error) * second_m;
    Ok(Some(first + second))
}

/// Largest `|z|` at which [`w_connection`] is tried first; above it the
/// exponential growth of the M terms usually makes them cancel.
const CONNECTION_MAX_Z: f64 = 10.0;

fn w_asymptotic(kappa: Complex64, mu: Complex64, z: Complex64) -> Option<(Complex64, Complex64)> {
    let mut term = Complex64::new(1.0, 0.0);
    let mut sum = term;
    let mut derivative_sum = Complex64::new(0.0, 0.0);
    for n in 1..=ASYMPTOTIC_TERMS {
        let previous = (n - 1) as f64;
        let next =
            -term * (mu - kappa + 0.5 + previous) / z * (-mu - kappa + 0.5 + previous) / n as f64;
        if next.norm() > term.norm() {
            return None;
        }
        sum += next;
        derivative_sum -= n as f64 * next / z;
        term = next;
        if term.norm() <= f64::EPSILON * sum.norm() / 16.0 {
            let scale = (-z / 2.0 + kappa * z.ln()).exp();
            return Some((
                scale * sum,
                scale * (derivative_sum + (kappa / z - 0.5) * sum),
            ));
        }
    }
    None
}

/// W and W' for `U = U(1/2+mu-kappa, 1+2mu, z)` and `z U'`, from
/// `W = exp(-z/2) z^(mu+1/2) U` (DLMF 13.14.3).
fn w_from_u(
    mu: Complex64,
    z: Complex64,
    u: Estimate,
    scaled_derivative: Estimate,
) -> [Estimate; 2] {
    let scale = (-z / 2.0 + (mu + 0.5) * z.ln()).exp();
    [
        scale * u,
        scale * (-0.5 + (mu + 0.5) / z) * u + scale / z * scaled_derivative,
    ]
}

/// W and W' from Tricomi's U by integration of Kummer's equation, for
/// `Re mu >= 0`. This is regular at integer `2 mu` and does not cancel at large
/// `z`.
fn w_from_integration(
    kappa: Complex64,
    mu: Complex64,
    z: Complex64,
) -> Result<[Estimate; 2], SpecialError> {
    let (a, error) = half_plus_difference(mu, kappa);
    let (u, derivative, loss) = tricomi_u_with_loss(a, 2.0 * mu + 1.0, z, FAMILY)?;
    // The loss covers rounding errors of `a` that are small relative to its
    // distance from a nonpositive integer. An `a` that is rounded to that
    // integer lacks the term that dominates as `z → 0`.
    let loss = if is_nonpositive_integer(a) && error != Complex64::new(0.0, 0.0) {
        f64::INFINITY
    } else {
        loss
    };
    Ok(w_from_u(
        mu,
        z,
        Estimate::with_loss(u, loss),
        Estimate::with_loss(derivative, loss),
    ))
}

/// W and W' for `Re a <= 0`, `a = 1/2 + mu - kappa`, from two values of U with
/// `Re a` in `(0, 2]` by the recurrence
/// `U(a-1) = (2a - b + z) U(a) - a (a-b+1) U(a+1)` (DLMF 13.3.7). `None` for more
/// than [`MAX_RECURRENCE_STEPS`] steps.
///
/// U is the minimal solution as `a → +∞`, but at small `z` and large `mu` it is
/// not the dominant one for decreasing `a`, so the growth of errors is measured.
///
/// Next to a nonpositive integer `a`, one factor `a + n` of the coefficients is
/// next to zero. It includes the rounding error of `a`, so that it is accurate
/// relative to its own size.
fn w_from_recurrence(
    kappa: Complex64,
    mu: Complex64,
    z: Complex64,
) -> Result<Option<[Estimate; 2]>, SpecialError> {
    let (a, error) = half_plus_difference(mu, kappa);
    let b = 2.0 * mu + 1.0;
    let steps = (-a.re).floor() + 1.0;
    if steps > MAX_RECURRENCE_STEPS as f64 {
        return Ok(None);
    }
    let mut k = a + steps;
    let (mut previous, _, previous_loss) = tricomi_u_with_loss(k + 1.0, b, z, FAMILY)?;
    let (mut current, _, current_loss) = tricomi_u_with_loss(k, b, z, FAMILY)?;
    let mut growth = ErrorGrowth::new();
    // For the error growth, U(k+1) and U(k) are scaled to comparable size.
    let scale_at = |k: Complex64| (k * (k - b + 1.0)).norm().max(1.0).sqrt();
    let mut scale = scale_at(k);
    for _ in 0..steps as usize {
        let step = |(u, v): (Complex64, Complex64)| {
            (v, (2.0 * k - b + z) * v - (k + error) * (k - b + 1.0) * u)
        };
        let across = ErrorGrowth::across((previous * scale, current));
        let across = step((across.0 / scale, across.1));
        (previous, current) = step((previous, current));
        k -= 1.0;
        scale = scale_at(k);
        growth.record((previous * scale, current), (across.0 * scale, across.1));
    }
    let size = current.norm().max(previous.norm() * scale);
    let loss = previous_loss.max(current_loss) * growth.loss() * size / current.norm();
    // z dU/dz = a (a-b+1) U(a+1) - a U(a) (DLMF section 13.3)
    let derivative = a * ((a - b + 1.0) * previous - current);
    Ok(Some(w_from_u(
        mu,
        z,
        Estimate::with_loss(current, loss),
        Estimate::with_loss(derivative, loss),
    )))
}

/// `U(a, b, z)` for `b` next to an integer and `a` from
/// [`half_plus_difference`]; `None` if `b` is not close enough to the integer.
///
/// The connection formula (DLMF 13.2.42) has canceling poles at integer `b`, but
/// U is entire in `b`. It is evaluated at points on a circle around the integer,
/// from which Cauchy's formula gives U at `b`. With `a` held fixed, the term that
/// dominates as `z → 0` keeps its factor `1/Γ(a)` on the whole circle, so U is
/// accurate also where this factor is small, next to a nonpositive integer `a`.
fn u_on_circle(
    (a, error): (Complex64, Complex64),
    b: Complex64,
    z: Complex64,
) -> Result<Option<Estimate>, SpecialError> {
    /// Points on the circle; the error of the rule is about
    /// `(|b - center| / radius)^POINTS`.
    const POINTS: usize = 32;
    // `z^(1-b)` changes by a factor of at most e² from the center to the circle.
    let radius = (2.0 / z.norm().ln().abs()).min(0.5);
    let center = Complex64::from(b.re.round());
    if (b - center).norm() > 0.3 * radius {
        return Ok(None);
    }
    // e^(-z) M(p, q, z) = M(q - p, q, -z) (DLMF 13.2.39)
    let kummer = |p: Complex64, q: Complex64, q_minus_p: Complex64| {
        let (factor, (value, size)) = if z.re < 0.0 {
            (z.exp(), kummer_m_series(q_minus_p, -error, q, -z, FAMILY)?)
        } else {
            (1.0.into(), kummer_m_series(p, error, q, z, FAMILY)?)
        };
        Ok::<_, SpecialError>(factor * Estimate { value, size })
    };
    let reciprocal_gamma_a = reciprocal_gamma_offset(a, error);
    let mut sum = Estimate::with_loss(Complex64::new(0.0, 0.0), 0.0);
    for index in 0..POINTS {
        let angle = (index as f64 + 0.5) * 2.0 * PI / POINTS as f64;
        let offset = Complex64::from_polar(radius, angle);
        let point = center + offset;
        let reflected = a - point + 1.0;
        let weight = offset / (point - b) / POINTS as f64;
        let first = weight * gamma_complex(1.0 - point) * reciprocal_gamma(reflected);
        let second = weight * gamma_complex(point - 1.0) * reciprocal_gamma_a * z.powc(1.0 - point);
        sum = sum
            + first * kummer(a, point, point - a)?
            + second * kummer(reflected, 2.0 - point, 1.0 - a)?;
    }
    Ok(Some(sum))
}

/// W, or W' if `derivative`, from [`u_on_circle`], under the same condition.
fn w_on_circle(
    kappa: Complex64,
    mu: Complex64,
    z: Complex64,
    derivative: bool,
) -> Result<Option<Estimate>, SpecialError> {
    let (a, error) = half_plus_difference(mu, kappa);
    let b = 2.0 * mu + 1.0;
    let Some(u) = u_on_circle((a, error), b, z)? else {
        return Ok(None);
    };
    let zero = Estimate::with_loss(Complex64::new(0.0, 0.0), 0.0);
    if !derivative {
        return Ok(Some(w_from_u(mu, z, u, zero)[0]));
    }
    // U'(a, b, z) = -a U(a + 1, b + 1, z)
    let shifted = u_on_circle((a + 1.0, error), b + 1.0, z)?;
    Ok(shifted.map(|shifted| w_from_u(mu, z, u, -z * (a + error) * shifted)[1]))
}

/// The loss of W, or of W' if `derivative`, and its value.
///
/// No single method is accurate for all parameters. Each reports its loss, and
/// if that of the usual ones is not small, the result with the least loss is
/// used.
fn w_estimate(
    kappa: Complex64,
    mu: Complex64,
    z: Complex64,
    derivative: bool,
) -> Result<(f64, Complex64), SpecialError> {
    /// Loss up to which the integration of Kummer's equation is used without
    /// trying other methods.
    const ACCEPTED_LOSS: f64 = 100.0;
    /// The error of the methods that use M per unit of loss, relative to that
    /// of the others: their Gamma functions and powers of `z` add to it.
    const M_WEIGHT: f64 = 30.0;

    // W is even in mu.
    let mu = if mu.re < 0.0 { -mu } else { mu };
    let part = usize::from(derivative);
    if let Some((value, slope)) = w_asymptotic(kappa, mu, z) {
        return Ok((1.0, [value, slope][part]));
    }
    let m: MFormula = if derivative { d_m_formula } else { m_formula };
    let mut connection = None;
    if z.norm() <= CONNECTION_MAX_Z {
        connection = w_connection(kappa, mu, z, m)?;
        if let Some(estimate) = connection
            && estimate.loss() <= SMALL_LOSS
        {
            return Ok((estimate.loss(), estimate.value));
        }
    }
    let integrated = w_from_integration(kappa, mu, z)?[part];
    if integrated.loss() <= ACCEPTED_LOSS {
        return Ok((integrated.loss(), integrated.value));
    }
    let mut best = (integrated.loss(), integrated.value);
    let mut consider = |estimate: Option<Estimate>, weight: f64| {
        if let Some(estimate) = estimate
            && weight * estimate.loss() < best.0
        {
            best = (weight * estimate.loss(), estimate.value);
        }
    };
    if half_plus_difference(mu, kappa).0.re <= 0.0 {
        consider(
            w_from_recurrence(kappa, mu, z)?.map(|estimates| estimates[part]),
            1.0,
        );
    }
    if z.norm() > CONNECTION_MAX_Z {
        connection = w_connection(kappa, mu, z, m)?;
    }
    consider(connection, M_WEIGHT);
    consider(w_on_circle(kappa, mu, z, derivative)?, M_WEIGHT);
    Ok(best)
}

/// W, or W' if `derivative`; an error if every method loses all digits.
fn w_value(
    kappa: Complex64,
    mu: Complex64,
    z: Complex64,
    derivative: bool,
) -> Result<Complex64, SpecialError> {
    let (loss, value) = w_estimate(kappa, mu, z, derivative)?;
    // Zero and infinity are underflow and overflow, which have no loss.
    let judged = finite(value) && value != Complex64::new(0.0, 0.0);
    if loss <= MAX_LOSS || !judged {
        return Ok(value);
    }
    // The relative error is also large next to a zero, where the value is small
    // but not wrong. W and W' have no common zero, so the errors of both are
    // compared with the larger one, W' in units of the local wave number.
    let (other_loss, other) = w_estimate(kappa, mu, z, !derivative)?;
    let wave_number = local_wave_number(kappa, mu, z);
    let unit = if derivative {
        wave_number
    } else {
        1.0 / wave_number
    };
    let (size, other_size) = (value.norm(), other.norm() * unit);
    if loss * size + other_loss * other_size <= MAX_LOSS * size.max(other_size) {
        return Ok(value);
    }
    Err(SpecialError::LossOfAccuracy { family: FAMILY })
}

fn w_core(kappa: Complex64, mu: Complex64, z: Complex64) -> Result<Complex64, SpecialError> {
    w_value(kappa, mu, z, false)
}

fn d_w_core(kappa: Complex64, mu: Complex64, z: Complex64) -> Result<Complex64, SpecialError> {
    w_value(kappa, mu, z, true)
}

/// `exp(-z/2) z^kappa`, the large-`z` behavior of W, in logarithmic form.
fn w_log_prefactor(kappa: f64, z: f64) -> f64 {
    -z / 2.0 + kappa * z.ln()
}

/// W and W' when `kappa - mu - 1/2` is a non-negative integer `N`, with
/// `mu >= 0`.
///
/// The series `W = exp(-z/2) z^kappa Σ_k (1/2+mu-kappa)_k (1/2-mu-kappa)_k / (k! (-z)^k)`
/// then terminates after `k = N`, which is DLMF 13.18.17 written in powers of
/// `1/z`. Its terms alternate in sign, and `None` is returned where they cancel.
fn w_terminating(kappa: f64, mu: f64, z: f64, order: usize) -> Option<(f64, f64)> {
    let a = 0.5 + mu - kappa;
    let mut term = 1.0_f64;
    let mut value = 0.0_f64;
    let mut derivative = 0.0_f64;
    let mut peak = 0.0_f64;
    let mut derivative_peak = 0.0_f64;
    for k in 0..=order {
        let kf = k as f64;
        value += term;
        peak = peak.max(term.abs());
        // d/dz z^(kappa-k) exp(-z/2) = z^(kappa-k) exp(-z/2) ((kappa-k)/z - 1/2)
        let derivative_term = term * ((kappa - kf) / z - 0.5);
        derivative += derivative_term;
        derivative_peak = derivative_peak.max(derivative_term.abs());
        term *= -(a + kf) * (a - 2.0 * mu + kf) / ((kf + 1.0) * z);
    }
    if cancels(peak, value.abs()) || cancels(derivative_peak, derivative.abs()) {
        return None;
    }
    let prefactor = w_log_prefactor(kappa, z).exp();
    Some((prefactor * value, prefactor * derivative))
}

/// The order `N` of [`w_terminating`] if `kappa - mu - 1/2` is a non-negative
/// integer no larger than [`MAX_TERMINATING_ORDER`].
fn terminating_order(kappa: f64, mu: f64) -> Option<usize> {
    let (a, error) = half_plus_difference(mu.into(), kappa.into());
    let order = -a.re;
    (is_nonpositive_integer(a) && error.re == 0.0 && order <= MAX_TERMINATING_ORDER as f64)
        .then_some(order as usize)
}

/// W for `a = 1/2 + mu - kappa > 0`, from
/// `W = exp(-z/2) z^kappa / Γ(a) ∫_0^∞ e^{-u} u^{a-1} (1 + u/z)^{mu+kappa-1/2} du`
/// (DLMF section 13.16).
///
/// The integral is evaluated without the prefactor, so the quadrature
/// tolerance is relative to an O(1) quantity. For `a <= 1` the `u^{a-1}`
/// endpoint singularity is integrated separately.
fn w_real_integral(kappa: f64, mu: f64, z: f64) -> Result<f64, SpecialError> {
    let a = half_plus_difference(mu.into(), kappa.into()).0.re;
    debug_assert!(a > 0.0);
    let power = mu + kappa - 0.5;
    // The integrand peaks below `size` with a width of at most about sqrt(size).
    let size = a + power.abs();
    let upper = size + 12.0 * size.sqrt() + 60.0;
    if a <= 1.0 {
        let integral = integrate_power_singularity(
            a,
            |u| -u + power * (u / z).ln_1p(),
            1.0 / (1.0 + power.abs() / z),
            upper,
            1e-15,
            MAX_QUADRATURE_INTERVALS,
            FAMILY,
        )?;
        // Γ(a) = Γ(1 + a)/a
        return Ok((w_log_prefactor(kappa, z) + integral.ln() - libm::lgamma(1.0 + a)).exp());
    }
    let log_normalization = -libm::lgamma(a);
    let kernel = |u: f64| {
        if u == 0.0 {
            return 0.0;
        }
        (log_normalization - u + (a - 1.0) * u.ln() + power * (u / z).ln_1p()).exp()
    };
    let quadrature = |tolerance: f64| {
        integrate(
            kernel,
            0.0,
            upper,
            tolerance,
            MAX_QUADRATURE_INTERVALS,
            FAMILY,
        )
    };
    let mut integral = quadrature(1e-15)?;
    // A small integral needs a tolerance relative to its own size.
    if integral.abs() < 1.0 {
        integral = quadrature(1e-15 * integral.abs())?;
    }
    Ok((w_log_prefactor(kappa, z) + integral.abs().ln()).exp() * integral.signum())
}

/// W for real parameters, `mu >= 0` and `z > 0`.
fn w_real_value(kappa: f64, mu: f64, z: f64) -> Result<f64, SpecialError> {
    if let Some(order) = terminating_order(kappa, mu)
        && let Some((value, _)) = w_terminating(kappa, mu, z, order)
    {
        return Ok(value);
    }
    if let Some((value, _)) = w_asymptotic(kappa.into(), mu.into(), z.into()) {
        return Ok(value.re);
    }
    if z <= CONNECTION_MAX_Z
        && let Some(value) = w_connection(kappa.into(), mu.into(), z.into(), m_formula)?
        && value.loss() <= SMALL_LOSS
    {
        return Ok(value.value.re);
    }
    let a = half_plus_difference(mu.into(), kappa.into()).0.re;
    if a > 0.0 {
        return w_real_integral(kappa, mu, z);
    }
    Ok(w_value(kappa.into(), mu.into(), z.into(), false)?.re)
}

/// W' for real parameters and `z > 0`.
fn w_real_derivative(kappa: f64, mu: f64, z: f64) -> Result<f64, SpecialError> {
    // W is even in mu.
    let mu = mu.abs();
    if let Some(order) = terminating_order(kappa, mu)
        && let Some((_, derivative)) = w_terminating(kappa, mu, z, order)
    {
        return Ok(derivative);
    }
    let a = half_plus_difference(mu.into(), kappa.into()).0.re;
    // Near a = -N, N >= 1, the recurrence for W' loses digits. Keep the
    // direct derivative path local to that region; near a = 0 the recurrence
    // remains more accurate.
    if a <= -0.5 && (a - a.round()).abs() <= 0.1 {
        return Ok(w_value(kappa.into(), mu.into(), z.into(), true)?.re);
    }
    let value = w_real_value(kappa, mu, z)?;
    // DLMF section 13.15: W' = (-1/2 + (mu + 1/2)/z) W - a W_{kappa-1/2, mu+1/2} / sqrt(z).
    let shifted = w_real_value(kappa - 0.5, mu + 0.5, z)?;
    Ok((-0.5 + (mu + 0.5) / z) * value - a * shifted / z.sqrt())
}

/// Whittaker M for real parameters and positive real argument.
///
/// # Accuracy
///
/// Measured against mpmath for `kappa ∈ [−5, 5]`, `mu ∈ [−1.3, 3.5]` and
/// `z ∈ [0.01, 1000]` (see the crate README): relative error below 2e-13. The
/// largest errors are at `z = 1000`, where a relative change of `eps` in `z`
/// changes `M` by about `(z/2)·eps`.
///
/// Returns NaN unless the arguments are finite and `z > 0`.
///
/// # Examples
///
/// ```
/// use few_special_functions::whittaker::whittaker_m;
///
/// // M_{−1,1/2}(z) = z e^{z/2} and M_{0,1/2}(z) = 2 sinh(z/2)
/// let z = 1.7_f64;
/// let v = whittaker_m(-1.0, 0.5, z);
/// assert!((v - z * (z / 2.0).exp()).abs() < 1e-14 * v);
/// assert!((whittaker_m(0.0, 0.5, z) - 2.0 * (z / 2.0).sinh()).abs() < 1e-14);
/// ```
pub fn whittaker_m(kappa: f64, mu: f64, z: f64) -> f64 {
    whittaker_m_checked(kappa, mu, z).unwrap_or(f64::NAN)
}

/// [`whittaker_m`], reporting a numerical failure instead of returning NaN.
///
/// # Errors
///
/// [`SpecialError::NoConvergence`] if a method reaches its cap (see the module
/// documentation), or [`SpecialError::LossOfAccuracy`] if the Kummer M paths
/// cannot provide a reliable value.
///
/// # Examples
///
/// ```
/// use few_special_functions::whittaker::{whittaker_m, whittaker_m_checked};
///
/// assert_eq!(whittaker_m_checked(0.3, 0.7, 2.0), Ok(whittaker_m(0.3, 0.7, 2.0)));
/// ```
pub fn whittaker_m_checked(kappa: f64, mu: f64, z: f64) -> Result<f64, SpecialError> {
    if !in_real_domain(kappa, mu, z) {
        return Ok(f64::NAN);
    }
    Ok(whittaker_m_complex_checked(kappa.into(), mu.into(), z.into())?.re)
}

/// Whittaker M on the principal complex branch.
///
/// Returns NaN unless the arguments are finite and `z != 0`, and at the
/// parameter poles `2 mu = -1, -2, …`.
///
/// # Examples
///
/// ```
/// use few_special_functions::whittaker::whittaker_m_complex;
/// use num_complex::Complex64;
///
/// // M_{−1,1/2}(z) = z e^{z/2}
/// let z = Complex64::new(1.0, 2.0);
/// let v = whittaker_m_complex(Complex64::new(-1.0, 0.0), Complex64::new(0.5, 0.0), z);
/// let want = z * (z / 2.0).exp();
/// assert!((v - want).norm() < 1e-13 * want.norm());
/// ```
pub fn whittaker_m_complex(kappa: Complex64, mu: Complex64, z: Complex64) -> Complex64 {
    whittaker_m_complex_checked(kappa, mu, z).unwrap_or(NAN)
}

/// [`whittaker_m_complex`], reporting a numerical failure instead of returning NaN.
///
/// # Errors
///
/// [`SpecialError::NoConvergence`] if a method reaches its cap (see the module
/// documentation), or [`SpecialError::LossOfAccuracy`] if the Kummer M paths
/// cannot provide a reliable value.
///
/// # Examples
///
/// ```
/// use few_special_functions::whittaker::{whittaker_m_complex, whittaker_m_complex_checked};
/// use num_complex::Complex64;
///
/// let (kappa, mu, z) = (Complex64::new(0.3, 0.1), Complex64::new(0.7, 0.0), Complex64::new(2.0, 1.0));
/// assert_eq!(whittaker_m_complex_checked(kappa, mu, z), Ok(whittaker_m_complex(kappa, mu, z)));
/// ```
pub fn whittaker_m_complex_checked(
    kappa: Complex64,
    mu: Complex64,
    z: Complex64,
) -> Result<Complex64, SpecialError> {
    if !in_complex_domain(kappa, mu, z, true) {
        return Ok(NAN);
    }
    m_core(kappa, mu, z)
}

/// Argument derivative of [`whittaker_m`].
///
/// Measured on the same grid as [`whittaker_m`]: relative error below 3e-13.
///
/// Returns NaN unless the arguments are finite and `z > 0`.
///
/// # Examples
///
/// ```
/// use few_special_functions::whittaker::d_whittaker_m;
///
/// // d/dz [z e^{z/2}] = (1 + z/2) e^{z/2}
/// let z = 1.7_f64;
/// let want = (1.0 + z / 2.0) * (z / 2.0).exp();
/// assert!((d_whittaker_m(-1.0, 0.5, z) - want).abs() < 1e-13 * want);
/// ```
pub fn d_whittaker_m(kappa: f64, mu: f64, z: f64) -> f64 {
    d_whittaker_m_checked(kappa, mu, z).unwrap_or(f64::NAN)
}

/// [`d_whittaker_m`], reporting a numerical failure instead of returning NaN.
///
/// # Errors
///
/// [`SpecialError::NoConvergence`] if a method reaches its cap (see the module
/// documentation), or [`SpecialError::LossOfAccuracy`] if the Kummer M paths
/// cannot provide a reliable value.
///
/// # Examples
///
/// ```
/// use few_special_functions::whittaker::{d_whittaker_m, d_whittaker_m_checked};
///
/// assert_eq!(d_whittaker_m_checked(0.3, 0.7, 2.0), Ok(d_whittaker_m(0.3, 0.7, 2.0)));
/// ```
pub fn d_whittaker_m_checked(kappa: f64, mu: f64, z: f64) -> Result<f64, SpecialError> {
    if !in_real_domain(kappa, mu, z) {
        return Ok(f64::NAN);
    }
    Ok(d_whittaker_m_complex_checked(kappa.into(), mu.into(), z.into())?.re)
}

/// Argument derivative of [`whittaker_m_complex`].
///
/// Returns NaN unless the arguments are finite and `z != 0`, and at the
/// parameter poles `2 mu = -1, -2, …`.
///
/// # Examples
///
/// ```
/// use few_special_functions::whittaker::d_whittaker_m_complex;
/// use num_complex::Complex64;
///
/// // d/dz [z e^{z/2}] = (1 + z/2) e^{z/2}
/// let z = Complex64::new(1.0, 2.0);
/// let v = d_whittaker_m_complex(Complex64::new(-1.0, 0.0), Complex64::new(0.5, 0.0), z);
/// let want = (1.0 + z / 2.0) * (z / 2.0).exp();
/// assert!((v - want).norm() < 1e-13 * want.norm());
/// ```
pub fn d_whittaker_m_complex(kappa: Complex64, mu: Complex64, z: Complex64) -> Complex64 {
    d_whittaker_m_complex_checked(kappa, mu, z).unwrap_or(NAN)
}

/// [`d_whittaker_m_complex`], reporting a numerical failure instead of returning NaN.
///
/// # Errors
///
/// [`SpecialError::NoConvergence`] if a method reaches its cap (see the module
/// documentation), or [`SpecialError::LossOfAccuracy`] if the Kummer M paths
/// cannot provide a reliable value.
///
/// # Examples
///
/// ```
/// use few_special_functions::whittaker::{d_whittaker_m_complex, d_whittaker_m_complex_checked};
/// use num_complex::Complex64;
///
/// let (kappa, mu, z) = (Complex64::new(0.3, 0.1), Complex64::new(0.7, 0.0), Complex64::new(2.0, 1.0));
/// assert_eq!(d_whittaker_m_complex_checked(kappa, mu, z), Ok(d_whittaker_m_complex(kappa, mu, z)));
/// ```
pub fn d_whittaker_m_complex_checked(
    kappa: Complex64,
    mu: Complex64,
    z: Complex64,
) -> Result<Complex64, SpecialError> {
    if !in_complex_domain(kappa, mu, z, true) {
        return Ok(NAN);
    }
    if z.norm() > 300.0 && z.re < 0.0 && !m_is_polynomial(kappa, mu, z) {
        return large_negative_m(kappa, mu, z, true);
    }
    if m_is_polynomial(kappa, mu, z) {
        return checked_m_estimate(d_m_formula(kappa, mu, z)?, (kappa, mu, z), true, m_formula);
    }
    if z.re <= 0.0 || z.norm() <= 300.0 {
        return checked_m_estimate(
            d_m_formula_for_m(kappa, mu, z)?,
            (kappa, mu, z),
            true,
            m_formula_for_m,
        );
    }
    let value = m_core(kappa, mu, z)?;
    let a = mu - kappa + 0.5;
    let shifted = a / (2.0 * mu + 1.0) * m_core(kappa - 0.5, mu + 0.5, z)?;
    Ok((-0.5 + (mu + 0.5) / z) * value + shifted / z.sqrt())
}

/// Whittaker W for real parameters and positive real argument.
///
/// W is even in `mu`. Where `kappa - |mu| - 1/2` is a non-negative integer, W
/// is a polynomial in `1/z` times `exp(-z/2) z^kappa` and is summed exactly.
/// Otherwise it comes from the large-`z` asymptotic series where that
/// converges; for `z <= 10`, from its expression in M when that does not
/// cancel; and otherwise from its integral representation when
/// `1/2 + |mu| - kappa > 0`. Below that it uses the same methods as
/// [`whittaker_w_complex`].
///
/// # Accuracy
///
/// Measured against mpmath for `kappa ∈ [−5, 5]`, `mu ∈ [−1.3, 3.5]` and
/// `z ∈ [0.01, 1000]` (see the crate README): relative error below 1e-13.
///
/// Returns NaN unless the arguments are finite and `z > 0`.
///
/// # Examples
///
/// ```
/// use few_special_functions::whittaker::whittaker_w;
///
/// // W_{κ, ±(κ − 1/2)}(z) = e^{−z/2} z^κ
/// let (kappa, z) = (0.3_f64, 2.5_f64);
/// let want = (-z / 2.0).exp() * z.powf(kappa);
/// let v = whittaker_w(kappa, kappa - 0.5, z);
/// assert!((v - want).abs() < 1e-13 * want);
/// assert!((whittaker_w(kappa, 0.5 - kappa, z) - v).abs() < 1e-13 * want);
/// ```
pub fn whittaker_w(kappa: f64, mu: f64, z: f64) -> f64 {
    whittaker_w_checked(kappa, mu, z).unwrap_or(f64::NAN)
}

/// [`whittaker_w`], reporting a numerical failure instead of returning NaN.
///
/// # Errors
///
/// [`SpecialError::NoConvergence`] if a method reaches its cap, and
/// [`SpecialError::LossOfAccuracy`] if no method is accurate (see the module
/// documentation).
///
/// # Examples
///
/// ```
/// use few_special_functions::whittaker::{whittaker_w, whittaker_w_checked};
///
/// assert_eq!(whittaker_w_checked(0.3, 0.7, 2.0), Ok(whittaker_w(0.3, 0.7, 2.0)));
/// ```
pub fn whittaker_w_checked(kappa: f64, mu: f64, z: f64) -> Result<f64, SpecialError> {
    if !in_real_domain(kappa, mu, z) {
        return Ok(f64::NAN);
    }
    w_real_value(kappa, mu.abs(), z)
}

/// Whittaker W on the principal complex branch.
///
/// W comes from the large-`z` asymptotic series, its expression in M, or the
/// integration of Kummer's equation. Where these lose digits, a recurrence in
/// `kappa` and, next to integer `2 mu`, an average over a circle in `mu` are
/// tried as well, and the result with the smallest estimated error is used.
///
/// # Accuracy
///
/// Measured against mpmath at random points with `|z|` uniform up to 60:
///
/// - for real `kappa` and `mu` with `|kappa| ≤ 5` and `|mu| ≤ 5`, and for complex
///   ones with `|Re kappa| ≤ 6`, `|Re mu| ≤ 3` and imaginary parts up to 2 and 1,
///   relative error below 2e-12;
/// - for `|Re kappa| ≤ 10`, `|Re mu| ≤ 10` and imaginary parts up to 5, 0.6% of
///   the errors are above 1e-11;
/// - for `|Re kappa| ≤ 40`, `|Re mu| ≤ 30` and imaginary parts up to 10, 2% of
///   the values are reported as inaccurate. Of the others, 6% have an error above
///   1e-11 and 2% above 1e-8.
///
/// In the last two ranges these fractions are not bounds: single values can be
/// much less accurate.
///
/// Returns NaN unless the arguments are finite and `z != 0`, and where no
/// method is accurate.
///
/// # Examples
///
/// ```
/// use few_special_functions::whittaker::whittaker_w_complex;
/// use num_complex::Complex64;
///
/// // W_{κ, κ − 1/2}(z) = e^{−z/2} z^κ
/// let kappa = Complex64::new(0.3, 0.0);
/// let z = Complex64::new(1.0, 2.0);
/// let v = whittaker_w_complex(kappa, kappa - 0.5, z);
/// let want = (-z / 2.0).exp() * z.powc(kappa);
/// assert!((v - want).norm() < 1e-13 * want.norm());
/// ```
pub fn whittaker_w_complex(kappa: Complex64, mu: Complex64, z: Complex64) -> Complex64 {
    whittaker_w_complex_checked(kappa, mu, z).unwrap_or(NAN)
}

/// [`whittaker_w_complex`], reporting a numerical failure instead of returning NaN.
///
/// # Errors
///
/// [`SpecialError::NoConvergence`] if a method reaches its cap, and
/// [`SpecialError::LossOfAccuracy`] if no method is accurate (see the module
/// documentation).
///
/// # Examples
///
/// ```
/// use few_special_functions::whittaker::{whittaker_w_complex, whittaker_w_complex_checked};
/// use num_complex::Complex64;
///
/// let (kappa, mu, z) = (Complex64::new(0.3, 0.1), Complex64::new(0.7, 0.0), Complex64::new(2.0, 1.0));
/// assert_eq!(whittaker_w_complex_checked(kappa, mu, z), Ok(whittaker_w_complex(kappa, mu, z)));
/// ```
pub fn whittaker_w_complex_checked(
    kappa: Complex64,
    mu: Complex64,
    z: Complex64,
) -> Result<Complex64, SpecialError> {
    if !in_complex_domain(kappa, mu, z, false) {
        return Ok(NAN);
    }
    w_core(kappa, mu, z)
}

/// Argument derivative of [`whittaker_w`].
///
/// Measured on the same grid as [`whittaker_w`]: relative error below 3e-13.
///
/// Returns NaN unless the arguments are finite and `z > 0`.
///
/// # Examples
///
/// ```
/// use few_special_functions::whittaker::d_whittaker_w;
///
/// // d/dz [e^{−z/2} z^κ] = (κ/z − 1/2) e^{−z/2} z^κ
/// let (kappa, z) = (0.3_f64, 2.5_f64);
/// let want = (kappa / z - 0.5) * (-z / 2.0).exp() * z.powf(kappa);
/// assert!((d_whittaker_w(kappa, kappa - 0.5, z) - want).abs() < 1e-13 * want.abs());
/// ```
pub fn d_whittaker_w(kappa: f64, mu: f64, z: f64) -> f64 {
    d_whittaker_w_checked(kappa, mu, z).unwrap_or(f64::NAN)
}

/// [`d_whittaker_w`], reporting a numerical failure instead of returning NaN.
///
/// # Errors
///
/// [`SpecialError::NoConvergence`] if a method reaches its cap, and
/// [`SpecialError::LossOfAccuracy`] if no method is accurate (see the module
/// documentation).
///
/// # Examples
///
/// ```
/// use few_special_functions::whittaker::{d_whittaker_w, d_whittaker_w_checked};
///
/// assert_eq!(d_whittaker_w_checked(0.3, 0.7, 2.0), Ok(d_whittaker_w(0.3, 0.7, 2.0)));
/// ```
pub fn d_whittaker_w_checked(kappa: f64, mu: f64, z: f64) -> Result<f64, SpecialError> {
    if !in_real_domain(kappa, mu, z) {
        return Ok(f64::NAN);
    }
    w_real_derivative(kappa, mu, z)
}

/// Argument derivative of [`whittaker_w_complex`].
///
/// Returns NaN unless the arguments are finite and `z != 0`.
///
/// # Examples
///
/// ```
/// use few_special_functions::whittaker::d_whittaker_w_complex;
/// use num_complex::Complex64;
///
/// // d/dz [e^{−z/2} z^κ] = (κ/z − 1/2) e^{−z/2} z^κ
/// let kappa = Complex64::new(0.3, 0.0);
/// let z = Complex64::new(1.0, 2.0);
/// let v = d_whittaker_w_complex(kappa, kappa - 0.5, z);
/// let want = (kappa / z - 0.5) * (-z / 2.0).exp() * z.powc(kappa);
/// assert!((v - want).norm() < 1e-13 * want.norm());
/// ```
pub fn d_whittaker_w_complex(kappa: Complex64, mu: Complex64, z: Complex64) -> Complex64 {
    d_whittaker_w_complex_checked(kappa, mu, z).unwrap_or(NAN)
}

/// [`d_whittaker_w_complex`], reporting a numerical failure instead of returning NaN.
///
/// # Errors
///
/// [`SpecialError::NoConvergence`] if a method reaches its cap, and
/// [`SpecialError::LossOfAccuracy`] if no method is accurate (see the module
/// documentation).
///
/// # Examples
///
/// ```
/// use few_special_functions::whittaker::{d_whittaker_w_complex, d_whittaker_w_complex_checked};
/// use num_complex::Complex64;
///
/// let (kappa, mu, z) = (Complex64::new(0.3, 0.1), Complex64::new(0.7, 0.0), Complex64::new(2.0, 1.0));
/// assert_eq!(d_whittaker_w_complex_checked(kappa, mu, z), Ok(d_whittaker_w_complex(kappa, mu, z)));
/// ```
pub fn d_whittaker_w_complex_checked(
    kappa: Complex64,
    mu: Complex64,
    z: Complex64,
) -> Result<Complex64, SpecialError> {
    if !in_complex_domain(kappa, mu, z, false) {
        return Ok(NAN);
    }
    d_w_core(kappa, mu, z)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::with_iteration_cap;

    #[test]
    fn negative_mu_whittaker_m_rejects_high_estimated_loss() {
        let accurate_case = (
            Complex64::new(-39.46353224925701, -5.3699990907822155),
            Complex64::new(-0.9039373689070196, -1.4111595824277519),
            Complex64::new(-45.74622343535925, 9.581446562688235),
        );
        let (kappa, mu, z) = accurate_case;
        let actual_m = whittaker_m_complex_checked(kappa, mu, z).unwrap();
        let actual_dm = d_whittaker_m_complex_checked(kappa, mu, z).unwrap();
        let expected_m = Complex64::new(-88.71287702754374, -49.87108116765831);
        let expected_dm = Complex64::new(55.49758581332683, -58.09900028073601);
        assert!((actual_m - expected_m).norm() / expected_m.norm() < 1e-10);
        assert!((actual_dm - expected_dm).norm() / expected_dm.norm() < 1e-10);

        let cases = [
            (
                Complex64::new(34.80423836688942, -8.674225464860907),
                Complex64::new(-0.9335290837266825, -5.176359798528891),
                Complex64::new(42.48527234862591, -8.475003853245267),
            ),
            (
                Complex64::new(-9.059152297314228, -0.9352624156454752),
                Complex64::new(-1.6535497436597169, -8.742634218030613),
                Complex64::new(16.919225505155183, 43.43847670867225),
            ),
            (
                Complex64::new(-5.294675586642427, 1.421597729940288),
                Complex64::new(-1.5642492383949573, -8.062350191224947),
                Complex64::new(4.734233815088075, 41.10982462421954),
            ),
        ];
        let expected = Err(SpecialError::LossOfAccuracy { family: FAMILY });
        for (kappa, mu, z) in cases {
            assert_eq!(whittaker_m_complex_checked(kappa, mu, z), expected);
            assert_eq!(d_whittaker_m_complex_checked(kappa, mu, z), expected);
        }
    }

    #[test]
    fn row_186_whittaker_m_and_derivative_report_loss_of_accuracy() {
        let kappa = Complex64::new(39.588326715425438, 7.4448998032120741);
        let mu = Complex64::new(-28.393907744701693, 7.9520805277283628);
        let z = Complex64::new(30.803674494186073, 51.16378673087209);

        // mpmath at 100 and 200 dps agrees to about 4e-102 relative:
        // M = -9.532030237593182e-46 - 6.336851634045826e-47i,
        // M' = 2.101700327293761e-46 + 6.824625966330866e-46i.

        let expected = Err(SpecialError::LossOfAccuracy { family: FAMILY });
        assert_eq!(whittaker_m_complex_checked(kappa, mu, z), expected);
        assert_eq!(d_whittaker_m_complex_checked(kappa, mu, z), expected);
    }

    #[test]
    fn iteration_caps_report_no_convergence() {
        let expected = Some(SpecialError::no_convergence(FAMILY, 1));
        with_iteration_cap(1, || {
            // The Kummer series; for W through the connection formula.
            assert_eq!(whittaker_m_checked(0.3, 0.7, 2.0).err(), expected);
            assert!(whittaker_m(0.3, 0.7, 2.0).is_nan());
            assert_eq!(whittaker_w_checked(0.3, 0.7, 2.0).err(), expected);
            assert!(d_whittaker_w(0.3, 0.7, 2.0).is_nan());
            // The quadrature of the integral representation (integer 2 mu).
            assert_eq!(whittaker_w_checked(0.3, 1.0, 2.0).err(), expected);
            // The recurrence in kappa.
            assert_eq!(whittaker_w_checked(4.2, 1.0, 2.0).err(), expected);
            // The radial propagation.
            let z = Complex64::new(0.0, 20.0);
            let (kappa, mu) = (Complex64::new(0.3, 0.0), Complex64::new(0.7, 0.0));
            assert_eq!(whittaker_m_complex_checked(kappa, mu, z).err(), expected);
            assert!(d_whittaker_w_complex(kappa, mu, -z).re.is_nan());
        });
    }

    #[test]
    fn large_negative_m_uses_stable_kummer_near_imaginary_axis() {
        let kappa = Complex64::new(1.024019861060772, -0.3754638381858566);
        let mu = Complex64::new(0.36834751109606589, -2.8660140107476888);
        let z = Complex64::new(-11.577690197300868, -696.88701543397349);
        assert!(!m_is_polynomial(kappa, mu, z));

        let expected_m = Complex64::new(-0.6775157849184251, 1.8060837915919472);
        let expected_dm = Complex64::new(0.3357596250387869, -0.9031420055949674);
        let value = m_core(kappa, mu, z).unwrap();
        let derivative = d_whittaker_m_complex_checked(kappa, mu, z).unwrap();
        assert!((value - expected_m).norm() / expected_m.norm() < 1e-12);
        assert!((derivative - expected_dm).norm() / expected_dm.norm() < 1e-12);
    }

    #[test]
    fn large_negative_m_falls_back_when_stable_formula_has_high_loss() {
        let kappa = Complex64::new(2.832505323583085, 6.030548139244747);
        let mu = Complex64::new(-2.139739302857489, 2.4456581778925814);
        let z = Complex64::new(-683.2590791865734, -0.09825301885700938);
        let expected_m = Complex64::new(-1.925361861317003e158, -5.607001888628452e158);
        let expected_dm = Complex64::new(9.217656738801886e157, 2.843928664580458e158);

        let formula = m_formula_for_m(kappa, mu, z).unwrap();
        let derivative_formula = d_m_formula_for_m(kappa, mu, z).unwrap();
        assert!(finite(formula.value) && formula.loss() > MAX_LARGE_M_FORMULA_LOSS);
        assert!(
            finite(derivative_formula.value)
                && derivative_formula.loss() > MAX_LARGE_M_FORMULA_LOSS
        );
        assert!((formula.value - expected_m).norm() / expected_m.norm() > 0.3);
        assert!((derivative_formula.value - expected_dm).norm() / expected_dm.norm() > 0.3);

        let propagated = propagate_m(kappa, mu, z)
            .unwrap()
            .map(|estimate| estimate.value);
        assert!((propagated[0] - expected_m).norm() / expected_m.norm() < 5e-9);
        assert!((propagated[1] - expected_dm).norm() / expected_dm.norm() < 5e-9);
        assert_eq!(m_core(kappa, mu, z).unwrap(), propagated[0]);
        assert_eq!(
            d_whittaker_m_complex_checked(kappa, mu, z).unwrap(),
            propagated[1]
        );
    }

    #[test]
    fn large_negative_m_keeps_accurate_formula_at_medium_loss() {
        let kappa = Complex64::new(0.34590014460806984, 2.7878655372475194);
        let mu = Complex64::new(3.2023976319736445, -1.6950817420652688);
        let z = Complex64::new(-347.27063622521655, 91.56747872757957);
        let expected_m = Complex64::new(7.28705063755434e80, -7.115478916534469e80);
        let expected_dm = Complex64::new(-3.69199148736163e80, 3.494886156197455e80);
        let formula = m_formula_for_m(kappa, mu, z).unwrap();
        let derivative_formula = d_m_formula_for_m(kappa, mu, z).unwrap();
        assert!(formula.loss() < MAX_M_SERIES_LOSS);
        assert!(derivative_formula.loss() > MAX_M_SERIES_LOSS);
        assert!(derivative_formula.loss() <= MAX_LARGE_M_FORMULA_LOSS);
        assert!((m_core(kappa, mu, z).unwrap() - expected_m).norm() / expected_m.norm() < 1e-10);
        assert!(
            (d_whittaker_m_complex_checked(kappa, mu, z).unwrap() - expected_dm).norm()
                / expected_dm.norm()
                < 1e-10
        );
        assert_eq!(m_core(kappa, mu, z).unwrap(), formula.value);
        assert_eq!(
            d_whittaker_m_complex_checked(kappa, mu, z).unwrap(),
            derivative_formula.value
        );
    }

    #[test]
    fn large_negative_m_falls_back_when_stable_kummer_overflows() {
        let kappa = Complex64::new(0.0, 0.0);
        let mu = Complex64::new(0.0, 0.0);
        let z = Complex64::new(-800.0, 0.0);
        assert!(!m_is_polynomial(kappa, mu, z));

        let m_formula = m_formula_for_m(kappa, mu, z);
        let dm_formula = d_m_formula_for_m(kappa, mu, z);
        assert!(m_formula.as_ref().is_err() || !finite(m_formula.as_ref().unwrap().value));
        assert!(dm_formula.as_ref().is_err() || !finite(dm_formula.as_ref().unwrap().value));

        let propagated = propagate_m(kappa, mu, z)
            .unwrap()
            .map(|estimate| estimate.value);
        assert!(finite(propagated[0]));
        assert!(finite(propagated[1]));
        assert_eq!(m_core(kappa, mu, z).unwrap(), propagated[0]);
        assert_eq!(
            d_whittaker_m_complex_checked(kappa, mu, z).unwrap(),
            propagated[1]
        );
    }

    #[test]
    fn values_without_accurate_digits_are_errors() {
        let expected = Some(SpecialError::LossOfAccuracy { family: FAMILY });
        let kappa = Complex64::new(25.0, 8.0);
        let mu = Complex64::new(14.0, -2.0);
        let z = Complex64::new(-2.5, 45.0);
        assert_eq!(whittaker_w_complex_checked(kappa, mu, z).err(), expected);
        assert_eq!(d_whittaker_w_complex_checked(kappa, mu, z).err(), expected);
        assert!(whittaker_w_complex(kappa, mu, z).re.is_nan());
        assert!(d_whittaker_w_complex(kappa, mu, z).re.is_nan());
    }

    /// The relative error is unbounded at a zero, but the value there is not wrong.
    #[test]
    fn zeros_are_not_errors() {
        let mut zeros = 0;
        for (kappa, mu) in [(7.8, 1.0), (12.4, 3.3)] {
            for function in [whittaker_w_checked, d_whittaker_w_checked] {
                let value = |z: f64| function(kappa, mu, z).unwrap();
                for step in 8..50 {
                    let (mut low, mut high) = (step as f64, (step + 1) as f64);
                    let sign = value(low).signum();
                    if value(high).signum() == sign {
                        continue;
                    }
                    zeros += 1;
                    while low.next_up() < high {
                        let middle = low + (high - low) / 2.0;
                        if value(middle).signum() == sign {
                            low = middle;
                        } else {
                            high = middle;
                        }
                    }
                }
            }
        }
        assert!(zeros >= 10, "{zeros}");
    }

    #[test]
    fn arguments_outside_the_domain_give_nan() {
        assert!(whittaker_w(0.2, 0.3, -1.0).is_nan());
        assert!(whittaker_m(0.2, 0.3, 0.0).is_nan());
        assert!(whittaker_m(f64::NAN, 0.3, 1.0).is_nan());
        assert!(d_whittaker_m(0.2, -0.5, 1.0).is_nan());
        let zero = Complex64::new(0.0, 0.0);
        assert!(whittaker_w_complex(zero, zero, zero).re.is_nan());
    }
}
