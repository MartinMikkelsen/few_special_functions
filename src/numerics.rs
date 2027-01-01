//! Internal numerical building blocks.
//!
//! Written for this crate from published formulas; no code was ported.
//!
//! - complex log-gamma: the Lanczos approximation with the common g = 7,
//!   nine-coefficient set, and the reflection formula (DLMF section 5.5);
//! - digamma: recurrence and reflection (DLMF section 5.5) and the asymptotic
//!   expansion (DLMF section 5.11);
//! - Kummer `M` and regularized `M`: the power series and Kummer's
//!   transformation (DLMF section 13.2);
//! - Tricomi `U` and, where its series cancels, Kummer `M`: the large-`z`
//!   expansion (DLMF section 13.7) and Taylor-series integration of Kummer's
//!   equation (DLMF 13.2.1);
//! - Riemann zeta for real `s`: Euler–Maclaurin summation (DLMF section 25.2)
//!   and the functional equation (DLMF section 25.4);
//! - upper incomplete gamma: DLMF 8.7.1 and 8.9.2;
//! - adaptive 15-point Gauss–Kronrod quadrature.

use crate::SpecialError;
use crate::error::iteration_cap;
use num_complex::Complex64;
use std::f64::consts::PI;

const LANCZOS_COEFFICIENTS: [f64; 9] = [
    0.999_999_999_999_809_9,
    676.520_368_121_885_1,
    -1_259.139_216_722_402_8,
    771.323_428_777_653_1,
    -176.615_029_162_140_6,
    12.507_343_278_686_905,
    -0.138_571_095_265_720_12,
    9.984_369_578_019_572e-6,
    1.505_632_735_149_311_6e-7,
];

fn sin_pi_complex(z: Complex64) -> Complex64 {
    sin_pi_offset(z, NO_OFFSET)
}

/// `sin(π(z + offset))` for an `offset` that may be lost in the sum `z + offset`.
fn sin_pi_offset(z: Complex64, offset: Complex64) -> Complex64 {
    let nearest = z.re.round();
    let reduced = z.re - nearest + offset.re;
    let im = z.im + offset.im;
    let parity = if nearest.rem_euclid(2.0) == 0.0 {
        1.0
    } else {
        -1.0
    };
    Complex64::new(
        parity * (PI * reduced).sin() * (PI * im).cosh(),
        parity * (PI * reduced).cos() * (PI * im).sinh(),
    )
}

pub(crate) fn log_gamma_complex(z: Complex64) -> Complex64 {
    if z.re < 0.5 {
        return Complex64::new(PI.ln(), 0.0)
            - sin_pi_complex(z).ln()
            - log_gamma_complex(Complex64::new(1.0, 0.0) - z);
    }

    let shifted = z - Complex64::new(1.0, 0.0);
    let mut series = Complex64::new(LANCZOS_COEFFICIENTS[0], 0.0);
    for (index, coefficient) in LANCZOS_COEFFICIENTS.iter().enumerate().skip(1) {
        series += coefficient / (shifted + Complex64::new(index as f64, 0.0));
    }
    let t = shifted + Complex64::new(7.5, 0.0);
    Complex64::new(0.5 * (2.0 * PI).ln(), 0.0) + (shifted + Complex64::new(0.5, 0.0)) * t.ln() - t
        + series.ln()
}

pub(crate) fn gamma_complex(z: Complex64) -> Complex64 {
    log_gamma_complex(z).exp()
}

pub(crate) fn digamma_complex(z: Complex64) -> Complex64 {
    if z.re < 0.5 {
        let pi_z = Complex64::new(PI, 0.0) * z;
        return digamma_complex(Complex64::new(1.0, 0.0) - z)
            - Complex64::new(PI, 0.0) * pi_z.cos() / pi_z.sin();
    }

    let mut value = Complex64::new(0.0, 0.0);
    let mut w = z;
    while w.re < 12.0 {
        value -= Complex64::new(1.0, 0.0) / w;
        w += Complex64::new(1.0, 0.0);
    }

    let inverse = Complex64::new(1.0, 0.0) / w;
    let inverse_squared = inverse * inverse;
    value + w.ln()
        - 0.5 * inverse
        - inverse_squared
            * (1.0 / 12.0
                + inverse_squared
                    * (-1.0 / 120.0
                        + inverse_squared
                            * (1.0 / 252.0
                                + inverse_squared
                                    * (-1.0 / 240.0
                                        + inverse_squared
                                            * (1.0 / 132.0
                                                + inverse_squared * (-691.0 / 32_760.0))))))
}

/// Cap on the terms of the Kummer series.
pub(crate) const MAX_KUMMER_TERMS: usize = 100_000;

/// Whether every component of the arguments is finite.
fn all_finite(values: &[Complex64]) -> bool {
    values
        .iter()
        .all(|value| value.re.is_finite() && value.im.is_finite())
}

/// The terms of the Kummer series reach about `e^|z|` and its sum about
/// `e^(Re z)`. Beyond this difference of the exponents the series is not used.
const MAX_SERIES_LOSS: f64 = 3.0;

/// Largest ratio of a term to the sum at which the Kummer series is accurate.
const MAX_TERM_RATIO: f64 = 64.0;
/// Maximum estimated rounding-error growth accepted for Kummer M.
pub(crate) const MAX_KUMMER_LOSS: f64 = 1e13;
/// Error estimates within this factor do not reliably distinguish the two
/// independent Kummer paths; prefer regularized continuation in that range.
pub(crate) const KUMMER_ESTIMATE_TIE_FACTOR: f64 = 8.0;

/// A value of Kummer's function with its estimated error.
#[derive(Clone, Copy)]
pub(crate) struct KummerEstimate {
    pub(crate) value: Complex64,
    /// Estimated absolute error, in units of machine epsilon. Unlike the
    /// relative [`loss`](Self::loss), it is meaningful where `value` vanishes.
    pub(crate) size: f64,
}

impl KummerEstimate {
    /// The product with `factor`, whose own relative error is `loss`.
    fn scaled(self, factor: Complex64, loss: f64) -> Self {
        let value = factor * self.value;
        Self {
            value,
            size: factor.norm() * self.size + loss * value.norm(),
        }
    }

    /// Estimated rounding-error growth: the size relative to the value.
    /// Infinite at a zero, unless the value and its error both underflow.
    pub(crate) fn loss(&self) -> f64 {
        if self.value == Complex64::new(0.0, 0.0) && self.size < f64::MIN_POSITIVE {
            return 0.0;
        }
        // The modulus of a partly overflowed sum can be infinite while both of
        // its components are finite.
        let norm = self.value.norm();
        let loss = self.size / norm;
        if norm.is_finite() && loss.is_finite() {
            loss
        } else {
            f64::INFINITY
        }
    }
}

/// Whether the errors of a function and its derivative, given as `(modulus,
/// absolute error in units of machine epsilon)`, are below `max_loss` relative
/// to the larger of the two. `unit` converts the derivative to the units of the
/// function.
///
/// Solutions of a second-order linear equation have no common zero with their
/// derivatives at an ordinary point, so this accepts accurate values next to a
/// zero, where the relative error is unbounded.
pub(crate) fn accurate_next_to_zero(
    (value, size): (f64, f64),
    (derivative, derivative_size): (f64, f64),
    unit: f64,
    max_loss: f64,
) -> bool {
    size + unit * derivative_size <= max_loss * value.max(unit * derivative)
}

/// Whether the Kummer series has enough geometric cancellation to use its
/// regularized evaluation path.
pub(crate) fn kummer_m_terms_may_cancel(z: Complex64) -> bool {
    z.norm() - z.re > MAX_SERIES_LOSS
}

/// Largest `|z|` at which [`continue_regularized_series`] tries the series.
const MAX_SERIES_START: f64 = 8.0;

const COMPLEX_NAN: Complex64 = Complex64::new(f64::NAN, f64::NAN);

/// Kummer's function `M(a, b, z)` by its power series (DLMF 13.2.2), after
/// Kummer's transformation (DLMF 13.2.39) when `Re z < 0`. The series stops
/// when a term past the zeros of `Re b + n` falls below `4 ε max(1, |sum|)`; reaching
/// [`MAX_KUMMER_TERMS`] reports [`SpecialError::NoConvergence`] for `family`.
/// Where its terms cancel, the direct series and regularized evaluation are
/// compared by their estimated rounding-error growth. If neither estimate is
/// below [`MAX_KUMMER_LOSS`], the function reports [`SpecialError::LossOfAccuracy`],
/// except next to a zero (see [`accurate_next_to_zero`]).
/// Arguments that are not finite give NaN.
pub(crate) fn kummer_m(
    a: Complex64,
    b: Complex64,
    z: Complex64,
    family: &'static str,
) -> Result<Complex64, SpecialError> {
    let estimate = kummer_m_estimate(a, b, z, family)?;
    check_kummer_estimate(estimate, (a, b, z), family, || {
        // dM/dz = (a/b) M(a + 1, b + 1, z)
        Ok(kummer_m_estimate(a + 1.0, b + 1.0, z, family)?.scaled(a / b, 0.0))
    })
}

/// The value of `estimate` if it is accurate, where `derivative` gives the
/// derivative in `z` of the estimated function.
fn check_kummer_estimate(
    estimate: KummerEstimate,
    (a, b, z): (Complex64, Complex64, Complex64),
    family: &'static str,
    derivative: impl FnOnce() -> Result<KummerEstimate, SpecialError>,
) -> Result<Complex64, SpecialError> {
    if estimate.loss() <= MAX_KUMMER_LOSS || !all_finite(&[estimate.value]) {
        return Ok(estimate.value);
    }
    // The scale of z d/dz in Kummer's equation, as in `continue_regularized_series`.
    let unit = z.norm() / (1.0 + a.norm() + b.norm());
    if let Ok(derivative) = derivative()
        && accurate_next_to_zero(
            (estimate.value.norm(), estimate.size),
            (derivative.value.norm(), derivative.size),
            unit,
            MAX_KUMMER_LOSS,
        )
    {
        return Ok(estimate.value);
    }
    Err(SpecialError::LossOfAccuracy { family })
}

/// Kummer M with its estimated error, which the caller must check. Arguments
/// that are not finite give NaN.
pub(crate) fn kummer_m_estimate(
    a: Complex64,
    b: Complex64,
    z: Complex64,
    family: &'static str,
) -> Result<KummerEstimate, SpecialError> {
    if !all_finite(&[a, b, z]) {
        return Ok(KummerEstimate {
            value: COMPLEX_NAN,
            size: 0.0,
        });
    }
    if z.re < 0.0 {
        return Ok(kummer_m_estimate(b - a, b, -z, family)?.scaled(z.exp(), 16.0));
    }
    let direct = kummer_m_series(a, NO_OFFSET, b, z, family)
        .map(|(value, size)| KummerEstimate { value, size });
    let direct_needs_alternative = match &direct {
        Ok(estimate) => estimate.loss() > MAX_KUMMER_LOSS,
        Err(_) => true,
    };
    let try_regularized = kummer_m_terms_may_cancel(z) || direct_needs_alternative;
    let regularized = if try_regularized && !is_nonpositive_integer(a) {
        let gamma = gamma_complex(b);
        if all_finite(&[gamma]) {
            Some(
                kummer_m_regularized_estimate(a, b, z, family).map(|estimate| {
                    // Include the rounding in Γ(b) and the final multiplication.
                    estimate.scaled(gamma, 64.0)
                }),
            )
        } else {
            None
        }
    } else {
        None
    };
    select_kummer_estimate([Some(direct), regularized], family)
}

fn select_kummer_estimate(
    candidates: [Option<Result<KummerEstimate, SpecialError>>; 2],
    family: &'static str,
) -> Result<KummerEstimate, SpecialError> {
    let best = best_kummer_estimate(candidates, family)?;
    if let [Some(Ok(direct)), Some(Ok(regularized))] = candidates
        && all_finite(&[direct.value, regularized.value])
        && direct.loss() <= MAX_KUMMER_LOSS
        && regularized.loss() <= MAX_KUMMER_LOSS
        && regularized.size <= KUMMER_ESTIMATE_TIE_FACTOR * direct.size
    {
        return Ok(regularized);
    }
    Ok(best)
}

/// The finite candidate with the smallest absolute error. Relative errors do not
/// rank candidates next to a zero, where an inaccurate value is the larger one.
fn best_kummer_estimate<const N: usize>(
    candidates: [Option<Result<KummerEstimate, SpecialError>>; N],
    family: &'static str,
) -> Result<KummerEstimate, SpecialError> {
    let mut best = None;
    let mut last_error = None;
    let mut had_result = false;
    for candidate in candidates.into_iter().flatten() {
        match candidate {
            Ok(estimate) => {
                had_result = true;
                if all_finite(&[estimate.value])
                    && best.is_none_or(|current: KummerEstimate| estimate.size < current.size)
                {
                    best = Some(estimate);
                }
            }
            Err(error) => last_error = Some(error),
        }
    }
    if let Some(best) = best {
        return Ok(best);
    }
    if had_result || matches!(last_error, Some(SpecialError::LossOfAccuracy { .. })) {
        Err(SpecialError::LossOfAccuracy { family })
    } else {
        Err(last_error.unwrap_or_else(|| SpecialError::no_convergence(family, MAX_KUMMER_TERMS)))
    }
}

const NO_OFFSET: Complex64 = Complex64::new(0.0, 0.0);

/// The power series of [`kummer_m`] without the transformation, for `M(a +
/// a_offset, b, z)` with an offset of the order of the rounding error of `a`,
/// and the size of its terms: the larger of the moduli of the largest term and
/// of the sum.
pub(crate) fn kummer_m_series(
    a: Complex64,
    a_offset: Complex64,
    b: Complex64,
    z: Complex64,
    family: &'static str,
) -> Result<(Complex64, f64), SpecialError> {
    let mut peak = 1.0_f64;
    let mut sum = Complex64::new(1.0, 0.0);
    let mut compensation = Complex64::new(0.0, 0.0);
    let mut term = Complex64::new(1.0, 0.0);

    let max_terms = iteration_cap(MAX_KUMMER_TERMS);
    for index in 1..=max_terms {
        let previous = (index - 1) as f64;
        term *= (a + previous + a_offset) * z / ((b + previous) * index as f64);
        peak = peak.max(term.norm());

        let corrected = term - compensation;
        let next = sum + corrected;
        compensation = (next - sum) - corrected;
        sum = next;
        // Until the b + n nearest to zero has divided a term, the later terms
        // need not be small.
        let past_small_divisors = b.re + previous > 0.0 || term == Complex64::new(0.0, 0.0);
        if past_small_divisors && term.norm() <= 4.0 * f64::EPSILON * sum.norm().max(1.0) {
            return Ok((sum, peak.max(sum.norm())));
        }
    }
    Err(SpecialError::no_convergence(family, max_terms))
}

pub(crate) fn reciprocal_gamma(z: Complex64) -> Complex64 {
    if z.im == 0.0 && z.re <= 0.0 && z.re == z.re.round() {
        Complex64::new(0.0, 0.0)
    } else if z.re < 0.5 {
        sin_pi_complex(z) * gamma_complex(1.0 - z) / PI
    } else {
        (-log_gamma_complex(z)).exp()
    }
}

/// `1/Γ(z + offset)` for an `offset` of the order of the rounding error of `z`.
/// It matters next to the poles of Γ, where `1/Γ` is proportional to the
/// distance from the pole.
pub(crate) fn reciprocal_gamma_offset(z: Complex64, offset: Complex64) -> Complex64 {
    if z.re < 0.5 {
        sin_pi_offset(z, offset) * gamma_complex(1.0 - z) / PI
    } else {
        reciprocal_gamma(z)
    }
}

fn cos_pi_complex(z: Complex64) -> Complex64 {
    let nearest = z.re.round();
    let reduced = z.re - nearest;
    let parity = if nearest.rem_euclid(2.0) == 0.0 {
        1.0
    } else {
        -1.0
    };
    Complex64::new(
        parity * (PI * reduced).cos() * (PI * z.im).cosh(),
        -parity * (PI * reduced).sin() * (PI * z.im).sinh(),
    )
}

/// `1/Γ(z)` and its derivative `−ψ(z)/Γ(z)`. Both are entire; for `Re z < 1/2`
/// they come from the reflection formula `1/Γ(z) = Γ(1 − z) sin(πz)/π`, so the
/// derivative is finite at the poles of Γ, where it equals `(−1)^k k!` at
/// `z = −k`. Every term of [`regularized_series`] inherits the error of the
/// value, so real `z` uses the real Γ, which is accurate to the last digit.
fn reciprocal_gamma_with_derivative(z: Complex64) -> (Complex64, Complex64) {
    if z.re < 0.5 {
        let one_minus_z = Complex64::new(1.0, 0.0) - z;
        let gamma_reflected = gamma_complex(one_minus_z);
        let sin = sin_pi_complex(z);
        (
            sin * gamma_reflected / PI,
            gamma_reflected * (cos_pi_complex(z) - digamma_complex(one_minus_z) * sin / PI),
        )
    } else {
        // Γ overflows beyond 171.
        let value = if z.im == 0.0 && z.re < 170.0 {
            Complex64::from(1.0 / libm::tgamma(z.re))
        } else {
            (-log_gamma_complex(z)).exp()
        };
        (value, -digamma_complex(z) * value)
    }
}

/// Whether the series of [`kummer_m_regularized`] may stop at `index`: past
/// the leading terms, and past the zeros of `1/Γ(b + n)` at a nonpositive
/// integer `b`, which would otherwise end the sum at a run of zero terms.
fn regularized_series_may_stop(index: usize, b: Complex64) -> bool {
    index >= 8 && b.re + index as f64 > 0.0
}

/// A Kahan compensated sum that also records the largest term added.
struct CompensatedSum {
    sum: Complex64,
    compensation: Complex64,
    peak: f64,
}

impl CompensatedSum {
    fn new(start: Complex64) -> Self {
        Self {
            sum: start,
            compensation: Complex64::new(0.0, 0.0),
            peak: start.norm(),
        }
    }

    fn add(&mut self, term: Complex64) {
        let corrected = term - self.compensation;
        let next = self.sum + corrected;
        self.compensation = (next - self.sum) - corrected;
        self.sum = next;
        self.peak = self.peak.max(term.norm());
    }

    /// Whether `term` is below `4 ε max(|sum|, ε peak)`.
    ///
    /// The bound is relative: a regularized sum can be as small as `1/Γ(b)`,
    /// so an absolute floor would stop it early. The `ε peak` floor ends a
    /// sum that cancels to zero.
    fn negligible(&self, term: Complex64) -> bool {
        term.norm() <= 4.0 * f64::EPSILON * self.sum.norm().max(f64::EPSILON * self.peak)
    }
}

/// `M(a, b, z) / Γ(b)`, with the same transformation, cap and treatment of
/// non-finite arguments as [`kummer_m`]. A continuation whose estimated loss is
/// greater than [`MAX_KUMMER_LOSS`] reports [`SpecialError::LossOfAccuracy`],
/// except next to a zero.
///
/// The power series (DLMF 13.2.4) is used where its terms do not cancel, and,
/// without the transformation, where it is a polynomial. Elsewhere the value comes from the two large-`z`
/// expansions of `U` (DLMF 13.2.41) if both reach double precision, and
/// otherwise from [`continue_regularized_series`].
pub(crate) fn kummer_m_regularized(
    a: Complex64,
    b: Complex64,
    z: Complex64,
    family: &'static str,
) -> Result<Complex64, SpecialError> {
    let estimate = kummer_m_regularized_estimate(a, b, z, family)?;
    check_kummer_estimate(estimate, (a, b, z), family, || {
        // With w = M(a, b, z)/Γ(b), dw/dz = a M(a + 1, b + 1, z)/Γ(b + 1).
        Ok(kummer_m_regularized_estimate(a + 1.0, b + 1.0, z, family)?.scaled(a, 0.0))
    })
}

fn kummer_m_regularized_estimate(
    a: Complex64,
    b: Complex64,
    z: Complex64,
    family: &'static str,
) -> Result<KummerEstimate, SpecialError> {
    if !all_finite(&[a, b, z]) {
        return Ok(KummerEstimate {
            value: COMPLEX_NAN,
            size: 0.0,
        });
    }
    if is_nonpositive_integer(a) {
        // A polynomial, whose terms cancel least for Re z < 0.
        return Ok(regularized_series::<1>(a, b, z, family)?.estimate());
    }
    if is_nonpositive_integer(b) {
        // DLMF 13.2.5 with n = 1 - b. The value is proportional to (a)_n, which
        // can be small, and b - a would lose digits of it.
        let n = 1.0 - b.re;
        let mut factor = Complex64::new(1.0, 0.0);
        let mut index = 0.0;
        while index < n && all_finite(&[factor]) && factor.norm() > f64::MIN_POSITIVE {
            factor *= (a + index) * z;
            index += 1.0;
        }
        if index == n && all_finite(&[factor]) && factor.norm() > f64::MIN_POSITIVE {
            let estimate = kummer_m_regularized_estimate(a + n, (1.0 + n).into(), z, family)?;
            return Ok(estimate.scaled(factor, 16.0 * n));
        }
    }
    if z.re < 0.0 {
        return Ok(kummer_m_regularized_estimate(b - a, b, -z, family)?.scaled(z.exp(), 16.0));
    }
    let direct = regularized_series::<1>(a, b, z, family).map(|series| series.estimate());
    if let Ok(estimate) = &direct
        && estimate.loss() <= MAX_TERM_RATIO
    {
        return Ok(*estimate);
    }
    if let Some(value) = kummer_m_regularized_asymptotic(a, b, z) {
        return Ok(KummerEstimate {
            value,
            size: 16.0 * value.norm(),
        });
    }
    Ok(continue_regularized_series::<1>(a, b, z, family)?.estimate())
}

/// `M(a, b, z) / Γ(b)` for `Re z >= 0` from DLMF 13.2.41, or `None` unless the
/// large-`z` expansions of both `U` reach double precision and their terms do
/// not cancel.
fn kummer_m_regularized_asymptotic(a: Complex64, b: Complex64, z: Complex64) -> Option<Complex64> {
    let (first, _) = tricomi_u_asymptotic(a, b, z)?;
    let (second, _) = tricomi_u_asymptotic(b - a, b, -z)?;
    // -z is e^(-πi) z above the real axis and e^(πi) z below it.
    let sign = if z.im > 0.0 { 1.0 } else { -1.0 };
    // e^(±πix) from the real and imaginary parts of x: cos(πx) ± i sin(πx) cancels.
    let exp_pi_i = |x: Complex64| {
        let real = Complex64::from(x.re);
        Complex64::new(cos_pi_complex(real).re, sign * sin_pi_complex(real).re)
            * (-sign * PI * x.im).exp()
    };
    let first = exp_pi_i(a) * reciprocal_gamma(b - a) * first;
    let second = exp_pi_i(a - b) * reciprocal_gamma(a) * z.exp() * second;
    let value = first + second;
    (all_finite(&[value]) && first.norm() + second.norm() <= 16.0 * value.norm()).then_some(value)
}

/// The sums of [`regularized_series`].
struct RegularizedSeries<const N: usize> {
    /// `(w, z dw/dz)` for `w = M/Γ(b)` and, if `N = 3`, its derivatives in `a`
    /// and `b`.
    solutions: [(Complex64, Complex64); N],
    /// Largest ratio of a term to its sum, over the `N` sums of `w`.
    loss: f64,
    /// Estimated absolute error of `M/Γ(b)`, in units of machine epsilon.
    size: f64,
}

impl RegularizedSeries<1> {
    fn estimate(&self) -> KummerEstimate {
        KummerEstimate {
            value: self.solutions[0].0,
            size: self.size,
        }
    }
}

/// `M(a, b, z) / Γ(b)` by its power series (DLMF 13.2.4), and for `N = 3` its
/// partial derivatives in `a` and `b` by the series differentiated term by term.
///
/// With `c_n = (a)_n zⁿ / n!`, the terms are `c_n / Γ(b + n)`,
/// `(∂c_n/∂a) / Γ(b + n)` and `c_n (1/Γ)′(b + n)`. `∂c_n/∂a` follows the
/// recurrence of `c_n`, so it stays finite where `(a)_n` vanishes. Once
/// `Re b + n > 1/2`, the terms follow from the ones before, so that `c_n` alone
/// cannot overflow. The series stops when each term falls below
/// `4 ε max(|sum|, ε max_n |term_n|)` of its own sum.
fn regularized_series<const N: usize>(
    a: Complex64,
    b: Complex64,
    z: Complex64,
    family: &'static str,
) -> Result<RegularizedSeries<N>, SpecialError> {
    let zero = Complex64::new(0.0, 0.0);
    // The first N of c_n/Γ(b+n), (∂c_n/∂a)/Γ(b+n), c_n (1/Γ)′(b+n).
    let mut coefficient = [Complex64::new(1.0, 0.0), zero];
    let (reciprocal, reciprocal_derivative) = reciprocal_gamma_with_derivative(b);
    let mut terms = [reciprocal, zero, reciprocal_derivative];
    let mut digamma = zero;
    let mut sums: [CompensatedSum; N] = std::array::from_fn(|k| CompensatedSum::new(terms[k]));
    let mut derivatives: [CompensatedSum; N] = std::array::from_fn(|_| CompensatedSum::new(zero));
    let max_terms = iteration_cap(MAX_KUMMER_TERMS);
    for index in 1..=max_terms {
        let previous = (index - 1) as f64;
        let factor = z / index as f64;
        let a_previous = a + previous;
        let b_previous = b + previous;
        if b_previous.re > 0.5 {
            if N > 1 {
                if digamma == zero {
                    digamma = digamma_complex(b_previous);
                }
                digamma += 1.0 / b_previous;
            }
            let ratio = factor / b_previous;
            terms[1] = (terms[1] * a_previous + terms[0]) * ratio;
            terms[0] *= a_previous * ratio;
            terms[2] = -digamma * terms[0];
        } else {
            coefficient[1] = (coefficient[1] * a_previous + coefficient[0]) * factor;
            coefficient[0] *= a_previous * factor;
            let (reciprocal, reciprocal_derivative) =
                reciprocal_gamma_with_derivative(b + index as f64);
            terms = [
                coefficient[0] * reciprocal,
                coefficient[1] * reciprocal,
                coefficient[0] * reciprocal_derivative,
            ];
        }
        for k in 0..N {
            sums[k].add(terms[k]);
            derivatives[k].add(index as f64 * terms[k]);
        }
        if regularized_series_may_stop(index, b)
            && (0..N).all(|k| {
                sums[k].negligible(terms[k]) && derivatives[k].negligible(index as f64 * terms[k])
            })
        {
            return Ok(RegularizedSeries {
                solutions: std::array::from_fn(|k| (sums[k].sum, derivatives[k].sum)),
                loss: sums
                    .iter()
                    .map(|sum| sum.peak / sum.sum.norm())
                    .fold(0.0, f64::max),
                size: sums[0].peak,
            });
        }
    }
    Err(SpecialError::no_convergence(family, max_terms))
}

/// The values of [`regularized_series`] at `z`, `Re z >= 0`, or `None` where its
/// terms cancel. The series is summed only where the exponents allow an accurate
/// sum, or where `a` is so close to a nonpositive integer that `M` is nearly a
/// polynomial. There `1/Γ(a)` is small, and [`continue_regularized_series`]
/// loses digits.
fn accurate_regularized_series<const N: usize>(
    a: Complex64,
    b: Complex64,
    z: Complex64,
    family: &'static str,
) -> Result<Option<RegularizedSeries<N>>, SpecialError> {
    let nearest = a.re.round();
    let nearly_polynomial = nearest <= 0.0 && (a - nearest).norm() < 0.01;
    if z.norm() - z.re > MAX_SERIES_LOSS && !nearly_polynomial {
        return Ok(None);
    }
    let series = regularized_series::<N>(a, b, z, family)?;
    Ok((series.loss <= MAX_TERM_RATIO).then_some(series))
}

/// The values of [`regularized_series`] at `z`, `Re z >= 0`, where the series
/// itself cancels: it is summed at a smaller argument on the ray through `z`
/// and Kummer's equation, with its derivatives in `a` and `b`, is integrated
/// outward from there by Taylor series.
///
/// On this half-plane M does not decrease relative to the other solutions as
/// `|z|` grows, unless `1/Γ(a)` is small, so the integration is stable. Next to
/// a nonpositive integer `b`, the derivative in `b` behaves like `z^0` for `|z|`
/// up to about `|b|`, and rounding errors like `z^(1-b)`. The integration
/// starts where the product of this growth and the cancellation in the series
/// is smallest.
fn continue_regularized_series<const N: usize>(
    a: Complex64,
    b: Complex64,
    z: Complex64,
    family: &'static str,
) -> Result<RegularizedSeries<N>, SpecialError> {
    let radius = z.norm();
    let (reach, exponent) = if N > 1 && b.re < 1.0 {
        (radius.min(b.norm()), 1.0 - b.re)
    } else {
        (0.0, 0.0)
    };
    let mut trial = radius.min(MAX_SERIES_START.max(reach));
    let mut position = trial;
    let mut start = regularized_series::<N>(a, b, z * (trial / radius), family)?;
    let growth = |from: f64| (reach / from).max(1.0).powf(exponent);
    let mut smallest = start.loss * growth(trial);
    let mut loss = start.loss;
    while loss > 8.0 && trial > 1e-2 {
        trial *= 0.75;
        let series = regularized_series::<N>(a, b, z * (trial / radius), family)?;
        loss = series.loss;
        if smallest.is_nan() || loss * growth(trial) < smallest {
            smallest = loss * growth(trial);
            position = trial;
            start = series;
        }
    }
    let mut solutions = start.solutions;
    let max_steps = iteration_cap(MAX_TRICOMI_STEPS);
    let scale = 1.0 + a.norm() + b.norm();
    let mut error_growth = ErrorGrowth::new();
    let mut steps = 0_usize;
    while position < radius {
        if steps == max_steps {
            return Err(SpecialError::no_convergence(family, max_steps));
        }
        let next = (position + longest_taylor_step(a, b, position)).min(radius);
        let from = z * (position / radius);
        let ratio = Complex64::new((next - position) / position, 0.0);
        let next_solutions =
            advance_kummer_equation((a, b), from, ratio, solutions, f64::EPSILON / 4.0, family)?;
        if N == 1 {
            let (value, derivative) = solutions[0];
            let across = ErrorGrowth::across((value, derivative / scale));
            let [other] = advance_kummer_equation(
                (a, b),
                from,
                ratio,
                [(across.0, across.1 * scale)],
                0.05,
                family,
            )?;
            error_growth.record(
                (next_solutions[0].0, next_solutions[0].1 / scale),
                (other.0, other.1 / scale),
            );
        }
        solutions = next_solutions;
        position = next;
        steps += 1;
    }
    let (value, derivative) = solutions[0];
    let (loss, size) = if N == 1 {
        let size =
            (smallest + 1.0) * error_growth.loss() * value.norm().max(derivative.norm() / scale);
        (size / value.norm(), size)
    } else {
        (smallest, smallest * value.norm())
    };
    Ok(RegularizedSeries {
        solutions,
        loss,
        size,
    })
}

/// `M(a, b, z) / Γ(b)` and its partial derivatives in `a` and `b`, as
/// `[value, ∂/∂a, ∂/∂b]`.
///
/// For `Re z < 0`, Kummer's transformation `M(a, b, z)/Γ(b) = e^z M(b − a, b, −z)/Γ(b)`
/// is applied first and the chain rule maps its derivatives back. The values
/// are those of [`regularized_series`], or of [`continue_regularized_series`]
/// where the series cancels. The treatment of non-finite arguments is that of
/// [`kummer_m`].
pub(crate) fn kummer_m_regularized_with_parameter_derivatives(
    a: Complex64,
    b: Complex64,
    z: Complex64,
    family: &'static str,
) -> Result<[Complex64; 3], SpecialError> {
    if !all_finite(&[a, b, z]) {
        return Ok([COMPLEX_NAN; 3]);
    }
    if z.re < 0.0 {
        let [value, d_first, d_b] =
            kummer_m_regularized_with_parameter_derivatives(b - a, b, -z, family)?;
        let exp_z = z.exp();
        return Ok([exp_z * value, -exp_z * d_first, exp_z * (d_first + d_b)]);
    }
    if let Some(series) = accurate_regularized_series::<3>(a, b, z, family)? {
        return Ok(series.solutions.map(|(value, _)| value));
    }
    let continued = continue_regularized_series::<3>(a, b, z, family)?;
    if continued.loss > MAX_KUMMER_LOSS {
        return Err(SpecialError::LossOfAccuracy { family });
    }
    Ok(continued.solutions.map(|(value, _)| value))
}

/// Terms of the large-`z` expansion of `U` tried before a larger `|z|`.
const MAX_TRICOMI_ASYMPTOTIC_TERMS: usize = 1000;
/// Cap on the Taylor steps of [`tricomi_u`].
const MAX_TRICOMI_STEPS: usize = 1_000_000;
/// Cap on the terms of one Taylor step of [`tricomi_u`].
const MAX_TRICOMI_TAYLOR_TERMS: usize = 500;

/// Whether `z` is 0, −1, −2, ….
pub(crate) fn is_nonpositive_integer(z: Complex64) -> bool {
    z.im == 0.0 && z.re <= 0.0 && z.re == z.re.round()
}

/// Whether a finite sum whose largest term is `peak` loses more than about one
/// digit.
pub(crate) fn cancels(peak: f64, sum: f64) -> bool {
    peak > 16.0 * sum
}

/// `U(a, b, z)` and `z dU/dz` from the expansion in `1/z` (DLMF 13.7.3), or
/// `None` unless its terms decrease steadily to below `ε/16` of the sum.
///
/// When `a` or `a − b + 1` is a nonpositive integer, the expansion is a finite
/// sum and holds for every `z`, whether or not its terms decrease. It gives
/// `None` where they cancel, by the test of [`cancels`].
fn tricomi_u_asymptotic(
    a: Complex64,
    b: Complex64,
    z: Complex64,
) -> Option<(Complex64, Complex64)> {
    let a_conjugate = a - b + 1.0;
    let terminating = is_nonpositive_integer(a) || is_nonpositive_integer(a_conjugate);
    let mut term = Complex64::new(1.0, 0.0);
    let mut sum = term;
    let mut derivative_sum = Complex64::new(0.0, 0.0);
    let mut peak = 1.0_f64;
    let mut derivative_peak = a.norm();
    for n in 1..=MAX_TRICOMI_ASYMPTOTIC_TERMS {
        let previous = (n - 1) as f64;
        let next = -term * (a + previous) * (a_conjugate + previous) / (n as f64 * z);
        if !terminating && next.norm() > term.norm() {
            return None;
        }
        sum += next;
        derivative_sum -= n as f64 * next;
        term = next;
        peak = peak.max(term.norm());
        derivative_peak = derivative_peak.max((n as f64 + a).norm() * term.norm());
        let converged = if terminating {
            term == Complex64::new(0.0, 0.0)
        } else {
            term.norm() <= f64::EPSILON * sum.norm() / 16.0
        };
        if converged {
            let derivative = derivative_sum - a * sum;
            if terminating
                && (cancels(peak, sum.norm()) || cancels(derivative_peak, derivative.norm()))
            {
                return None;
            }
            let power = z.powc(-a);
            return Some((power * sum, power * derivative));
        }
    }
    None
}

/// Longest step of [`advance_kummer_equation`] at `|z| = position`. The Taylor
/// series converges for steps shorter than `|z|`; the parameters in the
/// denominator keep its terms from growing before they decrease.
fn longest_taylor_step(a: Complex64, b: Complex64, position: f64) -> f64 {
    (position / (4.0 + a.norm() + b.norm())).min(1.0)
}

/// Advances a solution of Kummer's equation `z w″ + (b − z) w′ − a w = 0`
/// from `z` to `z (1 + ratio)` by its Taylor series at `z`. The solution is given
/// and returned as `(w, z w′)`, which overflows no earlier than `w` itself as
/// `z → 0`. A result that overflows is returned as it is. The series stops when
/// its terms fall below `tolerance` of the sum.
///
/// For `N = 3` the other two solutions are the derivatives of `w` in `a` and in
/// `b`. They obey the differentiated equation, which has the additional terms
/// `w` and `−w′` on its right-hand side.
fn advance_kummer_equation<const N: usize>(
    (a, b): (Complex64, Complex64),
    z: Complex64,
    ratio: Complex64,
    solutions: [(Complex64, Complex64); N],
    tolerance: f64,
    family: &'static str,
) -> Result<[(Complex64, Complex64); N], SpecialError> {
    // `current` and `next` are w⁽ⁿ⁾ stepⁿ/n! for consecutive n.
    let step = ratio * z;
    let mut current = solutions.map(|(value, _)| value);
    let mut next = solutions.map(|(_, scaled_derivative)| scaled_derivative * ratio);
    let mut sums: [Complex64; N] = std::array::from_fn(|k| current[k] + next[k]);
    let mut derivative_sums = next;
    let mut small_terms = 0;
    for n in 0..MAX_TRICOMI_TAYLOR_TERMS {
        let n = n as f64;
        let from_current = (n + a) * step;
        let from_next = (n + 1.0) * (n + b - z);
        let scale = ratio / ((n + 1.0) * (n + 2.0));
        let following: [Complex64; N] = std::array::from_fn(|k| {
            let mut sum = from_current * current[k] - from_next * next[k];
            if k == 1 {
                sum += step * current[0];
            } else if k == 2 {
                sum -= (n + 1.0) * next[0];
            }
            scale * sum
        });
        (current, next) = (next, following);
        let mut small = true;
        for k in 0..N {
            sums[k] += next[k];
            let derivative_term = (n + 2.0) * next[k];
            derivative_sums[k] += derivative_term;
            small &= next[k].norm() <= tolerance * sums[k].norm()
                && derivative_term.norm() <= tolerance * derivative_sums[k].norm();
        }
        if !(all_finite(&sums) && all_finite(&derivative_sums)) {
            return Ok(std::array::from_fn(|k| (sums[k], derivative_sums[k])));
        }
        small_terms = if small { small_terms + 1 } else { 0 };
        if small_terms == 2 {
            let scale = (1.0 + ratio) / ratio;
            return Ok(std::array::from_fn(|k| {
                (sums[k], derivative_sums[k] * scale)
            }));
        }
    }
    Err(SpecialError::no_convergence(
        family,
        MAX_TRICOMI_TAYLOR_TERMS,
    ))
}

/// Growth of the relative error of a solution of a linear recurrence or
/// differential equation of second order along its path.
///
/// The solution is a vector of two components. At each step the caller also
/// advances the vector [`across`](Self::across) it, which has the same norm. What
/// this becomes shows how much of an earlier error the step passes on, along the
/// solution and across it.
pub(crate) struct ErrorGrowth {
    along: f64,
    across: f64,
}

impl ErrorGrowth {
    pub(crate) fn new() -> Self {
        Self::from_error(1.0)
    }

    /// The growth from a solution whose relative error is `error`.
    pub(crate) fn from_error(error: f64) -> Self {
        Self {
            along: 0.0,
            across: error,
        }
    }

    /// The vector orthogonal to `(p, q)` with the same norm.
    pub(crate) fn across((p, q): (Complex64, Complex64)) -> (Complex64, Complex64) {
        (-q.conj(), p.conj())
    }

    /// Records a step from some `w` to `solution` and from `across(w)` to `other`.
    pub(crate) fn record(
        &mut self,
        solution: (Complex64, Complex64),
        other: (Complex64, Complex64),
    ) {
        self.record_with_error(solution, other, 1.0);
    }

    /// [`record`](Self::record) for a step with the relative error `error`.
    pub(crate) fn record_with_error(
        &mut self,
        solution: (Complex64, Complex64),
        other: (Complex64, Complex64),
        error: f64,
    ) {
        // Normalized first, as the squares can underflow.
        let norm = solution.0.norm().max(solution.1.norm());
        let (p, q) = (solution.0 / norm, solution.1 / norm);
        let (r, s) = (other.0 / norm, other.1 / norm);
        let square = p.norm_sqr() + q.norm_sqr();
        self.along += self.across * (p.conj() * r + q.conj() * s).norm() / square;
        self.across = (self.across * (p * s - q * r).norm() / square).max(error);
    }

    /// The relative error of the solution, in units of the error of one step.
    pub(crate) fn loss(&self) -> f64 {
        self.along + self.across
    }
}

/// The argument of the ray along which [`tricomi_u`] integrates inward.
///
/// At large `|z|` the second solution of Kummer's equation relative to `U` is
/// `e^z z^(2a−b)`. With `L` the logarithm of its modulus, an error made at a
/// point `p` of the path is amplified by `exp(L(z) − L(p))`, relative to `U`,
/// by the time the path reaches `z`. Of the ray through `z` (or, for
/// `Re z < 0`, the nearer half of the imaginary axis), the positive real axis
/// and the ray halfway between, this picks the one with the least
/// amplification from its two ends, and the first of these in a tie.
fn tricomi_u_ray(a: Complex64, b: Complex64, z: Complex64) -> f64 {
    let power = 2.0 * a - b;
    let log_ratio =
        |radius: f64, angle: f64| radius * angle.cos() + power.re * radius.ln() - power.im * angle;
    // The expansion starts at a radius of about 40 or more, and the form of
    // the second solution above does not hold for |z| below about 1.
    let inner = z.norm().max(1.0);
    let outer = inner.max(40.0);
    let target = log_ratio(inner, z.arg());
    let nearest = z.arg().clamp(-PI / 2.0, PI / 2.0);
    let mut best = (f64::NEG_INFINITY, nearest);
    for ray in [nearest, 0.0, nearest / 2.0] {
        let least = log_ratio(outer, ray).min(log_ratio(inner, ray)).min(target);
        if least > best.0 {
            best = (least, ray);
        }
    }
    best.1
}

/// Tricomi's function `U(a, b, z)` on the principal branch.
///
/// Where the large-`z` expansion does not reach double precision at `z`, it is
/// evaluated farther out and Kummer's equation is integrated to `z` in Taylor
/// steps. Unlike the connection formula with `M` (DLMF 13.2.42), this is
/// regular at integer `b`.
///
/// The path runs inward along a ray in `Re z ≥ 0` to radius `|z|` and then
/// along the arc to `z`; [`tricomi_u_ray`] chooses the ray. Near `z = 0`, `U`
/// is the dominant solution if `Re b ≥ 1`, which
/// `U(a, b, z) = z^(1−b) U(a − b + 1, 2 − b, z)` (DLMF 13.2.40) ensures.
///
/// Arguments that are not finite, and `z = 0`, give NaN. Reaching the cap on
/// steps or on terms reports [`SpecialError::NoConvergence`] for `family`.
pub(crate) fn tricomi_u(
    a: Complex64,
    b: Complex64,
    z: Complex64,
    family: &'static str,
) -> Result<Complex64, SpecialError> {
    Ok(tricomi_u_with_loss(a, b, z, family)?.0)
}

/// `U(a, b, z)`, `z dU/dz`, and the factor by which rounding errors grow
/// relative to `U` on the path (see [`ErrorGrowth`]).
pub(crate) fn tricomi_u_with_loss(
    a: Complex64,
    b: Complex64,
    z: Complex64,
    family: &'static str,
) -> Result<(Complex64, Complex64, f64), SpecialError> {
    if !all_finite(&[a, b, z]) || z == Complex64::new(0.0, 0.0) {
        return Ok((COMPLEX_NAN, COMPLEX_NAN, f64::INFINITY));
    }
    if b.re < 1.0 {
        let power = z.powc(1.0 - b);
        let (value, derivative, loss) = tricomi_u_with_loss(a - b + 1.0, 2.0 - b, z, family)?;
        return Ok((
            power * value,
            power * ((1.0 - b) * value + derivative),
            loss,
        ));
    }
    if let Some((value, derivative)) = tricomi_u_asymptotic(a, b, z) {
        return Ok((value, derivative, 1.0));
    }

    let max_steps = iteration_cap(MAX_TRICOMI_STEPS);
    let radius = z.norm();
    let ray = tricomi_u_ray(a, b, z);
    let direction = if ray == z.arg() {
        z / radius
    } else {
        Complex64::from_polar(1.0, ray)
    };
    let mut position = radius.max(16.0);
    let mut solution = loop {
        position *= 1.25;
        // No step is longer than 1, so a start beyond this needs too many.
        if position - radius > max_steps as f64 {
            return Err(SpecialError::no_convergence(family, max_steps));
        }
        if let Some(start) = tricomi_u_asymptotic(a, b, position * direction) {
            break start;
        }
    };

    let longest_step = |position: f64| longest_taylor_step(a, b, position);
    // For the error growth, w and z w′ are scaled to comparable size.
    let scale = 1.0 + a.norm() + b.norm();
    let mut growth = ErrorGrowth::new();
    let mut advance = |from: Complex64, ratio: Complex64, (w, d): (Complex64, Complex64)| {
        let [next] =
            advance_kummer_equation((a, b), from, ratio, [(w, d)], f64::EPSILON / 4.0, family)?;
        let (v, e) = ErrorGrowth::across((w, d / scale));
        let [(v, e)] =
            advance_kummer_equation((a, b), from, ratio, [(v, e * scale)], 0.05, family)?;
        growth.record((next.0, next.1 / scale), (v, e / scale));
        Ok::<_, SpecialError>(next)
    };
    let mut steps = 0_usize;
    while position > radius {
        if steps == max_steps {
            return Err(SpecialError::no_convergence(family, max_steps));
        }
        let next = (position - longest_step(position)).max(radius);
        let ratio = Complex64::new((next - position) / position, 0.0);
        solution = advance(position * direction, ratio, solution)?;
        position = next;
        steps += 1;
    }

    let angle = z.arg() - ray;
    let arc_steps = (angle.abs() * radius / longest_step(radius)).ceil();
    if arc_steps > (max_steps - steps) as f64 {
        return Err(SpecialError::no_convergence(family, max_steps));
    }
    let ratio = Complex64::from_polar(1.0, angle / arc_steps) - 1.0;
    for index in 0..arc_steps as usize {
        let from = Complex64::from_polar(radius, ray + angle * index as f64 / arc_steps);
        solution = advance(from, ratio, solution)?;
    }
    let (value, derivative) = solution;
    let loss = growth.loss() * value.norm().max(derivative.norm() / scale) / value.norm();
    Ok((value, derivative, loss))
}

/// Riemann zeta function for real `s`; NaN at the pole `s = 1`.
pub(crate) fn zeta_real(s: f64) -> f64 {
    if s == 1.0 {
        return f64::NAN;
    }
    if s < 0.0 && s == s.round() && (s as i64) % 2 == 0 {
        return 0.0;
    }
    if s < 0.0 {
        return 2.0_f64.powf(s)
            * PI.powf(s - 1.0)
            * (0.5 * PI * s).sin()
            * gamma_complex(Complex64::new(1.0 - s, 0.0)).re
            * zeta_real(1.0 - s);
    }

    const TAIL_COEFFICIENTS: [f64; 10] = [
        1.0 / 12.0,
        -1.0 / 720.0,
        1.0 / 30_240.0,
        -1.0 / 1_209_600.0,
        1.0 / 47_900_160.0,
        -691.0 / 1_307_674_368_000.0,
        1.0 / 74_724_249_600.0,
        -3_617.0 / 10_670_622_842_880_000.0,
        43_867.0 / 510_909_421_717_094_400.0,
        -174_611.0 / 802_857_662_698_291_200_000.0,
    ];

    let cutoff = 32_u32;
    let mut sum = (1..cutoff).map(|n| (n as f64).powf(-s)).sum::<f64>();
    let cutoff = cutoff as f64;
    sum += cutoff.powf(1.0 - s) / (s - 1.0) + 0.5 * cutoff.powf(-s);

    let mut rising = s;
    for (index, coefficient) in TAIL_COEFFICIENTS.iter().enumerate() {
        if index > 0 {
            let order = 2.0 * index as f64;
            rising *= (s + order - 1.0) * (s + order);
        }
        sum += coefficient * rising * cutoff.powf(-s - 2.0 * index as f64 - 1.0);
    }
    sum
}

/// Regularized upper incomplete gamma function `Q(a, x) = Γ(a, x) / Γ(a)`
/// for `a > 0` and `x >= 0`.
///
/// For `x < a + 1` this is `1 - P(a, x)` with the power series
/// `P(a, x) = x^a e^{-x} Σ_{k≥0} x^k / Γ(a + k + 1)` (DLMF 8.7.1). Otherwise
/// it is Legendre's continued fraction (DLMF 8.9.2),
/// `Γ(a, x) = x^a e^{-x} / (x + (1 - a)/(1 + 1/(x + (2 - a)/(1 + 2/(x + …)))))`,
/// which keeps full relative accuracy far into the tail.
pub(crate) fn inc_gamma_q(a: f64, x: f64, family: &'static str) -> Result<f64, SpecialError> {
    debug_assert!(a > 0.0 && x >= 0.0);
    if x == 0.0 {
        return Ok(1.0);
    }
    let log_prefactor = a * x.ln() - x - libm::lgamma(a);
    if x < a + 1.0 {
        // Γ(a) Σ x^k / Γ(a + k + 1) = Σ x^k / (a (a + 1) ⋯ (a + k)); every
        // ratio x / (a + k) with k ≥ 1 is below one.
        let mut term = 1.0 / a;
        let mut sum = term;
        let mut k = 0.0;
        while term > 0.5 * f64::EPSILON * sum {
            k += 1.0;
            term *= x / (a + k);
            sum += term;
        }
        Ok(1.0 - log_prefactor.exp() * sum)
    } else {
        Ok(log_prefactor.exp() / legendre_fraction(a, x, family)?)
    }
}

/// Denominator `x + (1 - a)/(1 + 1/(x + (2 - a)/(1 + 2/(x + …))))` of DLMF 8.9.2
/// for `x >= a + 1`.
///
/// With `T_k = x + (k - a) / (1 + k / T_{k+1})` the denominator is `T_1`.
/// The recursion runs downward from `T_{n+1} = x`, and the depth `n` is doubled
/// until two depths agree, up to [`MAX_FRACTION_DEPTH`]. Every `T_k` exceeds
/// `x - a + 1 >= 2`, so no division is by zero.
pub(crate) fn legendre_fraction(a: f64, x: f64, family: &'static str) -> Result<f64, SpecialError> {
    let max_depth = iteration_cap(MAX_FRACTION_DEPTH);
    let evaluate = |depth: usize| {
        let mut tail = x;
        for k in (1..=depth).rev() {
            let k = k as f64;
            tail = x + (k - a) / (1.0 + k / tail);
        }
        tail
    };
    let mut depth = 16;
    let mut previous = evaluate(depth);
    loop {
        if depth >= max_depth {
            return Err(SpecialError::no_convergence(family, max_depth));
        }
        depth *= 2;
        let next = evaluate(depth);
        if (next - previous).abs() <= 4.0 * f64::EPSILON * next.abs() {
            return Ok(next);
        }
        previous = next;
    }
}

/// Cap on the depth of the incomplete-gamma continued fraction.
const MAX_FRACTION_DEPTH: usize = 1 << 24;

const KRONROD_NODES: [f64; 8] = [
    0.991_455_371_120_812_6,
    0.949_107_912_342_758_5,
    0.864_864_423_359_769_1,
    0.741_531_185_599_394_5,
    0.586_087_235_467_691_1,
    0.405_845_151_377_397_2,
    0.207_784_955_007_898_48,
    0.0,
];
const KRONROD_WEIGHTS: [f64; 8] = [
    0.022_935_322_010_529_224,
    0.063_092_092_629_978_56,
    0.104_790_010_322_250_18,
    0.140_653_259_715_525_92,
    0.169_004_726_639_267_9,
    0.190_350_578_064_785_42,
    0.204_432_940_075_298_89,
    0.209_482_141_084_727_82,
];
const GAUSS_WEIGHTS: [f64; 4] = [
    0.129_484_966_168_869_7,
    0.279_705_391_489_276_64,
    0.381_830_050_505_118_9,
    0.417_959_183_673_469_4,
];

fn gauss_kronrod_15(function: &impl Fn(f64) -> f64, lower: f64, upper: f64) -> (f64, f64) {
    let midpoint = 0.5 * (lower + upper);
    let half_width = 0.5 * (upper - lower);
    let midpoint_value = function(midpoint);
    let mut kronrod = KRONROD_WEIGHTS[7] * midpoint_value;
    let mut gauss = GAUSS_WEIGHTS[3] * midpoint_value;

    for index in 0..7 {
        let offset = half_width * KRONROD_NODES[index];
        let pair_sum = function(midpoint - offset) + function(midpoint + offset);
        kronrod += KRONROD_WEIGHTS[index] * pair_sum;
        if index % 2 == 1 {
            gauss += GAUSS_WEIGHTS[(index - 1) / 2] * pair_sum;
        }
    }

    let kronrod = half_width * kronrod;
    let gauss = half_width * gauss;
    (kronrod, (kronrod - gauss).abs())
}

/// `∫ function` over `[lower, upper]` by globally adaptive 15-point
/// Gauss–Kronrod quadrature: the subinterval with the largest error estimate
/// is bisected until the estimates add up to at most
/// `max(tolerance, 32 ε |integral|)`. Only the sum is bounded, so subintervals
/// next to an algebraic endpoint singularity, whose relative error does not
/// fall under bisection, are accepted once they no longer matter. Visiting more
/// than `max_intervals` subintervals reports [`SpecialError::NoConvergence`]
/// for `family`.
pub(crate) fn integrate(
    function: impl Fn(f64) -> f64,
    lower: f64,
    upper: f64,
    tolerance: f64,
    max_intervals: usize,
    family: &'static str,
) -> Result<f64, SpecialError> {
    if lower == upper {
        return Ok(0.0);
    }
    if upper < lower {
        return integrate(function, upper, lower, tolerance, max_intervals, family)
            .map(|value| -value);
    }
    let max_intervals = iteration_cap(max_intervals);

    // (left, right, estimate, error)
    let panel = |left: f64, right: f64| {
        let (estimate, error) = gauss_kronrod_15(&function, left, right);
        let midpoint = 0.5 * (left + right);
        // An interval that cannot be bisected is as good as it gets.
        let splittable = left < midpoint && midpoint < right;
        (left, right, estimate, if splittable { error } else { 0.0 })
    };
    let mut panels = vec![panel(lower, upper)];
    let mut visited = 1;
    loop {
        let (mut total, mut total_error, mut worst) = (0.0, 0.0, 0);
        for (index, &(_, _, estimate, error)) in panels.iter().enumerate() {
            total += estimate;
            total_error += error;
            if error.total_cmp(&panels[worst].3).is_gt() {
                worst = index;
            }
        }
        if total_error <= tolerance.max(32.0 * f64::EPSILON * f64::abs(total)) {
            return Ok(total);
        }
        visited += 2;
        if visited > max_intervals {
            return Err(SpecialError::no_convergence(family, max_intervals));
        }
        let (left, right, ..) = panels[worst];
        let midpoint = 0.5 * (left + right);
        panels[worst] = panel(left, midpoint);
        panels.push(panel(midpoint, right));
    }
}

/// `a ∫₀^upper t^{a−1} exp(h(t)) dt` for `0 < a ≤ 1` and a smooth `h` with
/// `h(0) = 0`, to about the relative `tolerance`.
///
/// The singular part is integrated exactly: with `c = min(split, upper)`,
///
/// ```text
/// c^a + a ∫₀^c t^{a−1} (exp(h(t)) − 1) dt + a ∫_c^upper t^{a−1} exp(h(t)) dt.
/// ```
///
/// This stays accurate as `a → 0`, where the integral tends to 1. The
/// substitution `t = v^{1/a}` does not: it moves all variation of `h` into a
/// layer of width `a` in `v`, underflows, and amplifies the rounding of `v` by
/// `1/a`. `|h|` should be of order one or less on `[0, split]`, so that the
/// first two terms do not cancel.
pub(crate) fn integrate_power_singularity(
    a: f64,
    h: impl Fn(f64) -> f64,
    split: f64,
    upper: f64,
    tolerance: f64,
    max_intervals: usize,
    family: &'static str,
) -> Result<f64, SpecialError> {
    let c = split.min(upper);
    let singular = c.powf(a);
    // t = c w⁴ leaves w^{4a+3} at the end point.
    let head = integrate(
        |w| {
            let w2 = w * w;
            4.0 * w.powf(4.0 * a - 1.0) * h(c * w2 * w2).exp_m1()
        },
        0.0,
        1.0,
        tolerance,
        max_intervals,
        family,
    )?;
    // t = c e^y
    let tail = integrate(
        |y| (a * y + h(c * y.exp())).exp(),
        0.0,
        (upper / c).ln(),
        tolerance,
        max_intervals,
        family,
    )?;
    Ok(singular * (1.0 + a * (head + tail)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex64;

    #[test]
    fn row_186_kummer_paths_report_loss_of_accuracy() {
        let a = Complex64::new(-67.48223446012713, 0.5071807245162887);
        let b = Complex64::new(-55.787815489403386, 15.904161055456726);
        let z = Complex64::new(30.803674494186073, 51.16378673087209);
        let direct = kummer_m_series(a, NO_OFFSET, b, z, "test").unwrap();
        let continued = kummer_m_regularized_estimate(a, b, z, "test").unwrap();
        let expected = Complex64::new(5.747315852178352e14, -9.590628736101567e13);
        let direct_error = (direct.0 - expected).norm() / expected.norm();
        let continued_value = gamma_complex(b) * continued.value;
        let continued_error = (continued_value - expected).norm() / expected.norm();

        // mpmath at 100 and 200 dps agrees for M(a,b,z) to 4.4e-103 relative.
        assert!(direct_error > 6e-3 && direct_error < 7e-3);
        assert!(continued_error > 1e40);
        assert!(direct.1 / direct.0.norm() > MAX_KUMMER_LOSS);
        assert!(continued.loss() > MAX_KUMMER_LOSS);
        let expected_error = Err(SpecialError::LossOfAccuracy { family: "test" });
        assert_eq!(kummer_m(a, b, z, "test"), expected_error);
        assert_eq!(kummer_m_regularized(a, b, z, "test"), expected_error);
    }

    #[test]
    fn kummer_m_matches_mpmath_for_high_cancellation_representatives() {
        let cases = [
            (
                Complex64::new(-27.31452055835773, -7.97426087303889),
                Complex64::new(-27.039195617671972, -3.9053589646769992),
                Complex64::new(35.24846441452166, -38.56278652069923),
                Complex64::new(-8.747092124557638e17, 2.1748432001396406e17),
            ),
            (
                Complex64::new(-10.766516414258088, 6.025465598930024),
                Complex64::new(-6.751618227462892, 9.500672828800188),
                Complex64::new(27.464346944490799, 41.814831983049721),
                Complex64::new(-3.3673424314874326e7, -2.9767458203429746e7),
            ),
        ];
        // For each exact binary64 input, mpmath at 100 and 200 dps agrees to
        // better than 2e-101 relative; the tolerance allows the library's
        // double-precision continuation error.
        for (a, b, z, expected) in cases {
            let actual = kummer_m(a, b, z, "test").unwrap();
            let error = (actual - expected).norm() / expected.norm();
            assert!(error < 1e-8, "M({a}, {b}, {z}) error {error:e}");
        }
    }

    /// Reference values from mpmath's `hyperu` at 50 digits: integer and
    /// nearly integer `b`, `Re b < 1`, a terminating series, `Re z < 0` on both
    /// sides of the branch cut, `Re(2a − b) < 0`, large `|Im a|` and tiny `z`.
    #[test]
    fn tricomi_u_matches_mpmath() {
        let cases = [
            (
                Complex64::new(-0.7, 0.0),
                Complex64::new(2.6, 0.0),
                Complex64::new(-0.0054, -0.0032),
                Complex64::new(358.33859053501794, 581.1660250815247),
            ),
            (
                Complex64::new(1.0, 0.5),
                Complex64::new(2.0, 0.0),
                Complex64::new(0.0, 2.0),
                Complex64::new(-0.43868344046165947, -0.827743744919722),
            ),
            (
                Complex64::new(2.0, -1.2),
                Complex64::new(4.0, 0.0),
                Complex64::new(-0.8, 10.0),
                Complex64::new(0.0009742530552545204, -0.0012726163981307693),
            ),
            (
                Complex64::new(1.0, 0.5),
                Complex64::new(2.0, 0.0),
                Complex64::new(-6.0, 0.5),
                Complex64::new(-0.5303415672360742, 0.4771136005706582),
            ),
            (
                Complex64::new(1.0, 0.5),
                Complex64::new(2.0, 0.0),
                Complex64::new(-6.0, -0.5),
                Complex64::new(-0.021824790397940257, 0.02594507753841542),
            ),
            (
                Complex64::new(1.0, 0.5),
                Complex64::new(2.0, 0.0),
                Complex64::new(-3.0, 0.0),
                Complex64::new(-1.2349103013867548, 0.5255070248569536),
            ),
            (
                Complex64::new(-2.0, 0.0),
                Complex64::new(2.0, 0.0),
                Complex64::new(0.3, 1.0),
                Complex64::new(3.29, -5.4),
            ),
            (
                Complex64::new(0.4, 0.3),
                Complex64::new(-1.0, 0.0),
                Complex64::new(1.0, -2.0),
                Complex64::new(0.4942239381083225, -0.08448627956507987),
            ),
            (
                Complex64::new(0.4, 0.3),
                Complex64::new(-0.7, 0.0),
                Complex64::new(-1.0, -2.0),
                Complex64::new(0.4911416927583825, 0.10386502090558061),
            ),
            (
                Complex64::new(1.0, 30.0),
                Complex64::new(2.0, 0.0),
                Complex64::new(0.0, -1.0),
                Complex64::new(-1416874048341660.0, -790469193955474.8),
            ),
            (
                Complex64::new(1.0, 0.5),
                Complex64::new(2.0, 0.0),
                Complex64::new(1e-200, 0.0),
                Complex64::new(1.1745238476189008e+200, 2.9248267420674363e+199),
            ),
            (
                Complex64::new(1.5, 0.0),
                Complex64::new(3.000000001, 0.0),
                Complex64::new(4.0, 3.0),
                Complex64::new(0.05109118376593872, -0.08581717448926317),
            ),
            (
                Complex64::new(2.0, 0.0),
                Complex64::new(3.0, 0.0),
                Complex64::new(0.0, 80.0),
                Complex64::new(-0.00015625, 0.0),
            ),
        ];
        for (a, b, z, expected) in cases {
            let actual = tricomi_u(a, b, z, "test").unwrap_or(COMPLEX_NAN);
            let error = (actual - expected).norm() / expected.norm();
            assert!(
                error < 2e-13,
                "U({a}, {b}, {z}): got {actual}, expected {expected}"
            );
        }
    }

    #[test]
    fn complex_gamma_family_matches_julia() {
        let z = Complex64::new(0.7, 0.4);
        let log_gamma = log_gamma_complex(z);
        assert!(
            (log_gamma - Complex64::new(0.057044748102826226, -0.42944066621229504)).norm() < 2e-14
        );
        let digamma = digamma_complex(z);
        assert!((digamma - Complex64::new(-0.8219871048796334, 0.9236223307792655)).norm() < 2e-14);
    }

    #[test]
    fn confluent_hypergeometric_functions_match_julia() {
        let a = Complex64::new(0.8, -0.3);
        let b = Complex64::new(1.7, 0.2);
        let z = Complex64::new(1.0, 2.0);
        let m = kummer_m(a, b, z, "test").unwrap();
        assert!((m - Complex64::new(1.3922407178086509, 1.6474537115932955)).norm() < 2e-13);
        let u = tricomi_u(a, b, z, "test").unwrap();
        assert!((u - Complex64::new(0.36857118978677744, -0.22472938298119105)).norm() < 2e-12);
    }

    #[test]
    fn regularized_kummer_at_negative_integer_b() {
        // mpmath: Σ_k (a)_k z^k / (k! Γ(b + k)) summed to k = 200 at 40 digits.
        let a = Complex64::new(1.0, 0.5);
        let cases = [
            (
                (0.0, -1.0),
                0.0,
                Complex64::new(-0.67793149901985677, -1.240945285117965),
            ),
            (
                (0.0, -1.0),
                3.0,
                Complex64::new(1.2992077336620862, 0.0080102013423026438),
            ),
            (
                (0.0, -1.0),
                7.0,
                Complex64::new(1.197529132517262, 0.39340393147269915),
            ),
            (
                (0.0, -1.0),
                8.0,
                Complex64::new(0.45684569628005396, -1.1694798349519364),
            ),
            (
                (0.0, -1.0),
                12.0,
                Complex64::new(0.64618404067662552, -1.0615267535985611),
            ),
            (
                (-1.5, 0.7),
                0.0,
                Complex64::new(-0.3087429430974647, -0.065430700590213218),
            ),
            (
                (-1.5, 0.7),
                3.0,
                Complex64::new(1.7606441487515656, -0.38825606056442416),
            ),
            (
                (-1.5, 0.7),
                7.0,
                Complex64::new(0.051152103412455235, -14.337086751555422),
            ),
            (
                (-1.5, 0.7),
                8.0,
                Complex64::new(8.597908788180188, 22.289036584516115),
            ),
            (
                (-1.5, 0.7),
                12.0,
                Complex64::new(171.59162354352644, -61.620063755826685),
            ),
        ];
        for ((re, im), n, expected) in cases {
            let (b, z) = (Complex64::new(-n, 0.0), Complex64::new(re, im));
            let actual = kummer_m_regularized(a, b, z, "test").unwrap();
            let [value, _, _] =
                kummer_m_regularized_with_parameter_derivatives(a, b, z, "test").unwrap();
            for v in [actual, value] {
                let error = (v - expected).norm() / expected.norm();
                assert!(error < 1e-14, "b = {b}, z = {z}: relative error {error:e}");
            }
        }
    }

    #[test]
    fn reciprocal_gamma_derivative_at_the_poles() {
        // (1/Γ)′(−k) = (−1)^k k!
        let mut factorial = 1.0;
        for k in 0..8 {
            if k > 0 {
                factorial *= k as f64;
            }
            let (value, derivative) =
                reciprocal_gamma_with_derivative(Complex64::new(-(k as f64), 0.0));
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            assert_eq!(value, Complex64::new(0.0, 0.0));
            assert!(
                (derivative - sign * factorial).norm() < 1e-13 * factorial,
                "k = {k}"
            );
        }
    }

    #[test]
    fn regularized_kummer_parameter_derivatives_match_central_differences() {
        let step = 1e-5;
        let cases = [
            (
                Complex64::new(2.0, 0.5),
                Complex64::new(4.0, 0.0),
                Complex64::new(0.0, -4.0),
            ),
            (
                Complex64::new(-1.0, 0.5),
                Complex64::new(-2.0, 0.0),
                Complex64::new(0.0, -4.0),
            ),
            (
                Complex64::new(-3.0, 0.5),
                Complex64::new(-8.0, 0.0),
                Complex64::new(0.0, -2.0),
            ),
            (
                Complex64::new(0.8, -0.3),
                Complex64::new(1.7, 0.2),
                Complex64::new(-1.0, 2.0),
            ),
            (
                Complex64::new(0.5, 0.0),
                Complex64::new(-3.0, 0.0),
                Complex64::new(-2.5, -0.5),
            ),
        ];
        for (a, b, z) in cases {
            let m = |a, b| kummer_m_regularized(a, b, z, "test").unwrap();
            let [value, d_a, d_b] =
                kummer_m_regularized_with_parameter_derivatives(a, b, z, "test").unwrap();
            let expected_d_a = (m(a + step, b) - m(a - step, b)) / (2.0 * step);
            let expected_d_b = (m(a, b + step) - m(a, b - step)) / (2.0 * step);
            let scale = value.norm().max(d_a.norm()).max(d_b.norm());
            assert!(
                (value - m(a, b)).norm() < 1e-14 * scale,
                "a = {a}, b = {b}, z = {z}"
            );
            assert!(
                (d_a - expected_d_a).norm() < 1e-8 * scale,
                "a = {a}, b = {b}, z = {z}"
            );
            assert!(
                (d_b - expected_d_b).norm() < 1e-8 * scale,
                "a = {a}, b = {b}, z = {z}"
            );
        }
    }

    #[test]
    fn real_zeta_matches_reference_values() {
        let cases = [
            (2.0, std::f64::consts::PI.powi(2) / 6.0),
            (0.5, -1.4603545088095873),
            (-0.5, -0.20788622497735462),
            (-1.0, -1.0 / 12.0),
            (-2.0, 0.0),
        ];
        for (s, expected) in cases {
            let actual = zeta_real(s);
            assert!(
                (actual - expected).abs() < 3e-14,
                "s={s}: expected {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn adaptive_quadrature_integrates_smooth_and_endpoint_peaked_functions() {
        let polynomial = integrate(|x| x * x, 0.0, 1.0, 1e-14, 1000, "test").unwrap();
        assert!((polynomial - 1.0 / 3.0).abs() < 2e-14);

        // An end-point singularity with the tolerance at rounding level.
        for power in [0.01, 0.25, 0.5] {
            let value = integrate(|x| x.powf(power), 0.0, 1.0, f64::EPSILON, 2000, "test").unwrap();
            assert!((value * (1.0 + power) - 1.0).abs() < 1e-15);
        }
        // a ∫₀^∞ t^{a−1} e^{−t} dt = Γ(1 + a)
        for a in [1.0, 0.5, 1e-3, 1e-12, 1e-300] {
            let value =
                integrate_power_singularity(a, |t| -t, 1.0, 60.0, 1e-15, 2000, "test").unwrap();
            assert!((value / libm::tgamma(1.0 + a) - 1.0).abs() < 1e-15);
        }
        let peaked = integrate(|x| x.sqrt(), 0.0, 1.0, 1e-13, 4000, "test").unwrap();
        assert!((peaked - 2.0 / 3.0).abs() < 2e-13);
    }

    #[test]
    fn inc_gamma_q_relative_accuracy_in_the_tail() {
        assert_eq!(inc_gamma_q(1.0, 0.0, "test"), Ok(1.0));
        // Q(1, x) = e^{-x} exactly, over a range where 1 - P(1, x) rounds to zero.
        for &x in &[0.5_f64, 1.5, 2.0, 10.0, 40.0, 100.0, 300.0, 700.0] {
            let want = (-x).exp();
            let rel = (inc_gamma_q(1.0, x, "test").unwrap() - want).abs() / want;
            assert!(rel < 1e-12, "Q(1,{x}) rel {rel:.2e}");
        }
        // Q(½, x) = erfc(√x)
        #[allow(clippy::excessive_precision)]
        let half = [
            (0.5_f64, 0.317310507862914226_f64),
            (2.0, 0.0455002638963585105),
            (20.0, 2.53962858946993629e-10),
            (100.0, 2.08848758376254478e-45),
            (400.0, 5.39586561160790086e-176),
        ];
        for (x, want) in half {
            let rel = (inc_gamma_q(0.5, x, "test").unwrap() - want).abs() / want;
            assert!(rel < 1e-11, "Q(0.5,{x}) rel {rel:.2e}");
        }
    }

    #[test]
    fn iteration_caps_report_no_convergence() {
        use crate::error::with_iteration_cap;
        let expected = Err(SpecialError::no_convergence("test", 1));
        with_iteration_cap(1, || {
            let (a, b, z) = (
                Complex64::new(0.5, 0.2),
                Complex64::new(1.5, 0.0),
                Complex64::new(2.0, 1.0),
            );
            assert_eq!(kummer_m(a, b, z, "test"), expected.map(|_: ()| a));
            assert_eq!(
                kummer_m_regularized(a, b, z, "test"),
                expected.map(|_: ()| a)
            );
            assert_eq!(
                kummer_m_regularized_with_parameter_derivatives(a, b, z, "test"),
                expected.map(|_: ()| [a; 3])
            );
            assert_eq!(tricomi_u(a, b, z, "test"), expected.map(|_: ()| a));
            assert_eq!(
                integrate(f64::sqrt, 0.0, 1.0, 1e-13, 4000, "test"),
                expected.map(|_: ()| 0.0)
            );
        });
        with_iteration_cap(16, || {
            assert_eq!(
                inc_gamma_q(0.5, 20.0, "test"),
                Err(SpecialError::no_convergence("test", 16))
            );
        });
    }
}
