//! Generalized Marcum Q-function Q_μ(a, b).
//!
//! Ported from `src/MarcumQ.jl` of FewSpecialFunctions.jl
//! (<https://github.com/MartinMikkelsen/FewSpecialFunctions.jl>, MIT license),
//! commit b909e7b22696e942762f800ddad34a70d5b9d51d.
//! The algorithm is from A. Gil, J. Segura and N. M. Temme,
//! <https://arxiv.org/abs/1311.0681>.
//!
//! # Iteration caps and tolerances
//!
//! | Method | Stops when | Cap |
//! |---|---|---|
//! | Series in `Q(μ + n, y)` (`x < 30`) | a term is below `ε` of the sum | 5000 terms |
//! | Expansion for large `ξ = 2√(xy)` | two consecutive terms are below `ε` of the sum | 500 terms |
//! | Continued fraction for `I_μ/I_{μ−1}` | a correction is within `3e-15` of one | 2000 terms |
//! | Series for `I_n(x)`, `x <= 700` | a term is below `3e-16` of the sum | 1000 terms |
//! | Quadrature of the integral representation | absolute error `ε/4`, or `32 ε` of the integral | 20 000 subintervals |
//! | Continued fraction of `Q(a, x)` | two depths agree to `4 ε` | depth 2²⁴ |
//!
//! Reaching a cap gives [`SpecialError::NoConvergence`] from the `*_checked`
//! functions and NaN from the others. The asymptotic series of `erfc`
//! is truncated at its smallest term; the expansion of `I_n(x)` for `x > 700` has
//! five terms.

use std::f64::consts::{LN_2, PI};
use std::num::NonZeroU32;

use crate::SpecialError;
use crate::error::iteration_cap;
use crate::numerics::{inc_gamma_q, integrate, legendre_fraction};

const FAMILY: &str = "marcum_q";
/// Cap on the terms of the series in `Q(μ + n, y)`.
const MAX_SMALL_X_TERMS: usize = 5000;
/// Cap on the terms of the large-`ξ` expansion.
const MAX_LARGE_XI_TERMS: usize = 500;
/// Cap on the terms of the Bessel-ratio continued fraction. It needs about
/// `6 √ξ` terms; the recurrence uses it for `ξ < 135²/2`, about 570 terms.
const MAX_RATIO_TERMS: usize = 2000;
/// Cap on the terms of the Bessel series.
const MAX_BESSEL_TERMS: usize = 1000;
/// Cap on the subintervals of the quadrature of the integral representation.
const MAX_QUADRATURE_INTERVALS: usize = 20_000;

// ─── Mathematical primitives ─────────────────────────────────────────────────

/// Real complementary error function erfc(x) = 1 − erf(x).
fn erfc_real(x: f64) -> Result<f64, SpecialError> {
    if x < 0.0 {
        return Ok(2.0 - erfc_real(-x)?);
    }
    if x < 6.0 {
        inc_gamma_q(0.5, x * x, FAMILY)
    } else {
        Ok((-x * x).exp() * erfc_scaled(x)?)
    }
}

/// exp(x²)·erfc(x) for x ≥ 0, which does not underflow.
fn erfc_scaled(x: f64) -> Result<f64, SpecialError> {
    if x < 6.0 {
        // erfc(x) = Q(½, x²). The erf series this replaces reached terms of order 4·10⁴
        // before being subtracted from 1, and the asymptotic series below x ≈ 6 was
        // truncated at its smallest term while that term was still of order 10⁻⁸.
        Ok((x * x).exp() * inc_gamma_q(0.5, x * x, FAMILY)?)
    } else {
        // Asymptotic: exp(x²)·erfc(x) ~ 1/(x√π) · Σ (-1)^m (2m-1)!!/(2x²)^m
        let x2 = x * x;
        let inv_2x2 = 1.0 / (2.0 * x2);
        let mut sum = 1.0;
        let mut term = 1.0;
        let mut min_norm = f64::INFINITY;
        for m in 1_usize..=60 {
            term *= -((2 * m - 1) as f64) * inv_2x2;
            if term.abs() > min_norm {
                break;
            }
            min_norm = term.abs();
            sum += term;
        }
        Ok(sum / (x * PI.sqrt()))
    }
}

/// ln(√(2πr) · exp(−x) · I_n(x)), r = √(n² + x²), for integer n ≥ 0 and x > 700
/// by the expansion that is uniform in n (DLMF 10.41.3):
///
/// exp(−x) · I_n(x) = exp(r − x − n·asinh(n/x)) / √(2πr) · Σ_k U_k(n/r) / n^k.
///
/// U_k(p) = p^k·q_k(p²) with |q_k| < 0.6 for k ≤ 6, so the k-th term is
/// q_k(n²/r²) / r^k and five of them reach full precision for every n when
/// r > 700. At n = 0 this is the usual large-x series. That series itself is no
/// use for large n: its terms grow until k ≈ n²/(2x).
fn log_bessel_i_uniform(n: usize, x: f64) -> f64 {
    // Coefficients of q_k in ascending powers, over a common denominator.
    const Q: [(&[f64], f64); 5] = [
        (&[3.0, -5.0], 24.0),
        (&[81.0, -462.0, 385.0], 1152.0),
        (&[30375.0, -369603.0, 765765.0, -425425.0], 414720.0),
        (
            &[
                4465125.0,
                -94121676.0,
                349922430.0,
                -446185740.0,
                185910725.0,
            ],
            39813120.0,
        ),
        (
            &[
                1519035525.0,
                -49286948607.0,
                284499769554.0,
                -614135872350.0,
                566098157625.0,
                -188699385875.0,
            ],
            6688604160.0,
        ),
    ];
    let n = n as f64;
    let r = n.hypot(x);
    let p2 = (n / r) * (n / r);
    let correction = Q
        .iter()
        .rev()
        .fold(0.0, |sum, (coefficients, denominator)| {
            let q = coefficients.iter().rev().fold(0.0, |q, c| q * p2 + c);
            (sum + q / denominator) / r
        });
    // r − x = n²/(r + x)
    n * (n / (r + x)) - n * (n / x).asinh() + correction.ln_1p()
}

/// n! (x/2)^{−n} · I_n(x) = Σ_{k=0}^∞ n! (x/2)^{2k} / (k!·(n+k)!), which lies in
/// \[1, exp(x)\].
fn bessel_i_series(n: usize, x: f64) -> Result<f64, SpecialError> {
    let h2 = (x / 2.0) * (x / 2.0);
    let mut term = 1.0;
    let mut sum = 1.0;
    let max_terms = iteration_cap(MAX_BESSEL_TERMS);
    for k in 1..=max_terms {
        term *= h2 / (k as f64 * (n + k) as f64);
        sum += term;
        if term < sum * 3e-16 {
            return Ok(sum);
        }
    }
    Err(SpecialError::no_convergence(FAMILY, max_terms))
}

/// Ratio I_μ(ξ) / I_{μ−1}(ξ) via the modified Lentz continued fraction.
///
/// CF: I_μ(ξ)/I_{μ−1}(ξ) = 1/(2μ/ξ + 1/(2(μ+1)/ξ + 1/(2(μ+2)/ξ + ...)))
fn bessel_i_ratio(mu: f64, xi: f64) -> Result<f64, SpecialError> {
    const TINY: f64 = 1e-300;
    let mut f = TINY;
    let mut c = f;
    let mut d = 0.0_f64;
    let max_terms = iteration_cap(MAX_RATIO_TERMS);
    for j in 1..=max_terms {
        let b = 2.0 * (mu + j as f64 - 1.0) / xi;
        d += b;
        if d.abs() < TINY {
            d = TINY;
        }
        d = 1.0 / d;
        c = b + 1.0 / c;
        if c.abs() < TINY {
            c = TINY;
        }
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() < 3e-15 {
            return Ok(f);
        }
    }
    Err(SpecialError::no_convergence(FAMILY, max_terms))
}

// ─── Marcum Q helper functions ────────────────────────────────────────────────

/// Ratio A_n(μ)/A_{n−1}(μ) for the coefficients of eq. (32).
///
/// A_n(μ) = 2^{−n} Γ(μ+½+n) / (n! Γ(μ+½−n)) telescopes to (μ² − (n−½)²)/(2n). Unlike
/// evaluating the Γ quotient through lnΓ, this keeps the sign: Γ(μ+½−n) is negative for
/// half of the negative half-integer arguments reached when n > μ + ½.
fn a_ratio(n: i32, mu: f64) -> f64 {
    let nh = n as f64 - 0.5;
    (mu * mu - nh * nh) / (2.0 * n as f64)
}

/// r(0) − 1 for the function r(θ) of eq. (95), written so that it does not cancel
/// near y = x + 1. `root` is √(1 + ξ²).
fn r0_minus_one(x: f64, y: f64, root: f64) -> f64 {
    (x + 1.0 - y) / (y * (1.0 + 2.0 * x / (1.0 + root)))
}

/// ζ²/2 from eq. (84), with Taylor expansion near δ = y − x − 1 ≈ 0.
fn half_zeta2(x: f64, y: f64, xi: f64) -> f64 {
    let delta = y - x - 1.0;
    if delta.abs() < 1e-3 {
        let z = delta / (2.0 * x + 1.0).powi(2);
        let c = [
            1.0,
            -(3.0 * x + 1.0) / 3.0,
            ((72.0 * x + 42.0) * x + 7.0) / 36.0,
            -(((2700.0 * x + 2142.0) * x + 657.0) * x + 73.0) / 540.0,
            ((((181440.0 * x + 177552.0) * x + 76356.0) * x + 15972.0) * x + 1331.0) / 12960.0,
        ];
        let s: f64 = c
            .iter()
            .enumerate()
            .map(|(k, &ck)| ck * z.powi(k as i32))
            .sum();
        (2.0 * x + 1.0).powi(3) * s * s / 2.0
    } else {
        // x + y − √(1 + ξ²) + ln r(0), without the cancellation of the first terms
        let root = xi.hypot(1.0);
        let gap = (y - x) / (y.sqrt() + x.sqrt());
        let shift = r0_minus_one(x, y, root);
        let log_r0 = if shift.abs() < 0.5 {
            shift.ln_1p()
        } else {
            ((1.0 + root) / (2.0 * y)).ln()
        };
        gap * gap - 1.0 / (root + xi) + log_r0
    }
}

/// θ/sin θ − 1 for 0 < θ < π.
fn theta_over_sin_minus_one(theta: f64) -> f64 {
    let difference = if theta < 0.5 {
        let t2 = theta * theta;
        let tail = 1.0 - t2 / 72.0 * (1.0 - t2 / 110.0 * (1.0 - t2 / 156.0));
        theta * t2 / 6.0 * (1.0 - t2 / 20.0 * (1.0 - t2 / 42.0 * tail))
    } else {
        theta - theta.sin()
    };
    difference / theta.sin()
}

/// The integrand exp(m ψ(θ)) f(θ) of section 5. ψ(θ) and r(θ) − cos θ are small
/// near θ = 0 and are formed from small terms.
fn quadrature_integrand(theta: f64, m: f64, x: f64, y: f64, xi: f64) -> f64 {
    let root = xi.hypot(1.0);
    let ratio_minus_one = theta_over_sin_minus_one(theta);
    let ratio = 1.0 + ratio_minus_one;
    let rho = ratio.hypot(xi);
    let rho_minus_root = ratio_minus_one * (ratio + 1.0) / (rho + root);
    let half_sin = (theta / 2.0).sin();
    let one_minus_cos = 2.0 * half_sin * half_sin;

    let growth = ratio_minus_one + rho_minus_root;
    let psi = rho_minus_root - one_minus_cos * rho - (growth / (1.0 + root)).ln_1p();

    let r = (ratio + rho) / (2.0 * y);
    let r_minus_cos = r0_minus_one(x, y, root) + growth / (2.0 * y) + one_minus_cos;
    // 1 − θ/tan θ
    let ratio_prime = ratio * one_minus_cos - ratio_minus_one;
    let r_prime_sin = (1.0 + ratio / rho) * ratio_prime / (2.0 * y);
    let sin = theta.sin();
    (m * psi).exp() * (r_prime_sin - r_minus_cos * r) / (r_minus_cos * r_minus_cos + sin * sin)
}

fn f1_f2(x: f64, m: f64) -> (f64, f64) {
    // √(4x + 2m), written so that it does not overflow while x is finite.
    let sq = 2.0 * (x + 0.5 * m).sqrt();
    (x + m - sq, x + m + sq)
}

// ─── Algorithm branches ───────────────────────────────────────────────────────

/// Series expansion (section 3) — used when x < 30.
///
/// Q_M(a,b) = exp(−x) · Σ_{n=0}^∞ x^n/n! · Q(M+n, y)
fn marcum_q_small_x(m: f64, x: f64, y: f64) -> Result<f64, SpecialError> {
    let mut s = 0.0;
    let mut term_factor = 1.0_f64;
    let max_terms = iteration_cap(MAX_SMALL_X_TERMS);
    for n in 0..max_terms {
        let t = term_factor * inc_gamma_q(m + n as f64, y, FAMILY)?;
        s += t;
        // s stays 0 while the leading Q(m+n, y) underflow; testing then would stop
        // the sum before it reaches its terms of largest magnitude
        if s > 0.0 && t <= f64::EPSILON * s {
            return Ok((-x).exp() * s);
        }
        term_factor *= x / (n as f64 + 1.0);
        // Every later term is zero, as for x = 0 or once x^n/n! underflows.
        if term_factor == 0.0 {
            return Ok((-x).exp() * s);
        }
    }
    Err(SpecialError::no_convergence(FAMILY, max_terms))
}

/// Asymptotic for large ξ = 2√(xy) with M² < 2ξ  (section 4.1).
fn marcum_q_large_xy(m: f64, x: f64, y: f64, xi: f64) -> Result<f64, SpecialError> {
    let delta = y.sqrt() - x.sqrt();
    let half_gauss = (-delta * delta / 2.0).exp();
    if half_gauss == 0.0 {
        // The sum is 0 or 1. The factors in its terms can overflow (for a or b
        // above about 1e150), which would give NaN.
        return Ok(if x > y { 1.0 } else { 0.0 });
    }
    // For x < y every term has the factor exp(−δ²), while (y/x)^{M/2} can be
    // large. The factor is left out of the terms and applied to their sum:
    // with it, the terms would reach the subnormal range, and lose digits,
    // where the sum does not.
    let (gauss, erfc, scale) = if x > y {
        (half_gauss * half_gauss, erfc_real(delta.abs())?, 1.0)
    } else {
        (1.0, erfc_scaled(delta.abs())?, half_gauss)
    };
    let sigma = delta * delta / xi;
    let rho0 = (y / x).sqrt();
    let rho_fac = (y / x).powf(m / 2.0) / (8.0 * PI).sqrt();
    let ef = gauss * xi.sqrt();

    let phi = if delta.abs() < 1e-5 {
        if sigma == 0.0 {
            0.0
        } else {
            (PI / sigma).sqrt() - 2.0 * xi.sqrt()
        }
    } else {
        (PI / sigma).sqrt() * erfc
    };

    let mut big_phi = phi;
    // The sign and the start of the sum must agree on the side of x = y, also
    // where rho0 rounds to 1.
    let half_erfc = rho0.powf(m - 0.5) / 2.0 * erfc;
    let (mut s, mut big_psi) = if x > y {
        (1.0, -half_erfc)
    } else {
        (0.0, half_erfc)
    };
    let mut rho_t = rho_fac;
    let mut ef_cur = ef;
    let mut a_lo = 1.0_f64; // A_n(μ−1), starting from A_0 = 1
    let mut a_hi = 1.0_f64; // A_n(μ)

    // A single small term does not end the series: A_n(μ−1)/A_n(μ) is
    // (μ−½−n)/(μ−½+n), so the factor a_lo − a_hi/ρ₀ below vanishes at the n, if
    // any, where this equals 1/ρ₀, and the terms after it are not small. There is
    // at most one such n, so two consecutive small terms are conclusive.
    let mut previous_small = false;
    // Φ_n = σ^{n−½} Γ(½−n, δ²), here with exp(δ²) factored out if x < y. One step
    // of its recurrence multiplies a relative error by δ²/(n−½), so it is used
    // upward only for n > δ² + ½. Below, D_n = ef/Φ_n comes from the continued
    // fraction at the last n of a block and from the recurrence downward.
    const BLOCK: usize = 8;
    let delta2 = delta * delta;
    let turning = (delta2 + 0.5).min(i32::MAX as f64) as usize;
    let mut denominators = [0.0_f64; BLOCK];
    let mut block_end = 0;
    let max_terms = iteration_cap(MAX_LARGE_XI_TERMS);
    for n in 1..=max_terms {
        s += big_psi;
        let small = big_psi.abs() <= f64::EPSILON * s.abs();
        if small && previous_small {
            return Ok(s.max(0.0) * scale * scale);
        }
        previous_small = small;
        rho_t = -rho_t;
        ef_cur /= xi;
        big_phi = if delta2 > 1.0 && n <= turning {
            if n > block_end {
                block_end = (n + BLOCK - 1).min(turning);
                let mut denominator = legendre_fraction(0.5 - block_end as f64, delta2, FAMILY)?;
                for k in (n..=block_end).rev() {
                    denominators[(k - 1) % BLOCK] = denominator;
                    denominator = delta2 / (1.0 - (k as f64 - 0.5) / denominator);
                }
            }
            ef_cur / denominators[(n - 1) % BLOCK]
        } else {
            (ef_cur - sigma * big_phi) / (n as f64 - 0.5)
        };
        let n = n as i32;
        a_lo *= a_ratio(n, m - 1.0);
        a_hi *= a_ratio(n, m);
        big_psi = rho_t * (a_lo - a_hi / rho0) * big_phi;
    }
    Err(SpecialError::no_convergence(FAMILY, max_terms))
}

/// Recurrence (eq. 14) — stable when y is near the expected range.
fn marcum_q_recurrence(m: f64, x: f64, y: f64, xi: f64) -> Result<f64, SpecialError> {
    let root = (y / x).sqrt();
    let mu_start = m - (m - (2.0 * xi).sqrt() + 1.0).ceil();
    let mut mu = mu_start;
    let mut qm1 = marcum_q_modified(mu - 1.0, x, y)?;
    let mut q0 = marcum_q_modified(mu, x, y)?;

    while mu < m - f64::EPSILON * m {
        let cm = root * bessel_i_ratio(mu, xi)?;
        let q1 = (1.0 + cm) * q0 - cm * qm1;
        qm1 = q0;
        q0 = q1;
        mu += 1.0;
    }
    Ok(q0)
}

/// Centered Poisson-gamma mixture for large M.
fn marcum_q_large_m(m: f64, x: f64, y: f64) -> Result<f64, SpecialError> {
    let mode = x.floor() as usize;
    let mut sum = inc_gamma_q(m + mode as f64, y, FAMILY)?;
    let mut weights = 1.0;

    let mut weight = 1.0;
    for n in (1..=mode).rev() {
        weight *= n as f64 / x;
        sum += weight * inc_gamma_q(m + (n - 1) as f64, y, FAMILY)?;
        weights += weight;
        let ratio = (n - 1) as f64 / x;
        if weight * ratio <= f64::EPSILON * weights * (1.0 - ratio) {
            break;
        }
    }

    // The weights x^n/n! decrease once n > x, so this loop ends.
    weight = 1.0;
    let mut n = mode;
    loop {
        n += 1;
        weight *= x / n as f64;
        sum += weight * inc_gamma_q(m + n as f64, y, FAMILY)?;
        weights += weight;
        let ratio = x / (n + 1) as f64;
        if weight * ratio <= f64::EPSILON * weights * (1.0 - ratio) {
            break;
        }
    }
    Ok(sum / weights)
}

/// Quadrature of the integral representation (section 5).
///
/// The integrand has a peak at θ = 0, which is narrower the closer y is to x + 1
/// and the larger x and m are, so the quadrature is adaptive.
fn marcum_q_quadrature(m: f64, x: f64, y: f64, xi: f64) -> Result<f64, SpecialError> {
    let scale = (-m * half_zeta2(x, y, xi)).exp() / PI;
    let complement = x + 1.0 >= y;
    if scale == 0.0 {
        return Ok(if complement { 1.0 } else { 0.0 });
    }
    // Where the integral is added to 1, only its absolute error matters.
    let tolerance = if complement {
        f64::EPSILON / 4.0 / scale
    } else {
        0.0
    };
    let integral = scale
        * integrate(
            |theta| quadrature_integrand(theta, m, x, y, xi),
            0.0,
            PI - 1.0 / 512.0,
            tolerance,
            MAX_QUADRATURE_INTERVALS,
            FAMILY,
        )?;
    Ok(if complement { 1.0 + integral } else { integral })
}

// ─── Core dispatch ────────────────────────────────────────────────────────────

fn marcum_q_modified(m: f64, x: f64, y: f64) -> Result<f64, SpecialError> {
    if y == 0.0 {
        // Q_μ(a, 0) = 1; the quadrature branch would divide by y here.
        return Ok(1.0);
    }
    let xi = 2.0 * (x * y).sqrt();
    let (f1, f2) = f1_f2(x, m);

    let mut qv = if x < 30.0 {
        marcum_q_small_x(m, x, y)?
    } else if xi > 30.0 && m * m < 2.0 * xi {
        marcum_q_large_xy(m, x, y, xi)?
    } else if f1 < y && y < f2 && m < 135.0 {
        marcum_q_recurrence(m, x, y, xi)?
    } else if f1 < y && y < f2 {
        marcum_q_large_m(m, x, y)?
    } else {
        marcum_q_quadrature(m, x / m, y / m, xi / m)?
    };

    if qv > 1.0 && qv < 1.0 + f64::EPSILON {
        qv = 1.0;
    }
    Ok(qv)
}

// ─── Public API ───────────────────────────────────────────────────────────────

/// Generalized Marcum Q-function Q_μ(a, b).
///
/// Defined as
///
/// ```text
/// Q_μ(a, b) = exp(−(a²+b²)/2) · Σ_{k=1−μ}^∞ (a/b)^k · I_k(ab)
/// ```
///
/// where I_ν is the modified Bessel function of the first kind. Returns a
/// value in \[0, 1\].
///
/// Widely used in communications and radar signal processing — for integer
/// order M it gives the probability that a non-central chi-squared random
/// variable with 2M degrees of freedom and non-centrality parameter a²
/// exceeds the threshold b².
///
/// The implementation automatically selects among series expansion, asymptotic
/// expansion, recurrence, and quadrature fallback depending on the input
/// parameters.
///
/// Reference: <https://arxiv.org/pdf/1311.0681v1>
///
/// Returns NaN unless μ ≥ 0.5, a ≥ 0 and b ≥ 0.
///
/// # Examples
///
/// ```
/// use few_special_functions::marcum_q::marcum_q;
///
/// // Q_1(a, 0) = 1 for any a ≥ 0 (integrating the full distribution)
/// assert!((marcum_q(1.0, 2.0, 0.0) - 1.0).abs() < 1e-12);
///
/// // Q_1(0, b) = exp(−b²/2) (Rayleigh tail)
/// let b = 2.0_f64;
/// assert!((marcum_q(1.0, 0.0, b) - (-b * b / 2.0).exp()).abs() < 1e-10);
/// ```
pub fn marcum_q(mu: f64, a: f64, b: f64) -> f64 {
    marcum_q_checked(mu, a, b).unwrap_or(f64::NAN)
}

/// [`marcum_q`], reporting a numerical failure instead of returning NaN.
///
/// # Errors
///
/// [`SpecialError::NoConvergence`] if a series or continued fraction reaches
/// its cap (see the module documentation).
///
/// # Examples
///
/// ```
/// use few_special_functions::marcum_q::{marcum_q, marcum_q_checked};
///
/// assert_eq!(marcum_q_checked(2.5, 1.0, 3.0), Ok(marcum_q(2.5, 1.0, 3.0)));
/// ```
pub fn marcum_q_checked(mu: f64, a: f64, b: f64) -> Result<f64, SpecialError> {
    if !(mu >= 0.5 && mu.is_finite() && a >= 0.0 && b >= 0.0) {
        return Ok(f64::NAN);
    }
    marcum_q_modified(mu, a * a / 2.0, b * b / 2.0)
}

/// Standard Marcum Q-function of order one.
///
/// # Examples
///
/// ```
/// use few_special_functions::marcum_q::{marcum_q, marcum_q_order_one};
///
/// // Q_1(0, b) = exp(−b²/2)
/// let b = 1.5_f64;
/// assert!((marcum_q_order_one(0.0, b) - (-b * b / 2.0).exp()).abs() < 1e-15);
/// assert_eq!(marcum_q_order_one(1.0, 2.0), marcum_q(1.0, 1.0, 2.0));
/// ```
pub fn marcum_q_order_one(a: f64, b: f64) -> f64 {
    marcum_q(1.0, a, b)
}

/// [`marcum_q_order_one`], reporting a numerical failure instead of returning
/// NaN.
///
/// # Errors
///
/// As for [`marcum_q_checked`].
///
/// # Examples
///
/// ```
/// use few_special_functions::marcum_q::{marcum_q_order_one, marcum_q_order_one_checked};
///
/// assert_eq!(marcum_q_order_one_checked(1.0, 2.0), Ok(marcum_q_order_one(1.0, 2.0)));
/// ```
pub fn marcum_q_order_one_checked(a: f64, b: f64) -> Result<f64, SpecialError> {
    marcum_q_checked(1.0, a, b)
}

/// Derivative ∂Q_M(a,b)/∂b of the Marcum Q-function (integer order M).
///
/// ```text
/// dQ_M/db = −(b^M / a^{M−1}) · exp(−(a²+b²)/2) · I_{M−1}(ab)
/// ```
///
/// The powers, the exponential and the leading factor of I_{M−1}(ab) are
/// combined before exponentiation, because each of them can overflow or
/// underflow where the product does not.
///
/// Returns NaN unless a > 0 and b ≥ 0.
///
/// # Examples
///
/// ```
/// use few_special_functions::marcum_q::dq_db;
/// use std::num::NonZeroU32;
///
/// // dQ/db is always ≤ 0 (Q is non-increasing in b)
/// assert!(dq_db(NonZeroU32::MIN, 1.0, 1.0) <= 0.0);
/// ```
pub fn dq_db(m: NonZeroU32, a: f64, b: f64) -> f64 {
    dq_db_checked(m, a, b).unwrap_or(f64::NAN)
}

/// [`dq_db`], reporting a numerical failure instead of returning NaN.
///
/// # Errors
///
/// [`SpecialError::NoConvergence`] if the series for `I_{M−1}(ab)` reaches its
/// cap.
///
/// # Examples
///
/// ```
/// use few_special_functions::marcum_q::{dq_db, dq_db_checked};
/// use std::num::NonZeroU32;
///
/// let m = NonZeroU32::new(2).expect("2 is nonzero");
/// assert_eq!(dq_db_checked(m, 1.0, 2.0), Ok(dq_db(m, 1.0, 2.0)));
/// ```
pub fn dq_db_checked(m: NonZeroU32, a: f64, b: f64) -> Result<f64, SpecialError> {
    if !(a > 0.0 && b >= 0.0) {
        return Ok(f64::NAN);
    }
    if b == 0.0 {
        return Ok(0.0);
    }
    let n = m.get() as usize - 1;
    let ab = a * b;
    let gauss = -(a - b).powi(2) / 2.0;
    if ab > 700.0 {
        // dQ/db = −b · (b/a)^n · exp(−(a−b)²/2) · [exp(−ab)·I_n(ab)]
        let log_scale = n as f64 * (b.ln() - a.ln()) + gauss + log_bessel_i_uniform(n, ab);
        Ok(-b * log_scale.exp() / (2.0 * PI * (n as f64).hypot(ab)).sqrt())
    } else {
        // (b/a)^n · I_n(ab) = (b²/2)^n/n! · S with 1 <= S <= exp(ab), so
        // dQ/db = −b · (b²/2)^n/n! · exp(−(a−b)²/2 − ab) · S.
        // The factor before S is at most b; half of its exponent goes on either
        // side of S so that it does not underflow while S is large.
        let log_power = n as f64 * (2.0 * b.ln() - LN_2) - libm::lgamma(n as f64 + 1.0);
        let half = ((log_power + gauss - ab) / 2.0).exp();
        Ok(-b * half * bessel_i_series(n, ab)? * half)
    }
}

/// Derivative with respect to `b` of the order-one Marcum Q-function.
///
/// # Examples
///
/// ```
/// use few_special_functions::marcum_q::{dq_db_order_one, marcum_q_order_one};
///
/// // Agrees with a central difference of Q_1 in b.
/// let (a, b, h) = (1.0, 2.0, 1e-5);
/// let slope = (marcum_q_order_one(a, b + h) - marcum_q_order_one(a, b - h)) / (2.0 * h);
/// assert!((dq_db_order_one(a, b) - slope).abs() < 1e-9);
/// ```
pub fn dq_db_order_one(a: f64, b: f64) -> f64 {
    dq_db(NonZeroU32::MIN, a, b)
}

/// [`dq_db_order_one`], reporting a numerical failure instead of returning
/// NaN.
///
/// # Errors
///
/// As for [`dq_db_checked`].
///
/// # Examples
///
/// ```
/// use few_special_functions::marcum_q::{dq_db_order_one, dq_db_order_one_checked};
///
/// assert_eq!(dq_db_order_one_checked(1.0, 2.0), Ok(dq_db_order_one(1.0, 2.0)));
/// ```
pub fn dq_db_order_one_checked(a: f64, b: f64) -> Result<f64, SpecialError> {
    dq_db_checked(NonZeroU32::MIN, a, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erfc_known() {
        // erfc(0) = 1, erfc(∞) = 0
        assert!((erfc_real(0.0).unwrap_or(f64::NAN) - 1.0).abs() < 1e-15);
        // erfc(1) ≈ 0.157299
        assert!((erfc_real(1.0).unwrap_or(f64::NAN) - 0.15729920705028513).abs() < 1e-12);
        // erfc(-1) = 2 - erfc(1)
        assert!(
            (erfc_real(-1.0).unwrap_or(f64::NAN) - (2.0 - erfc_real(1.0).unwrap_or(f64::NAN)))
                .abs()
                < 1e-15
        );
    }

    #[test]
    fn erfc_relative_accuracy_below_the_asymptotic_split() {
        // The erf series this replaces was subtracted from 1, costing five digits near x = 4.
        #[allow(clippy::excessive_precision)]
        let refs = [
            (0.5_f64, 0.479500122186953462_f64),
            (1.5, 0.0338948535246892729),
            (2.5, 0.00040695201744495894),
            (3.0, 0.0000220904969985854414),
            (3.5, 7.43098372341412746e-7),
            (3.9, 3.47922485972317423e-8),
            (3.999, 1.55447494909950056e-8),
            (4.5, 1.96616044154288748e-10),
            (6.0, 2.15197367124989131e-17),
            (20.0, 5.39586561160790086e-176),
        ];
        for (x, want) in refs {
            let got = erfc_real(x).unwrap_or(f64::NAN);
            let rel = (got - want).abs() / want;
            assert!(
                rel < 1e-11,
                "erfc({x}): got {got:.17e}, want {want:.17e}, rel {rel:.2e}"
            );
            // erfc(−x) = 2 − erfc(x)
            assert!((erfc_real(-x).unwrap_or(f64::NAN) - (2.0 - got)).abs() <= 4.0 * f64::EPSILON);
        }
    }

    #[test]
    fn a_ratio_keeps_the_sign_past_the_gamma_pole() {
        // A_n(μ) = 2^{−n} Γ(μ+½+n)/(n! Γ(μ+½−n)); for μ = 0 the first ratio is negative
        // because Γ(−½) < 0, which lnΓ cannot express.
        assert!(
            (a_ratio(1, 0.0) - -0.125).abs() < 1e-15,
            "{}",
            a_ratio(1, 0.0)
        );
        assert!((a_ratio(1, 19.0) - 180.375).abs() < 1e-12);
        // μ = n − ½ sits on the pole of Γ(μ+½−n): A_n and every later term vanish.
        assert_eq!(a_ratio(1, 0.5), 0.0);
        assert_eq!(a_ratio(3, 2.5), 0.0);
    }

    #[test]
    fn bessel_i_known() {
        // exp(-x)·I_0(x): at x=1 ≈ 0.46575
        let v = bessel_i_series(0, 1.0).unwrap_or(f64::NAN) * (-1.0_f64).exp();
        assert!((v - 0.46575960759364043).abs() < 1e-15, "got {v}");
        // The two methods agree where dq_db switches between them.
        for n in [0, 1, 4, 30, 129] {
            let x = 700.0_f64;
            let log_factor = n as f64 * (x / 2.0).ln() - libm::lgamma(n as f64 + 1.0) - x;
            let series = bessel_i_series(n, x).unwrap_or(f64::NAN) * log_factor.exp();
            let uniform =
                log_bessel_i_uniform(n, x).exp() / (2.0 * PI * (n as f64).hypot(x)).sqrt();
            assert!((series - uniform).abs() < 1e-12 * uniform, "n = {n}");
        }
    }

    #[test]
    fn marcum_q_known() {
        assert!((marcum_q(1.0, 0.2, 0.6) - 0.838249985438908).abs() < 1e-9);
        assert!((marcum_q(5.0, 0.2, 0.6) - 0.999998670306184).abs() < 1e-9);
        assert!((marcum_q(1.0, 1.2, 1.6) - 0.501536568390858).abs() < 1e-9);
    }

    #[test]
    fn marcum_q_at_huge_arguments() {
        // The terms of the large-ξ expansion underflow and their factors overflow.
        for mu in [0.5, 2.0, 200.0] {
            for huge in [1e154, 1e200, f64::INFINITY] {
                assert_eq!(marcum_q_checked(mu, huge, 5.0), Ok(1.0), "a = {huge}");
            }
            for huge in [1e153, 1e154] {
                assert_eq!(marcum_q_checked(mu, 9.0, huge), Ok(0.0), "b = {huge}");
            }
        }
    }

    #[test]
    fn marcum_q_where_four_x_overflows() {
        // 4·a²/2 overflows from a ≈ 9.48e153, a²/2 from a ≈ 1.34e154.
        for mu in [0.5, 2.0, 50.0, 134.0, 136.0, 1000.0] {
            for a in [9.4e153, 9.5e153, 1e154, 1.3e154, 1.4e154] {
                for b in [1e-160, 1e-155, 1e-153, 1e-150, 1.0, 1e100] {
                    assert_eq!(marcum_q_checked(mu, a, b), Ok(1.0), "{mu}, {a}, {b}");
                }
            }
        }
    }

    #[test]
    fn iteration_caps_report_no_convergence() {
        use crate::error::with_iteration_cap;
        let expected = Some(SpecialError::no_convergence(FAMILY, 1));
        with_iteration_cap(1, || {
            // a²/2 = 2 < 30 takes the series in Q(μ + n, y), whose terms come
            // from Q(a, x); a²/2 = 50 with b²/2 = 60 the large-ξ expansion.
            for (a, b) in [(2.0, 3.0), (10.0, 60.0_f64.sqrt() * 2.0_f64.sqrt())] {
                assert_eq!(marcum_q_checked(2.0, a, b).err(), expected, "a = {a}");
                assert!(marcum_q(2.0, a, b).is_nan(), "a = {a}");
            }
            // Just above the range of the recurrence: the quadrature.
            assert_eq!(marcum_q_checked(300.0, 200.0, 203.0).err(), expected);
            assert!(marcum_q(300.0, 200.0, 203.0).is_nan());
            assert_eq!(dq_db_order_one_checked(1.0, 2.0).err(), expected);
            assert!(dq_db_order_one(1.0, 2.0).is_nan());
        });
        // The Bessel-ratio continued fraction of the recurrence in μ.
        assert_eq!(
            with_iteration_cap(1, || bessel_i_ratio(2.0, 40.0).err()),
            expected
        );
    }

    #[test]
    fn arguments_outside_the_domain_give_nan() {
        for (mu, a, b) in [(0.3, 1.0, 1.0), (1.0, -1.0, 1.0), (1.0, 1.0, -1.0)] {
            assert_eq!(marcum_q_checked(mu, a, b).map(f64::is_nan), Ok(true));
        }
        assert_eq!(dq_db_order_one_checked(0.0, 1.0).map(f64::is_nan), Ok(true));
    }
}
