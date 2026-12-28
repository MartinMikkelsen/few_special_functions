//! Real-order Bessel functions `J_ν(x)` and `Y_ν(x)` for real `ν` and `x > 0`.
//!
//! Crate-internal building block for the Struve and Jahnke–Emden functions.
//! Written for this crate from the published algorithms; no code was ported:
//!
//! - N. M. Temme, *On the numerical evaluation of the ordinary Bessel function
//!   of the second kind*, J. Comput. Phys. **21** (1976) 343–350: the series
//!   `Y_μ = −Σ c_k g_k`, `g_k = f_k + (2/μ) sin²(μπ/2) q_k`, and
//!   `Y_{μ+1} = −(2/x) Σ c_k (p_k − k g_k)`, `|μ| ≤ 1/2`, used for `x < 2`;
//! - A. R. Barnett, D. H. Feng, J. W. Steed and L. J. B. Goldfarb, Comput.
//!   Phys. Commun. **8** (1974) 377–395: the continued fractions CF1 for
//!   `J'_ν/J_ν` and CF2 for `(J'_μ + iY'_μ)/(J_μ + iY_μ)`, used for `x ≥ 2`;
//! - DLMF 10.6.1 (recurrences), 10.5.2 (Wronskian), 10.4.6/10.4.7
//!   (reflection) and 10.17.3/10.17.4 (Hankel's expansion for large `x`);
//! - the Taylor coefficients of `1/Γ` (DLMF 5.7.1), computed with mpmath 1.3.0
//!   at 40 digits.
//!
//! The order is reduced to `μ = ν − n` and the result recurred: `J` downward
//! from `ν` (the minimal solution), `Y` upward from `μ`.

use crate::SpecialError;
use crate::error::iteration_cap;
use num_complex::Complex64;
use std::f64::consts::PI;

const FAMILY: &str = "bessel";

/// Cap on the terms of each series and continued fraction. CF1 needs about
/// `x` terms, so it is the binding cap for very large `x` below the Hankel
/// region.
const MAX_ITERATIONS: usize = 10_000_000;

/// `c_k`, `k = 1..=28`, with `1/Γ(z) = Σ c_k z^k` (DLMF 5.7.1).
const RGAMMA_TAYLOR: [f64; 28] = [
    1.0,
    std::f64::consts::EULER_GAMMA,
    -0.655878071520253881077,
    -0.042002635034095235529,
    0.1665386113822914895017,
    -0.04219773455554433674821,
    -0.009621971527876973562115,
    0.007218943246663099542395,
    -0.001165167591859065112114,
    -0.0002152416741149509728157,
    0.0001280502823881161861532,
    -0.00002013485478078823865569,
    -0.000001250493482142670657345,
    0.000001133027231981695882374,
    -2.05633841697760710345e-7,
    6.116095104481415817862e-9,
    5.002007644469222930056e-9,
    -1.181274570487020144588e-9,
    1.043426711691100510492e-10,
    7.78226343990507125405e-12,
    -3.696805618642205708188e-12,
    5.100370287454475979015e-13,
    -2.058326053566506783222e-14,
    -5.34812253942301798237e-15,
    1.226778628238260790159e-15,
    -1.181259301697458769514e-16,
    1.18669225475160033258e-18,
    1.412380655318031781556e-18,
];

/// Temme's `Γ₁(μ) = (1/Γ(1−μ) − 1/Γ(1+μ))/(2μ)` and
/// `Γ₂(μ) = (1/Γ(1−μ) + 1/Γ(1+μ))/2` for `|μ| ≤ 1/2`, from the Taylor series
/// of `1/Γ`: `1/Γ(1+μ) = Σ c_{j+1} μ^j`, so `Γ₁ = −Σ c_{2i+2} μ^{2i}` and
/// `Γ₂ = Σ c_{2i+1} μ^{2i}`.
fn temme_gammas(mu: f64) -> (f64, f64) {
    let mu2 = mu * mu;
    let (mut g1, mut g2) = (0.0, 0.0);
    for i in (0..RGAMMA_TAYLOR.len() / 2).rev() {
        g1 = g1 * mu2 - RGAMMA_TAYLOR[2 * i + 1];
        g2 = g2 * mu2 + RGAMMA_TAYLOR[2 * i];
    }
    (g1, g2)
}

/// `sin(πx)`, exact at integers and half-integers and accurate to a few `ε`
/// relative to its value near the zeros.
pub(crate) fn sin_pi(x: f64) -> f64 {
    // x mod 2 in [−1, 1], then sin(πr) = sin(π(±1 − r)) to reach [−1/2, 1/2].
    // Both reductions are exact, so the distance to the nearest integer keeps
    // all its digits; near ±π the rounded product πr would lose them.
    let r = x - 2.0 * (x / 2.0).round();
    let r = if r.abs() > 0.5 { r.signum() - r } else { r };
    (PI * r).sin()
}

/// `cos(πx)`, exact at integers and half-integers.
pub(crate) fn cos_pi(x: f64) -> f64 {
    sin_pi(x + 0.5)
}

/// Temme's series for `Y_μ(x)` and `Y_{μ+1}(x)`, `|μ| ≤ 1/2`, `0 < x < 2`.
fn temme_y(mu: f64, x: f64) -> Result<(f64, f64), SpecialError> {
    let (g1, g2) = temme_gammas(mu);
    let ln_2_over_x = -(0.5 * x).ln();
    let sigma = mu * ln_2_over_x;
    let mu_pi_over_sin = if mu == 0.0 { 1.0 } else { PI * mu / sin_pi(mu) };
    let sinh_sigma_over_sigma = if sigma == 0.0 {
        1.0
    } else {
        sigma.sinh() / sigma
    };
    let e = sigma.exp(); // (2/x)^μ
    let mut f =
        2.0 / PI * mu_pi_over_sin * (g1 * sigma.cosh() + g2 * sinh_sigma_over_sigma * ln_2_over_x);
    // p₀ = (x/2)^{−μ} Γ(1+μ)/π and q₀ = (x/2)^{μ} Γ(1−μ)/π.
    let mut p = e / (PI * (g2 - mu * g1));
    let mut q = 1.0 / (e * PI * (g2 + mu * g1));
    // Temme's g_k = f_k + (2/μ) sin²(μπ/2) q_k; the factor vanishes at μ = 0.
    let r = if mu == 0.0 {
        0.0
    } else {
        2.0 / mu * sin_pi(0.5 * mu).powi(2)
    };
    let d = -0.25 * x * x;
    let mut c = 1.0;
    let mut sum = f + r * q;
    let mut sum1 = p;
    let cap = iteration_cap(MAX_ITERATIONS);
    for k in 1..=cap {
        let kf = k as f64;
        f = (kf * f + p + q) / (kf * kf - mu * mu);
        c *= d / kf;
        p /= kf - mu;
        q /= kf + mu;
        let term = c * (f + r * q);
        sum += term;
        let term1 = c * p - kf * term;
        sum1 += term1;
        if term.abs() <= f64::EPSILON * sum.abs() && term1.abs() <= f64::EPSILON * sum1.abs() {
            return Ok((-sum, -2.0 / x * sum1));
        }
    }
    Err(SpecialError::no_convergence(FAMILY, cap))
}

/// CF1: `J'_ν/J_ν = ν/x − 1/(2(ν+1)/x − 1/(2(ν+2)/x − …))` by the modified
/// Lentz method, and the sign of `J_ν`: the product of the signs of the
/// ratios `J_{ν+k}/J_{ν+k−1}`, since `J_{ν+k}(x) > 0` once `ν + k > x`.
fn cf1(nu: f64, x: f64) -> Result<(f64, f64), SpecialError> {
    const TINY: f64 = 1e-300;
    let inv_x = 1.0 / x;
    let mut f = (nu * inv_x).max(TINY);
    if nu * inv_x == 0.0 {
        f = TINY;
    }
    let mut c = f;
    let mut d = 0.0;
    let mut sign = 1.0;
    let cap = iteration_cap(MAX_ITERATIONS);
    for k in 1..=cap {
        let b = 2.0 * (nu + k as f64) * inv_x;
        d = b - d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = b - 1.0 / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if d < 0.0 {
            sign = -sign;
        }
        if (delta - 1.0).abs() <= f64::EPSILON {
            return Ok((f, sign));
        }
    }
    Err(SpecialError::no_convergence(FAMILY, cap))
}

/// CF2: `p + iq = (J'_μ + iY'_μ)/(J_μ + iY_μ)
/// = −1/(2x) + i + (i/x) T`, `T = a₁/(b₁ + a₂/(b₂ + …))`,
/// `a_k = (k − 1/2)² − μ²`, `b_k = 2(x + ik)`, by complex modified Lentz.
fn cf2(mu: f64, x: f64) -> Result<(f64, f64), SpecialError> {
    // num-complex divides as a·conj(c)/|c|², so the guard must keep |c|²
    // representable; the fraction is started at b₁ ≠ 0 rather than at a
    // tiny seed: U = b₁ + a₂/(b₂ + …), T = a₁/U.
    const TINY: f64 = 1e-150;
    let tiny = Complex64::new(TINY, 0.0);
    let coefficient = |k: f64| {
        (
            (k - 0.5) * (k - 0.5) - mu * mu,
            Complex64::new(2.0 * x, 2.0 * k),
        )
    };
    let (a1, b1) = coefficient(1.0);
    let mut f = b1;
    let mut c = f;
    let mut d = Complex64::new(0.0, 0.0);
    let cap = iteration_cap(MAX_ITERATIONS);
    for k in 2..=cap {
        let (a, b) = coefficient(k as f64);
        d = b + a * d;
        if d.norm() < TINY {
            d = tiny;
        }
        c = b + a / c;
        if c.norm() < TINY {
            c = tiny;
        }
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).norm() <= 4.0 * f64::EPSILON {
            let t = a1 / f;
            let pq = Complex64::new(-0.5 / x, 1.0) + Complex64::new(0.0, 1.0 / x) * t;
            return Ok((pq.re, pq.im));
        }
    }
    Err(SpecialError::no_convergence(FAMILY, cap))
}

/// Hankel's expansion (DLMF 10.17.3/10.17.4) for large `x`, when its terms
/// fall below `ε` relative before they start to grow; `None` otherwise.
fn hankel(nu: f64, x: f64) -> Option<(f64, f64)> {
    let m = 4.0 * nu * nu;
    let (mut p, mut q) = (1.0, 0.0);
    let mut term = 1.0;
    let mut previous = f64::INFINITY;
    for k in 1..200 {
        let kf = k as f64;
        term *= (m - (2.0 * kf - 1.0).powi(2)) / (kf * 8.0 * x);
        let magnitude = term.abs();
        if magnitude > previous {
            return None;
        }
        previous = magnitude;
        if k % 2 == 1 {
            q += if k % 4 == 1 { term } else { -term };
        } else {
            p += if k % 4 == 2 { -term } else { term };
        }
        if magnitude <= 0.5 * f64::EPSILON * p.abs().max(q.abs()).max(1.0) {
            // ω = x − νπ/2 − π/4; expand cos/sin(x − φ) with an exact φ.
            let phase = 0.5 * nu + 0.25;
            let (sx, cx) = x.sin_cos();
            let (sp, cp) = (sin_pi(phase), cos_pi(phase));
            let cos_w = cx * cp + sx * sp;
            let sin_w = sx * cp - cx * sp;
            let scale = (2.0 / (PI * x)).sqrt();
            return Some((
                scale * (p * cos_w - q * sin_w),
                scale * (p * sin_w + q * cos_w),
            ));
        }
    }
    None
}

/// `(J_ν(x), Y_ν(x))` for `ν ≥ 0`, `x > 0`, both finite.
fn jy_nonnegative(nu: f64, x: f64) -> Result<(f64, f64), SpecialError> {
    if x > 25.0
        && x > nu * nu
        && let Some(values) = hankel(nu, x)
    {
        return Ok(values);
    }
    let n = if x < 2.0 {
        (nu + 0.5).floor()
    } else {
        (nu - x + 1.5).floor().max(0.0)
    };
    let mu = nu - n;
    let (f_nu, sign) = cf1(nu, x)?;
    // Recur J and J' downward from ν to μ with J_ν = sign (unnormalized),
    // rescaling to keep the values representable.
    let mut j = sign;
    let mut jp = f_nu * j;
    let j_nu = j;
    let mut log_scale = 0.0_f64;
    let mut order = nu;
    for _ in 0..n as u64 {
        let j_previous = order / x * j + jp;
        order -= 1.0;
        jp = order / x * j_previous - j;
        j = j_previous;
        if j.abs() > 1e250 {
            j *= 1e-250;
            jp *= 1e-250;
            log_scale += 250.0 * std::f64::consts::LN_10;
        }
    }
    let f_mu = jp / j;
    let w = 2.0 / (PI * x);
    let (j_mu, y_mu, y_mu1) = if x < 2.0 {
        let (y_mu, y_mu1) = temme_y(mu, x)?;
        let yp_mu = mu / x * y_mu - y_mu1;
        (w / (yp_mu - f_mu * y_mu), y_mu, y_mu1)
    } else {
        let (p, q) = cf2(mu, x)?;
        let gamma = (p - f_mu) / q;
        let j_mu = (w / (q + gamma * (p - f_mu))).sqrt().copysign(j);
        let y_mu = gamma * j_mu;
        let yp_mu = y_mu * (p + q / gamma);
        (j_mu, y_mu, mu / x * y_mu - yp_mu)
    };
    // J_ν = j_nu · (J_μ / j), with j carrying the factor exp(−log_scale).
    let ratio = j_mu / j;
    let j_value = if log_scale == 0.0 {
        j_nu * ratio
    } else {
        j_nu * ratio.signum() * (ratio.abs().ln() - log_scale).exp()
    };
    let (mut y_previous, mut y) = (y_mu, y_mu1);
    let mut order = mu + 1.0;
    for _ in 0..n as u64 {
        let y_next = 2.0 * order / x * y - y_previous;
        y_previous = y;
        y = y_next;
        order += 1.0;
        if !y.is_finite() {
            // |Y| grows with the order from here on: Y_ν = −∞ too.
            y_previous = y;
            break;
        }
    }
    Ok((j_value, if n == 0.0 { y_mu } else { y_previous }))
}

/// `(J_ν(x), Y_ν(x))` for real `ν` and `x > 0`; reflection (DLMF 10.4.7)
/// for negative non-integer orders, `(−1)^n` for negative integers.
pub(crate) fn bessel_jy(nu: f64, x: f64) -> Result<(f64, f64), SpecialError> {
    if nu.is_nan() || x.is_nan() || x <= 0.0 || nu.is_infinite() {
        return Ok((f64::NAN, f64::NAN));
    }
    if x.is_infinite() {
        return Ok((0.0, 0.0));
    }
    if nu >= 0.0 {
        return jy_nonnegative(nu, x);
    }
    let (j, y) = jy_nonnegative(-nu, x)?;
    if nu == nu.round() {
        let parity = if (-nu).rem_euclid(2.0) == 0.0 {
            1.0
        } else {
            -1.0
        };
        return Ok((parity * j, parity * y));
    }
    // J_{−ν} = cos(νπ) J_ν − sin(νπ) Y_ν, Y_{−ν} = sin(νπ) J_ν + cos(νπ) Y_ν.
    let (s, c) = (sin_pi(-nu), cos_pi(-nu));
    Ok((c * j - s * y, s * j + c * y))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(got: f64, want: f64, tol: f64) {
        assert!(
            (got - want).abs() <= tol * want.abs(),
            "{got:e} != {want:e} (relative error {:e})",
            ((got - want) / want).abs()
        );
    }

    #[test]
    fn sin_pi_keeps_relative_accuracy_at_the_zeros() {
        assert_eq!([sin_pi(-3.0), sin_pi(0.0), sin_pi(1.0)], [0.0; 3]);
        assert_eq!([sin_pi(0.5), sin_pi(1.5), sin_pi(-0.5)], [1.0, -1.0, -1.0]);
        // Exactly representable distances d: sin(π(n + d)) = (−1)^n πd to O(d³).
        for (n, sign) in [
            (0.0, 1.0),
            (1.0, -1.0),
            (-1.0, -1.0),
            (-2.0, 1.0),
            (3.0, -1.0),
        ] {
            for d in [2.0_f64.powi(-30), -(2.0_f64.powi(-30)), 2.0_f64.powi(-48)] {
                close(sin_pi(n + d), sign * PI * d, 1e-15);
            }
        }
        close(sin_pi(-1e-20), -1e-20 * PI, 1e-15);
    }

    /// mpmath 1.3.0 `besselj`/`bessely` at 50 digits, rounded to f64.
    #[test]
    fn matches_mpmath_across_methods() {
        let cases = [
            // (ν, x, J, Y): Temme (x < 2), Steed (x ≥ 2), Hankel (x > 25, ν² < x),
            // reflection for ν < 0, deep recurrences and a tiny argument.
            (0.0, 0.5, 0.9384698072408129, -0.44451873350670656),
            (0.3, 1.5, 0.630957767978797, 0.1257309185329463),
            (2.5, 0.1, 0.0001680887190033413, -758.2044715283743),
            (0.7, 7.3, 0.1947043074555782, -0.2224641708104583),
            (12.25, 10.0, 0.05265247375444663, -0.8878795376292906),
            (1.0, 40.0, 0.126038318037585, -0.005793505821549633),
            (45.0, 30.0, 3.915769889672734e-06, -2425.331087723906),
            (0.5, 10000.0, -0.0024384500245313917, 0.007597100678194346),
            (-0.3, 1.5, 0.2691492210257873, 0.584358336698584),
            (-2.5, 7.3, -0.04340089982547954, -0.3008494315874998),
            (-3.0, 4.0, -0.43017147387562193, 0.182022115953485),
            (100.5, 3.0, 5.198959395532454e-142, -6.094824970964555e+138),
            (0.0, 1e-300, 1.0, -439.8351636227653),
        ];
        for (nu, x, j, y) in cases {
            let (gj, gy) = bessel_jy(nu, x).unwrap();
            close(gj, j, 2e-13);
            close(gy, y, 2e-13);
        }
    }
}
