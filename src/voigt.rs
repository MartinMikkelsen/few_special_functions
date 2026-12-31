//! The real Voigt function K(x, y).
//!
//! For `y > 0.5` and `|x + iy| < 100`, the Fourier-expansion method in:
//! S. M. Abrarov, B. M. Quine, and R. K. Jagpal, "Rapidly convergent series
//! for high-accuracy calculation of the Voigt function," *Journal of
//! Quantitative Spectroscopy & Radiative Transfer* **111**, 372-375 (2010).
//! <https://doi.org/10.1016/j.jqsrt.2009.09.005>
//! That part is ported from `src/Voigt.jl` of FewSpecialFunctions.jl
//! (<https://github.com/MartinMikkelsen/FewSpecialFunctions.jl>, MIT license),
//! commit 7e4cc5c300548b6327daceb4d858c5a4c28651fb.
//!
//! For `0 < y <= 0.5` and `|x + iy| < 100`, the trapezoidal rule on a contour shifted below the
//! real axis, written from the defining integral (DLMF section 7.19) and the
//! residue theorem. For `y > 0` and `|x + iy| >= 100`, the asymptotic
//! expansion of the Faddeeva function (DLMF section 7.12).

use num_complex::Complex;
use std::f64::consts::PI;

/// Upper limit t_M of the Fourier expansion interval.
const VOIGT_T_M: f64 = 12.0;

/// Fourier coefficients a₀ … a₂₃ of the expansion (Abrarov et al., 2010).
const VOIGT_FOURIER_COEFFICIENTS: [f64; 24] = [
    0.2954089751509193,
    0.27584023329217705,
    0.22457395522461585,
    0.1594149382739117,
    0.0986657664154542,
    0.053244140787639394,
    0.02505215000539365,
    0.01027746567053954,
    0.00367616433284485,
    0.001146493641242233,
    0.0003117570150461973,
    7.391433429603023e-5,
    1.527949342800837e-5,
    2.753956608221068e-6,
    4.327858781901254e-7,
    5.9300304087459056e-8,
    7.0844903077482305e-9,
    7.379520635816759e-10,
    6.70217160600201e-11,
    5.307265163470824e-12,
    3.664324113467629e-13,
    2.205894944941035e-14,
    1.1578268626285645e-15,
    5.2987114294673457e-17,
];

/// Real part of the elementary Fourier integral with phase q·t_M.
fn voigt_integral(y: f64, q: f64, cos_qtm: f64, sin_qtm: f64, damping: f64) -> f64 {
    // The Fourier region has y > 0.5 and hypot(x, y) < 100. The
    // denominator stays away from zero and all terms fit without scaling.
    (y - damping * (y * cos_qtm - q * sin_qtm)) / (y * y + q * q)
}

/// Fourier-series evaluation of K(x, y), following Abrarov, Quine & Jagpal.
fn voigt_fourier(x: f64, y: f64) -> f64 {
    let tm = VOIGT_T_M;
    let damping = (-y * tm).exp();
    let (sin_xtm, cos_xtm) = (x * tm).sin_cos();
    let mut k =
        VOIGT_FOURIER_COEFFICIENTS[0] * voigt_integral(y, x, cos_xtm, sin_xtm, damping) / 2.0;

    for (n, &coeff) in VOIGT_FOURIER_COEFFICIENTS.iter().enumerate().skip(1) {
        let npi = n as f64 * PI / tm;
        // Both shifted phases have the same sine and cosine.
        let sign = if n.is_multiple_of(2) { 1.0 } else { -1.0 };
        let sin = sign * sin_xtm;
        let cos = sign * cos_xtm;
        k += coeff
            * (voigt_integral(y, x + npi, cos, sin, damping)
                + voigt_integral(y, x - npi, cos, sin, damping))
            / 2.0;
    }

    k / PI.sqrt()
}

/// K(x, y) for `y <= SHIFTED_CONTOUR_MAX_Y`, from the defining integral with
/// its contour moved down to `Im t = -(y + POLE_CLEARANCE)`.
///
/// The move crosses the pole of `1/((x - t)² + y²)` at `t = x - iy`, whose
/// residue contributes `exp(y² - x²) cos(2xy)` exactly. The remaining integrand,
/// `(y/π) exp(-t²) / ((t - x)² + y²)` on the shifted line, carries the factor
/// `y` explicitly, so it stays proportional to its share of K however small `y`
/// is; this is what keeps the far wing accurate, where K is far smaller than
/// `|w(x + iy)|`. It is analytic in a strip of half-width `POLE_CLEARANCE`
/// about the line, so the trapezoidal rule converges geometrically in the
/// step, and it exceeds its integral by at most `exp((y + POLE_CLEARANCE)²)`,
/// which bounds the rounding error.
fn voigt_shifted_contour(x: f64, y: f64) -> f64 {
    let x = x.abs();
    let residue = (y * y - x * x).exp() * (2.0 * x * y).cos();
    let shift = y + POLE_CLEARANCE;
    let pole_product = POLE_CLEARANCE * (2.0 * y + POLE_CLEARANCE);
    let phase_step = 2.0 * shift * CONTOUR_STEP;

    // At t = s - i·shift, the denominator is a - ib with
    // a = (s - x)^2 - c(c + 2y) and b = 2(s - x)·shift, c = POLE_CLEARANCE.
    // The real part after division is (a cos(2s·shift) - b sin(2s·shift))/(a²+b²).
    let term = |distance: f64, sin: f64, cos: f64| {
        let a = distance * distance - pole_product;
        let b = 2.0 * distance * shift;
        (a * cos - b * sin) / (a * a + b * b)
    };
    let mut sum = term(-x, 0.0, 1.0);
    for (k, &weight) in CONTOUR_WEIGHTS.iter().enumerate().skip(1) {
        let s = k as f64 * CONTOUR_STEP;
        let (sin, cos) = (k as f64 * phase_step).sin_cos();
        sum += weight * (term(s - x, sin, cos) + term(-s - x, -sin, cos));
    }
    residue + y / PI * CONTOUR_STEP * (shift * shift).exp() * sum
}

/// Discretization error is about exp(-2π·POLE_CLEARANCE/CONTOUR_STEP).
const CONTOUR_STEP: f64 = 0.1;

/// exp(-(k/10)^2), rounded from 60 decimal digits; beyond k = 80 the
/// shifted Gaussian is below 1e-26.
const CONTOUR_WEIGHTS: [f64; 81] = [
    1.0,
    0.9900498337491681,
    0.9607894391523232,
    0.9139311852712282,
    0.8521437889662113,
    0.7788007830714049,
    0.697676326071031,
    0.6126263941844161,
    0.5272924240430485,
    0.44485806622294116,
    0.36787944117144233,
    0.2981972794298874,
    0.23692775868212176,
    0.18451952399298926,
    0.140858420921045,
    0.10539922456186433,
    0.07730474044329974,
    0.055576212611483065,
    0.03916389509898707,
    0.027051846866350412,
    0.01831563888873418,
    0.012155178329914937,
    0.00790705405159344,
    0.005041760259690979,
    0.0031511115984444405,
    0.0019304541362277093,
    0.0011592291739045912,
    0.0006823280527563766,
    0.00039366904065507824,
    0.00022262985691888902,
    0.00012340980408667956,
    6.705482430281109e-05,
    3.571284964163522e-05,
    1.864374233151683e-05,
    9.540162873079234e-06,
    4.785117392129009e-06,
    2.352575200009773e-06,
    1.1337271387479657e-06,
    5.355347802793107e-07,
    2.47959601804503e-07,
    1.1253517471925912e-07,
    5.006218020767042e-08,
    2.182957795125479e-08,
    9.33028757450499e-09,
    3.9089384342648615e-09,
    1.6052280551856116e-09,
    6.461431773106109e-10,
    2.549381880391969e-10,
    9.859505575991508e-11,
    3.737571327944262e-11,
    1.3887943864964021e-11,
    5.058252742843793e-12,
    1.8058314375132157e-12,
    6.319285885175367e-13,
    2.167568882618962e-13,
    7.287724095819692e-14,
    2.4017347816209595e-14,
    7.75840207569607e-15,
    2.4565953687921445e-15,
    7.62445990538974e-16,
    2.3195228302435696e-16,
    6.916753975541449e-17,
    2.021715848695342e-17,
    5.792312885394858e-18,
    1.6266646214532443e-18,
    4.4777324417183015e-19,
    1.2081820198999735e-19,
    3.1953667177483444e-20,
    8.283677007682876e-21,
    2.1049399783397345e-21,
    5.242885663363464e-22,
    1.280015319051642e-22,
    3.06319086457744e-23,
    7.185335635902192e-24,
    1.6520917823142685e-24,
    3.7233631217505106e-25,
    8.225280651606668e-26,
    1.7810666347570912e-26,
    3.780277844776085e-27,
    7.864685935766448e-28,
    1.603810890548638e-28,
];

/// Distance between the shifted contour of [`voigt_shifted_contour`] and the
/// pole it passes.
const POLE_CLEARANCE: f64 = 0.9;

/// Largest `y` handled by [`voigt_shifted_contour`]; the growth of
/// `exp((y + POLE_CLEARANCE)²)` makes the Fourier expansion more accurate above
/// it.
const SHIFTED_CONTOUR_MAX_Y: f64 = 0.5;

/// K(x, y) for `|x + iy| >= ASYMPTOTIC_MIN_MODULUS` and `y > 0`, from
/// `w(z) ~ i/(√π z) Σ_k (2k-1)!! / (2z²)^k` (DLMF 7.12.1 with
/// `w(z) = erfc(-iz) exp(-z²)`).
///
/// The terms are formed in complex arithmetic from `1/z`, whose imaginary part
/// is proportional to `y`, so the real part of `w` is obtained without
/// cancellation. The exponentially small part of `w` that the series omits is
/// at most `exp(y² - x²)` near the real axis. In the asymptotic region it
/// underflows for `0 < y <= 0.5`, since then `|x|` is almost 100 or larger.
fn voigt_asymptotic(x: f64, y: f64) -> f64 {
    // 1/z, scaled so that |z|² cannot overflow.
    let scale = x.abs().max(y);
    let inverse = Complex::new(x / scale, y / scale).inv() / scale;
    let ratio = 0.5 * inverse * inverse;
    let mut term = Complex::new(1.0, 0.0);
    let mut sum = term;
    let mut k = 1.0_f64;
    loop {
        term *= (2.0 * k - 1.0) * ratio;
        sum += term;
        if term.norm() <= 0.25 * f64::EPSILON * sum.norm() {
            break;
        }
        k += 1.0;
    }
    // Re(i u S) = -Im(u S).
    -(inverse * sum).im / PI.sqrt()
}

/// `|z|` above which [`voigt_asymptotic`] converges to rounding within a few
/// terms; each term is smaller than the previous by about `k/|z|²`.
const ASYMPTOTIC_MIN_MODULUS: f64 = 100.0;

/// The real Voigt function
///
/// ```text
///           y   ∞      e^{-t²}
/// K(x, y) = ─  ∫    ───────────── dt ,   y ≥ 0.
///           π  -∞   (x - t)² + y²
/// ```
///
/// For `y == 0`, `K(x, 0) = exp(-x²)`. For `y > 0` and `|x + iy| >= 100`,
/// the asymptotic expansion of `w(x + iy)` is used. Below that radius, the
/// contour rule includes the residue of the pole for `0 < y <= 0.5`, and the
/// Fourier expansion of Abrarov, Quine, and Jagpal is used for larger `y`.
/// # Accuracy
///
/// Measured against mpmath (see the crate README): relative error below
/// 2e-15.
///
/// Returns NaN for `y < 0`. The Fourier sum and the contour rule have a fixed
/// number of terms, and the asymptotic series is used only for `|z| >= 100`,
/// where its `k`-th term is smaller than the previous by `(2k − 1)/(2|z|²)`;
/// no method can fail to converge, so there is no `*_checked` form.
///
/// # Examples
///
/// ```
/// use few_special_functions::voigt::voigt;
///
/// assert_eq!(voigt(0.0, 0.0), 1.0);
/// assert_eq!(voigt(2.0, 0.0), (-4.0_f64).exp());
/// // K is even in x.
/// assert_eq!(voigt(2.0, 0.5), voigt(-2.0, 0.5));
/// ```
pub fn voigt(x: f64, y: f64) -> f64 {
    if y < 0.0 {
        return f64::NAN;
    }
    if y == 0.0 {
        return (-x * x).exp();
    }
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() || y.is_infinite() {
        return 0.0;
    }
    if x.hypot(y) >= ASYMPTOTIC_MIN_MODULUS {
        voigt_asymptotic(x, y)
    } else if y <= SHIFTED_CONTOUR_MAX_Y {
        voigt_shifted_contour(x, y)
    } else {
        voigt_fourier(x, y)
    }
}
