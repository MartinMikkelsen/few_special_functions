//! Mathieu functions `ce_m(x, q)`, `se_m(x, q)`, their derivatives, and the
//! characteristic values `a_m(q)`, `b_m(q)`, for real `q` and `x`.
//!
//! Written for this crate; no code was ported. The periodic solutions of
//! Mathieu's equation `w'' + (a − 2q cos 2x) w = 0` are Fourier series
//! (DLMF 28.4.1–28.4.4)
//!
//! ```text
//! ce_{2n}   = Σ A_{2r} cos 2rx        se_{2n+1} = Σ B_{2r+1} sin (2r+1)x
//! ce_{2n+1} = Σ A_{2r+1} cos (2r+1)x  se_{2n+2} = Σ B_{2r+2} sin (2r+2)x
//! ```
//!
//! whose coefficients satisfy three-term recurrences (DLMF 28.4.5–28.4.8).
//! Each family is a symmetric tridiagonal eigenproblem (for `ce_{2n}` after
//! scaling `A_0` by `√2`) with diagonal `k²` and off-diagonal `q`:
//!
//! - the characteristic value is the `n`-th smallest eigenvalue of the
//!   truncated matrix, located by Sturm-sequence bisection and refined by a
//!   Rayleigh quotient;
//! - the coefficients are its eigenvector, from inverse iteration;
//! - the matrix has `n + 30 + ⌈4√|q|⌉` rows, beyond which the coefficients
//!   decay faster than `(|q|/4r²)^r` and are below `ε` of the largest.
//!
//! # Normalization
//!
//! As in DLMF 28.2(vi) and SciPy: `∫₀^{2π} ce_m² dx = ∫₀^{2π} se_m² dx = π`,
//! with `ce_m(0, q) > 0` and `se_m'(0, q) > 0`. Where those values are
//! exponentially small (large `q`), the sign is fixed by the equivalent
//! conditions at `x = π/2` that follow from continuity in `q`:
//! `(−1)^n ce_{2n}(π/2) > 0`, `(−1)^{n+1} ce_{2n+1}'(π/2) > 0`,
//! `(−1)^n se_{2n+1}(π/2) > 0`, `(−1)^{n+1} se_{2n+2}'(π/2) > 0`.
//!
//! SciPy's `mathieu_cem` and `mathieu_sem` take `x` in degrees and return the
//! derivative with respect to radians; these functions take radians.
//!
//! # Accuracy
//!
//! The characteristic values have an absolute error of a few `ε max(m², |q|)`,
//! so their relative error grows near the values of `q` where they cross
//! zero. The functions have an absolute error of a few `ε` (their largest
//! value is of order one, growing like `|q|^{1/4}`).
//!
//! ```
//! use few_special_functions::mathieu::{mathieu_a, mathieu_ce};
//!
//! // q = 0: a_m = m², ce_0 = 1/√2, ce_m = cos mx.
//! assert_eq!(mathieu_a(3, 0.0), 9.0);
//! assert!((mathieu_ce(0, 0.0, 1.0) - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-15);
//! assert!((mathieu_ce(2, 0.0, 0.4) - 0.8_f64.cos()).abs() < 1e-15);
//! ```

use std::f64::consts::FRAC_PI_2;
use std::num::NonZeroU32;

/// Which family of periodic Mathieu functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parity {
    /// Even solutions `ce_m`, characteristic values `a_m`, `m ≥ 0`.
    Even,
    /// Odd solutions `se_m`, characteristic values `b_m`, `m ≥ 1`.
    Odd,
}

/// One periodic Mathieu function: its characteristic value and Fourier
/// coefficients, computed once and evaluated at any number of points.
///
/// # Examples
///
/// ```
/// use few_special_functions::mathieu::{MathieuFunction, Parity};
///
/// let ce = MathieuFunction::new(Parity::Even, 2, 5.0).unwrap();
/// // Mathieu's equation w'' + (a − 2q cos 2x) w = 0, checked by differences.
/// let (x, h) = (0.7_f64, 1e-4);
/// let second = (ce.derivative(x + h) - ce.derivative(x - h)) / (2.0 * h);
/// let residual = second + (ce.characteristic_value() - 10.0 * (2.0 * x).cos()) * ce.value(x);
/// assert!(residual.abs() < 1e-6);
/// ```
#[derive(Clone, Debug)]
pub struct MathieuFunction {
    parity: Parity,
    order: u32,
    q: f64,
    characteristic_value: f64,
    wavenumbers: Vec<f64>,
    coefficients: Vec<f64>,
}

impl MathieuFunction {
    /// `ce_m(·, q)` for [`Parity::Even`], `se_m(·, q)` for [`Parity::Odd`].
    ///
    /// `None` for `se_0`, which does not exist, and for non-finite `q`.
    pub fn new(parity: Parity, order: u32, q: f64) -> Option<Self> {
        if !q.is_finite() || (parity == Parity::Odd && order == 0) {
            return None;
        }
        let m = order as usize;
        let odd_order = m % 2 == 1;
        // Wavenumber of the first coefficient and position of the eigenvalue.
        let (first, index) = match parity {
            Parity::Even => (m % 2, m / 2),
            Parity::Odd => (if odd_order { 1 } else { 2 }, (m - 1) / 2),
        };
        let size = index + 30 + (4.0 * q.abs().sqrt()).ceil() as usize;
        let wavenumbers: Vec<f64> = (0..size).map(|i| (2 * i + first) as f64).collect();
        let mut diagonal: Vec<f64> = wavenumbers.iter().map(|k| k * k).collect();
        let mut off = vec![q; size - 1];
        if odd_order {
            // DLMF 28.4.6/28.4.7: (a − 1 ∓ q) for the first row.
            diagonal[0] += if parity == Parity::Even { q } else { -q };
        }
        let even_zero = parity == Parity::Even && !odd_order;
        if even_zero {
            off[0] *= std::f64::consts::SQRT_2;
        }
        let (characteristic_value, mut coefficients) = if q == 0.0 {
            // Diagonal: a = m², ce_m = cos mx, se_m = sin mx (ce_0 = 1/√2).
            let mut unit = vec![0.0; size];
            unit[index] = 1.0;
            (diagonal[index], unit)
        } else {
            let tridiagonal = Tridiagonal { diagonal, off };
            tridiagonal.eigenpair(tridiagonal.eigenvalue(index, q))
        };
        if even_zero {
            coefficients[0] *= std::f64::consts::FRAC_1_SQRT_2;
        }
        let mut function = Self {
            parity,
            order,
            q,
            characteristic_value,
            wavenumbers,
            coefficients,
        };
        if function.sign_reference() < 0.0 {
            function.coefficients.iter_mut().for_each(|c| *c = -*c);
        }
        Some(function)
    }

    /// A quantity that is positive under the normalization convention: the
    /// condition at `0` or the one at `π/2`, whichever is larger.
    fn sign_reference(&self) -> f64 {
        let n = (self.order / 2) as i32;
        let (at_zero, at_half_pi) = match (self.parity, self.order % 2) {
            (Parity::Even, 0) => (self.value(0.0), alternate(n) * self.value(FRAC_PI_2)),
            (Parity::Even, _) => (
                self.value(0.0),
                alternate(n + 1) * self.derivative(FRAC_PI_2),
            ),
            (Parity::Odd, 1) => (self.derivative(0.0), alternate(n) * self.value(FRAC_PI_2)),
            // m = 2n' + 2 with n' = n − 1.
            (Parity::Odd, _) => (
                self.derivative(0.0),
                alternate(n) * self.derivative(FRAC_PI_2),
            ),
        };
        if at_zero.abs() >= at_half_pi.abs() {
            at_zero
        } else {
            at_half_pi
        }
    }

    /// The characteristic value `a_m(q)` or `b_m(q)`.
    pub fn characteristic_value(&self) -> f64 {
        self.characteristic_value
    }

    /// The parity given to [`MathieuFunction::new`].
    pub fn parity(&self) -> Parity {
        self.parity
    }

    /// The order `m`.
    pub fn order(&self) -> u32 {
        self.order
    }

    /// The parameter `q`.
    pub fn q(&self) -> f64 {
        self.q
    }

    /// The Fourier coefficients as `(k, c_k)`: `ce_m = Σ c_k cos kx` or
    /// `se_m = Σ c_k sin kx`, `k ≡ m (mod 2)`, truncated where they are
    /// below `ε` of the largest.
    pub fn coefficients(&self) -> impl Iterator<Item = (u32, f64)> + '_ {
        self.wavenumbers
            .iter()
            .zip(&self.coefficients)
            .map(|(&k, &c)| (k as u32, c))
    }

    /// `ce_m(x, q)` or `se_m(x, q)`.
    pub fn value(&self, x: f64) -> f64 {
        self.sum(x, |k, x| match self.parity {
            Parity::Even => (k * x).cos(),
            Parity::Odd => (k * x).sin(),
        })
    }

    /// The derivative with respect to `x`.
    pub fn derivative(&self, x: f64) -> f64 {
        self.sum(x, |k, x| match self.parity {
            Parity::Even => -k * (k * x).sin(),
            Parity::Odd => k * (k * x).cos(),
        })
    }

    fn sum(&self, x: f64, basis: impl Fn(f64, f64) -> f64) -> f64 {
        if !x.is_finite() {
            return f64::NAN;
        }
        // The functions have period 2π: reduce so that k x stays accurate.
        let x = x.rem_euclid(std::f64::consts::TAU);
        // Smallest terms first.
        self.wavenumbers
            .iter()
            .zip(&self.coefficients)
            .rev()
            .map(|(&k, &c)| c * basis(k, x))
            .sum()
    }
}

fn alternate(n: i32) -> f64 {
    if n % 2 == 0 { 1.0 } else { -1.0 }
}

/// A real symmetric tridiagonal matrix.
struct Tridiagonal {
    diagonal: Vec<f64>,
    off: Vec<f64>,
}

impl Tridiagonal {
    /// Number of eigenvalues below `x`, by the Sturm sequence of the `LDLᵀ`
    /// pivots of `T − xI`.
    fn count_below(&self, x: f64, size: usize) -> usize {
        let tiny = f64::MIN_POSITIVE / f64::EPSILON;
        let mut count = 0;
        let mut pivot = 1.0;
        for (i, &d) in self.diagonal[..size].iter().enumerate() {
            let e2 = if i == 0 { 0.0 } else { self.off[i - 1].powi(2) };
            pivot = d - x - e2 / pivot;
            if pivot.abs() < tiny {
                pivot = -tiny;
            }
            if pivot < 0.0 {
                count += 1;
            }
        }
        count
    }

    /// The `index`-th smallest eigenvalue (from 0), using a leading principal
    /// submatrix to narrow the Gershgorin interval when possible.
    fn eigenvalue(&self, index: usize, q: f64) -> f64 {
        let n = self.diagonal.len();
        let radius = |i: usize| {
            let left = if i > 0 { self.off[i - 1].abs() } else { 0.0 };
            let right = if i + 1 < n { self.off[i].abs() } else { 0.0 };
            left + right
        };
        let mut lo = (0..n)
            .map(|i| self.diagonal[i] - radius(i))
            .fold(f64::INFINITY, f64::min);
        let mut hi = (0..n)
            .map(|i| self.diagonal[i] + radius(i))
            .fold(f64::NEG_INFINITY, f64::max);
        // For low orders, the Fourier coefficients from the tail contribute
        // little to the eigenvalue. Keep extra rows as |q| grows and use the
        // prefix only when it is substantially smaller than the full matrix.
        let prefix = index + 10 + (2.0 * q.abs().sqrt()).ceil() as usize;
        if prefix <= n / 2 {
            let estimate = self.bisect(index, prefix, lo, hi);
            let margin = 16.0 * f64::EPSILON * estimate.abs();
            let lower = (estimate - margin).next_down();
            let upper = (estimate + margin).next_up();
            // The prefix supplies a guess. Both endpoints must bracket the
            // requested eigenvalue according to the full Sturm sequence.
            if self.count_below(lower, n) <= index && self.count_below(upper, n) > index {
                lo = lower;
                hi = upper;
            }
        }
        self.bisect(index, n, lo, hi)
    }

    fn bisect(&self, index: usize, size: usize, mut lo: f64, mut hi: f64) -> f64 {
        loop {
            let mid = 0.5 * (lo + hi);
            if mid <= lo || mid >= hi {
                return mid;
            }
            if self.count_below(mid, size) > index {
                hi = mid;
            } else {
                lo = mid;
            }
        }
    }

    fn multiply(&self, v: &[f64]) -> Vec<f64> {
        let n = v.len();
        (0..n)
            .map(|i| {
                let mut s = self.diagonal[i] * v[i];
                if i > 0 {
                    s += self.off[i - 1] * v[i - 1];
                }
                if i + 1 < n {
                    s += self.off[i] * v[i + 1];
                }
                s
            })
            .collect()
    }

    /// Solves `(T − σI) y = b` by Gaussian elimination with partial pivoting;
    /// a zero pivot is replaced by `ε` times the matrix scale, as inverse
    /// iteration only needs the direction of `y`.
    fn shifted_solve(&self, sigma: f64, b: &[f64]) -> Vec<f64> {
        let n = b.len();
        let scale = self
            .diagonal
            .iter()
            .map(|d| (d - sigma).abs())
            .chain(self.off.iter().map(|e| e.abs()))
            .fold(0.0, f64::max)
            .max(f64::MIN_POSITIVE);
        let guard = |p: f64| {
            if p.abs() < f64::EPSILON * scale {
                f64::EPSILON * scale
            } else {
                p
            }
        };
        // Row i holds (sub, diag, sup, sup2) after pivoting.
        let mut diag: Vec<f64> = self.diagonal.iter().map(|d| d - sigma).collect();
        let mut sup: Vec<f64> = self.off.clone();
        sup.push(0.0);
        let mut sup2 = vec![0.0; n];
        let mut rhs = b.to_vec();
        let sub = &self.off;
        for i in 0..n - 1 {
            let below = sub[i];
            if below.abs() > diag[i].abs() {
                // Swap rows i and i+1.
                let (d1, s1, r1) = (diag[i], sup[i], rhs[i]);
                diag[i] = below;
                sup[i] = diag[i + 1];
                sup2[i] = sup[i + 1];
                rhs[i] = rhs[i + 1];
                let factor = d1 / below;
                diag[i + 1] = s1 - factor * sup[i];
                sup[i + 1] = -factor * sup2[i];
                rhs[i + 1] = r1 - factor * rhs[i];
            } else {
                let pivot = guard(diag[i]);
                diag[i] = pivot;
                let factor = below / pivot;
                diag[i + 1] -= factor * sup[i];
                rhs[i + 1] -= factor * rhs[i];
            }
        }
        let mut y = vec![0.0; n];
        for i in (0..n).rev() {
            let mut s = rhs[i];
            if i + 1 < n {
                s -= sup[i] * y[i + 1];
            }
            if i + 2 < n {
                s -= sup2[i] * y[i + 2];
            }
            y[i] = s / guard(diag[i]);
        }
        y
    }

    /// Eigenvector for the eigenvalue near `estimate` by inverse iteration,
    /// and the Rayleigh quotient as the refined eigenvalue.
    fn eigenpair(&self, estimate: f64) -> (f64, Vec<f64>) {
        let n = self.diagonal.len();
        let normalize = |v: &mut Vec<f64>| {
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            v.iter_mut().for_each(|x| *x /= norm);
        };
        let mut v = vec![1.0; n];
        normalize(&mut v);
        let mut lambda = estimate;
        for _ in 0..3 {
            v = self.shifted_solve(lambda, &v);
            normalize(&mut v);
        }
        let tv = self.multiply(&v);
        let rayleigh: f64 = v.iter().zip(&tv).map(|(a, b)| a * b).sum();
        // Keep the bisection value if the quotient is not closer (it can only
        // move by rounding once the vector has converged).
        if (rayleigh - estimate).abs() <= 1e3 * f64::EPSILON * estimate.abs().max(1.0) {
            lambda = rayleigh;
        }
        v = self.shifted_solve(lambda, &v);
        normalize(&mut v);
        (lambda, v)
    }
}

/// Characteristic value `a_m(q)` of the even Mathieu functions.
///
/// NaN for non-finite `q`.
///
/// # Examples
///
/// ```
/// use few_special_functions::mathieu::mathieu_a;
///
/// // a_0(q) = −q²/2 + 7q⁴/128 − … (DLMF 28.6.1).
/// let q: f64 = 0.01;
/// assert!((mathieu_a(0, q) - (-q * q / 2.0 + 7.0 * q.powi(4) / 128.0)).abs() < 1e-12);
/// ```
pub fn mathieu_a(m: u32, q: f64) -> f64 {
    MathieuFunction::new(Parity::Even, m, q).map_or(f64::NAN, |f| f.characteristic_value)
}

/// Characteristic value `b_m(q)` of the odd Mathieu functions.
///
/// NaN for non-finite `q`.
///
/// # Examples
///
/// ```
/// use few_special_functions::mathieu::{mathieu_a, mathieu_b};
/// use std::num::NonZeroU32;
///
/// // b_{2n+1}(q) = a_{2n+1}(−q) (DLMF 28.2.26).
/// let three = NonZeroU32::new(3).unwrap();
/// assert!((mathieu_b(three, 2.5) - mathieu_a(3, -2.5)).abs() < 1e-13);
/// ```
pub fn mathieu_b(m: NonZeroU32, q: f64) -> f64 {
    MathieuFunction::new(Parity::Odd, m.get(), q).map_or(f64::NAN, |f| f.characteristic_value)
}

/// Even periodic Mathieu function `ce_m(x, q)`.
///
/// For several `x` at the same `m` and `q`, build a [`MathieuFunction`] once.
///
/// # Examples
///
/// ```
/// use few_special_functions::mathieu::mathieu_ce;
///
/// assert!((mathieu_ce(1, 0.0, 0.3) - 0.3_f64.cos()).abs() < 1e-15);
/// ```
pub fn mathieu_ce(m: u32, q: f64, x: f64) -> f64 {
    MathieuFunction::new(Parity::Even, m, q).map_or(f64::NAN, |f| f.value(x))
}

/// Derivative `ce_m'(x, q)` with respect to `x`.
///
/// # Examples
///
/// ```
/// use few_special_functions::mathieu::mathieu_ce_derivative;
///
/// assert!((mathieu_ce_derivative(1, 0.0, 0.3) + 0.3_f64.sin()).abs() < 1e-15);
/// ```
pub fn mathieu_ce_derivative(m: u32, q: f64, x: f64) -> f64 {
    MathieuFunction::new(Parity::Even, m, q).map_or(f64::NAN, |f| f.derivative(x))
}

/// Odd periodic Mathieu function `se_m(x, q)`.
///
/// # Examples
///
/// ```
/// use few_special_functions::mathieu::mathieu_se;
/// use std::num::NonZeroU32;
///
/// let two = NonZeroU32::new(2).unwrap();
/// assert!((mathieu_se(two, 0.0, 0.3) - 0.6_f64.sin()).abs() < 1e-15);
/// ```
pub fn mathieu_se(m: NonZeroU32, q: f64, x: f64) -> f64 {
    MathieuFunction::new(Parity::Odd, m.get(), q).map_or(f64::NAN, |f| f.value(x))
}

/// Derivative `se_m'(x, q)` with respect to `x`.
///
/// # Examples
///
/// ```
/// use few_special_functions::mathieu::mathieu_se_derivative;
/// use std::num::NonZeroU32;
///
/// let one = NonZeroU32::MIN;
/// assert!((mathieu_se_derivative(one, 0.0, 0.3) - 0.3_f64.cos()).abs() < 1e-15);
/// ```
pub fn mathieu_se_derivative(m: NonZeroU32, q: f64, x: f64) -> f64 {
    MathieuFunction::new(Parity::Odd, m.get(), q).map_or(f64::NAN, |f| f.derivative(x))
}
