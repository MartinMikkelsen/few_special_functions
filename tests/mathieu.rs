//! Identities of the periodic Mathieu functions. Accuracy against mpmath is
//! checked in `mpmath_reference.rs`.

use few_special_functions::mathieu::{
    MathieuFunction, Parity, mathieu_a, mathieu_b, mathieu_ce, mathieu_ce_derivative, mathieu_se,
};
use std::f64::consts::{FRAC_PI_2, PI};
use std::num::NonZeroU32;

fn nz(m: u32) -> NonZeroU32 {
    NonZeroU32::new(m).unwrap()
}

fn close(got: f64, want: f64, atol: f64) {
    assert!((got - want).abs() <= atol, "got {got:e}, want {want:e}");
}

#[test]
fn small_q_expansions() {
    // DLMF 28.6.1, 28.6.2, 28.6.4.
    let q: f64 = 1e-3;
    close(
        mathieu_a(0, q),
        -q * q / 2.0 + 7.0 * q.powi(4) / 128.0,
        1e-16,
    );
    close(
        mathieu_a(1, q),
        1.0 + q - q * q / 8.0 - q.powi(3) / 64.0,
        1e-14,
    );
    close(
        mathieu_b(nz(1), q),
        1.0 - q - q * q / 8.0 + q.powi(3) / 64.0,
        1e-14,
    );
    close(mathieu_b(nz(2), q), 4.0 - q * q / 12.0, 1e-14);
    for m in 0..6 {
        assert_eq!(mathieu_a(m, 0.0), f64::from(m * m));
    }
}

#[test]
fn negative_q_relations() {
    // DLMF 28.2.34–28.2.37 and 28.2.26.
    for q in [0.4, 7.0, 120.0] {
        for n in 0..4u32 {
            let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
            close(
                mathieu_a(2 * n + 1, -q),
                mathieu_b(nz(2 * n + 1), q),
                1e-12 * q.max(1.0),
            );
            close(
                mathieu_a(2 * n, -q),
                mathieu_a(2 * n, q),
                1e-12 * q.max(1.0),
            );
            for x in [0.2, 1.0, 2.6] {
                let y = FRAC_PI_2 - x;
                close(
                    mathieu_ce(2 * n, -q, x),
                    sign * mathieu_ce(2 * n, q, y),
                    1e-13,
                );
                close(
                    mathieu_ce(2 * n + 1, -q, x),
                    sign * mathieu_se(nz(2 * n + 1), q, y),
                    1e-13,
                );
                close(
                    mathieu_se(nz(2 * n + 1), -q, x),
                    sign * mathieu_ce(2 * n + 1, q, y),
                    1e-13,
                );
                close(
                    mathieu_se(nz(2 * n + 2), -q, x),
                    sign * mathieu_se(nz(2 * n + 2), q, y),
                    1e-13,
                );
            }
        }
    }
}

#[test]
fn characteristic_values_interlace() {
    // DLMF 28.2.21: a_0 < b_1 < a_1 < b_2 < a_2 < … for q > 0.
    for q in [0.5, 10.0, 300.0] {
        let mut previous = mathieu_a(0, q);
        for m in 1..12 {
            let b = mathieu_b(nz(m), q);
            let a = mathieu_a(m, q);
            // The documented absolute accuracy of a few ε max(m², |q|).
            let slack = 8.0 * f64::EPSILON * q.max(f64::from(m * m));
            // a_m − b_m ~ q^m / (4^{m−1} ((m−1)!)²) for small q, and b_{m+1} − a_m
            // is exponentially small for large q: either can be below ε.
            assert!(
                previous <= b + slack && b <= a + slack && previous < a,
                "q = {q}, m = {m}: {previous} {b} {a}"
            );
            previous = a;
        }
    }
}

#[test]
fn normalization_and_signs() {
    // The trapezoidal rule with more points than twice the largest wavenumber
    // integrates the square of a trigonometric polynomial exactly.
    for q in [-80.0, -1.0, 0.3, 25.0, 900.0] {
        for m in 0..8 {
            for parity in [Parity::Even, Parity::Odd] {
                let Some(f) = MathieuFunction::new(parity, m, q) else {
                    assert!(parity == Parity::Odd && m == 0);
                    continue;
                };
                let kmax = f.coefficients().map(|(k, _)| k).max().unwrap();
                let points = 2 * kmax as usize + 8;
                let h = 2.0 * PI / points as f64;
                let integral: f64 = (0..points)
                    .map(|i| f.value(i as f64 * h).powi(2))
                    .sum::<f64>()
                    * h;
                close(integral, PI, 1e-12);
                let at_zero = match parity {
                    Parity::Even => f.value(0.0),
                    Parity::Odd => f.derivative(0.0),
                };
                // Resolved only where it is not exponentially small.
                if at_zero.abs() > 1e-10 {
                    assert!(at_zero > 0.0, "{parity:?} m={m} q={q}");
                }
            }
        }
    }
}

#[test]
fn periodicity_and_invalid_input() {
    let f = MathieuFunction::new(Parity::Even, 3, 4.0).unwrap();
    close(f.value(0.4 + 2.0 * PI), f.value(0.4), 1e-14);
    close(f.value(-0.4), f.value(0.4), 1e-14);
    close(
        mathieu_ce_derivative(3, 4.0, -0.4),
        -mathieu_ce_derivative(3, 4.0, 0.4),
        1e-14,
    );
    assert!(MathieuFunction::new(Parity::Odd, 0, 1.0).is_none());
    assert!(MathieuFunction::new(Parity::Even, 1, f64::NAN).is_none());
    assert!(mathieu_a(2, f64::INFINITY).is_nan());
    assert!(mathieu_ce(2, 1.0, f64::NAN).is_nan());
    assert!(mathieu_ce(2, 1.0, f64::INFINITY).is_nan());
}
