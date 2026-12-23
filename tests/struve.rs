//! Closed forms, symmetries and boundary values of the Struve functions.
//! Accuracy over the domain is checked in `mpmath_reference.rs`.

use few_special_functions::struve::{struve_h, struve_h_checked, struve_l};
use std::f64::consts::PI;

fn close(got: f64, want: f64, rtol: f64) {
    let err = (got - want).abs() / want.abs();
    assert!(err <= rtol, "got {got:e}, want {want:e}, error {err:e}");
}

#[test]
fn half_integer_closed_forms() {
    // DLMF 11.4.5, 11.4.7.
    for x in [0.01, 0.7, 3.0, 12.0, 45.0] {
        let s = (2.0 / (PI * x)).sqrt();
        close(struve_h(0.5, x), s * 2.0 * (0.5 * x).sin().powi(2), 1e-14);
        close(struve_h(-0.5, x), s * x.sin(), 1e-14);
        close(struve_l(0.5, x), s * 2.0 * (0.5 * x).sinh().powi(2), 1e-14);
        close(struve_l(-0.5, x), s * x.sinh(), 1e-14);
    }
}

#[test]
fn recurrence_in_the_order() {
    // DLMF 11.4.23: H_{ν−1} + H_{ν+1} = (2ν/x) H_ν + (x/2)^ν / (√π Γ(ν+3/2)).
    // At ν = 1.5: Γ(3) = 2.
    for x in [0.5, 4.0, 33.0, 80.0] {
        let lhs = struve_h(0.5, x) + struve_h(2.5, x);
        let rhs = 3.0 / x * struve_h(1.5, x) + (x / 2.0).powf(1.5) / (PI.sqrt() * 2.0);
        close(lhs, rhs, 1e-13);
    }
}

#[test]
fn boundary_values() {
    assert_eq!(struve_h(0.0, 0.0), 0.0);
    assert_eq!(struve_l(2.5, 0.0), 0.0);
    assert_eq!(struve_h(-1.0, 0.0), 2.0 / PI);
    assert!(struve_h(f64::NAN, 1.0).is_nan());
    assert!(struve_l(1.0, f64::NAN).is_nan());
    // Non-integer order is complex for x < 0.
    assert!(struve_h(0.5, -1.0).is_nan());
    // H_ν(∞): 0 for ν < 1, 2/π at ν = 1, ∞ above (DLMF 11.6.1).
    assert_eq!(struve_h(0.0, f64::INFINITY), 0.0);
    assert_eq!(struve_h(1.0, f64::INFINITY), 2.0 / PI);
    assert_eq!(struve_h(2.0, f64::INFINITY), f64::INFINITY);
    assert_eq!(struve_l(0.0, f64::INFINITY), f64::INFINITY);
    assert!(struve_h_checked(3.0, 7.0).is_ok());
}

/// The limits for x → 0+ below ν = −1: the sign of the first series term, or 0
/// where the functions are Bessel functions of positive order (DLMF 11.4.3-4).
#[test]
fn limits_at_zero_for_negative_orders() {
    for f in [struve_h, struve_l] {
        assert_eq!(f(-1.25, 0.0), f64::INFINITY); // Γ(1/4) > 0
        assert_eq!(f(-2.0, 0.0), f64::NEG_INFINITY); // Γ(−1/2) < 0
        assert_eq!(f(-3.0, 0.0), f64::INFINITY); // Γ(−3/2) > 0
        assert_eq!(f(-10.0, 0.0), f64::NEG_INFINITY);
        for nu in [-1.5, -2.5, -100.5] {
            assert_eq!(f(nu, 0.0), 0.0);
        }
        // The function near 0 has the sign of the limit.
        for nu in [-1.25, -2.0, -3.0, -4.3, -10.0] {
            assert_eq!(f(nu, 0.0).signum(), f(nu, 1e-9).signum(), "{nu}");
        }
    }
}

/// L_{−(n+1/2)} = I_{n+1/2} and H_{−(n+1/2)} = (−1)^n J_{n+1/2} (DLMF 11.4.3-4), n = 1.
#[test]
fn negative_half_integer_orders_are_bessel_functions() {
    for x in [0.8, 6.0, 45.0, 300.0] {
        let s = (2.0 / (PI * x)).sqrt();
        close(struve_l(-1.5, x), s * (x.cosh() - x.sinh() / x), 1e-13);
        close(struve_h(-1.5, x), -s * (x.sin() / x - x.cos()), 1e-12);
    }
}

/// L_{ν−1} − L_{ν+1} = (2ν/x) L_ν + (x/2)^ν/(√π Γ(ν+3/2)) (DLMF 11.4.24), at a
/// pole of Γ: the last term vanishes. The orders use both routes of L.
#[test]
fn modified_recurrence_at_large_negative_order() {
    let nu = -200.5;
    for x in [100.0, 150.0, 260.0] {
        let lhs = struve_l(nu - 1.0, x) - struve_l(nu + 1.0, x);
        close(lhs, 2.0 * nu / x * struve_l(nu, x), 1e-12);
    }
}

/// Values beyond the range of f64 are infinite, not NaN, also far out.
#[test]
fn overflow_is_infinite() {
    assert_eq!(struve_h(10_000.0, 10_000.0), f64::INFINITY);
    assert_eq!(struve_h(-10_000.0, 630.0), f64::NEG_INFINITY);
    assert_eq!(struve_l(-10_000.0, 2_500.0), f64::NEG_INFINITY);
    for nu in [-300.7, -3.0, 0.0, 300.7] {
        assert_eq!(struve_l(nu, 1e6), f64::INFINITY);
        assert_eq!(struve_l(nu, 1e300), f64::INFINITY);
    }
}

#[test]
fn integer_order_parity() {
    // H_n(−x) = (−1)^{n+1} H_n(x).
    for n in 0..4 {
        let sign = if n % 2 == 0 { -1.0 } else { 1.0 };
        for x in [0.3, 5.0, 50.0] {
            assert_eq!(struve_h(f64::from(n), -x), sign * struve_h(f64::from(n), x));
            assert_eq!(struve_l(f64::from(n), -x), sign * struve_l(f64::from(n), x));
        }
    }
}
