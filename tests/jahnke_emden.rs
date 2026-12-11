//! Closed forms, symmetry and boundary values of the Jahnke–Emden lambda
//! function. Accuracy over the domain is checked in `mpmath_reference.rs`.

use few_special_functions::jahnke_emden::{lambda, lambda_derivative};

fn close(got: f64, want: f64, rtol: f64) {
    let err = (got - want).abs() / want.abs();
    assert!(err <= rtol, "got {got:e}, want {want:e}, error {err:e}");
}

#[test]
fn half_integer_closed_forms() {
    for x in [1e-3, 0.7, 3.0, 12.0, 45.0, 300.0] {
        close(lambda(-0.5, x), x.cos(), 1e-14);
        close(lambda(0.5, x), x.sin() / x, 1e-14);
        close(lambda_derivative(-0.5, x), -x.sin(), 1e-14);
        // Λ_{3/2}(x) = 3 (sin x − x cos x) / x³.
        if x > 0.5 {
            close(
                lambda(1.5, x),
                3.0 * (x.sin() - x * x.cos()) / x.powi(3),
                1e-13,
            );
        }
    }
}

#[test]
fn absolute_error_at_a_zero_of_j0() {
    // The binary64 nearest the first zero of J₀; Λ₀ = J₀ there is −6.11e-17
    // (mpmath at 50 digits).
    let x = 2.404_825_557_695_773;
    assert!((lambda(0.0, x) - -6.108_765_259_736_73e-17).abs() < 2e-16);
}

#[test]
fn even_in_x_and_odd_derivative() {
    for nu in [-0.7, 0.0, 2.3, 10.0] {
        for x in [0.2, 6.0, 80.0] {
            assert_eq!(lambda(nu, -x), lambda(nu, x));
            assert_eq!(lambda_derivative(nu, -x), -lambda_derivative(nu, x));
        }
    }
}

#[test]
fn boundary_values() {
    assert_eq!(lambda(3.7, 0.0), 1.0);
    assert_eq!(lambda(-2.5, 0.0), 1.0);
    assert_eq!(lambda_derivative(3.7, 0.0), 0.0);
    assert!(lambda(-1.0, 1.0).is_nan());
    assert!(lambda(-3.0, 1.0).is_nan());
    assert!(lambda_derivative(-2.0, 1.0).is_nan());
    assert!(lambda(f64::NAN, 1.0).is_nan());
    assert!(lambda(1.0, f64::NAN).is_nan());
    assert_eq!(lambda(0.0, f64::INFINITY), 0.0);
    assert!(lambda(-0.5, f64::INFINITY).is_nan());
    assert_eq!(lambda_derivative(1.0, f64::NEG_INFINITY), 0.0);
}
