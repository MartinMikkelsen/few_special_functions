//! Accuracy against the mpmath tables in `tests/reference/`.
//!
//! Every check asserts a stated tolerance on the relative error (see
//! `reference::error`). Run with `--nocapture` to print the measured maximum
//! and median error of each check, and SciPy's error on the same points where
//! SciPy has the function:
//!
//! ```text
//! cargo test --release --test mpmath_reference -- --nocapture --test-threads=1
//! ```

mod reference;

use few_special_functions::{
    bose_einstein, clausen, coulomb, dawson, debye, fermi_dirac, fresnel, jahnke_emden, marcum_q,
    mathieu, parabolic_cylinder as pcf, struve, voigt, whittaker,
};
use num_complex::Complex64;
use reference::{Check, Report, Table};

/// A function of two or three real arguments, as listed in the check tables below.
type Real2 = fn(f64, f64) -> f64;
type Real3 = fn(f64, f64, f64) -> f64;
type Complex3 = fn(Complex64, Complex64, Complex64) -> Complex64;

macro_rules! table {
    ($name:literal) => {
        Table::parse($name, include_str!(concat!("reference/", $name, ".tsv")))
    };
}

#[test]
fn clausen_functions() {
    let table = table!("clausen");
    let mut report = Report::default();
    Check::new(&table, "Cl_n(theta)", &["n", "theta"], "value", 5e-14).run(&mut report, |row| {
        clausen::clausen(
            clausen::ClausenOrder::new(row.get("n") as usize).expect("order in 1..=6"),
            row.get("theta"),
        )
    });

    let table = table!("cosine_integral");
    Check::new(&table, "Ci(z)", &["z_re", "z_im"], "value", 1e-14)
        .run_complex(&mut report, |row| clausen::ci_complex(row.complex("z")));
    report.finish();
}

#[test]
fn fermi_dirac_integrals() {
    let table = table!("fermi_dirac");
    let inputs = &["j", "x"];
    let mut report = Report::default();
    Check::new(&table, "F_j(x)", inputs, "value", 2e-14).run(&mut report, |row| {
        fermi_dirac::fermi_dirac_integral(row.get("j"), row.get("x"))
    });
    Check::new(&table, "F_j(x)/Gamma(j+1)", inputs, "norm", 2e-14).run(&mut report, |row| {
        fermi_dirac::fermi_dirac_integral_norm(row.get("j"), row.get("x"))
    });
    report.finish();
}

#[test]
fn bose_einstein_integrals() {
    let table = table!("bose_einstein");
    let inputs = &["k", "eta"];
    let mut report = Report::default();
    Check::new(&table, "Gamma(k+1) Li_{k+1}(e^eta)", inputs, "value", 5e-15)
        .run(&mut report, |row| {
            bose_einstein::bose_einstein_integral(row.get("k"), row.get("eta"))
        });
    Check::new(&table, "Li_{k+1}(e^eta)", inputs, "norm", 5e-15).run(&mut report, |row| {
        bose_einstein::bose_einstein_integral_norm(row.get("k"), row.get("eta"))
    });
    report.finish();
}

#[test]
fn debye_functions() {
    let table = table!("debye");
    let mut report = Report::default();
    Check::new(&table, "D_n(beta, x)", &["n", "beta", "x"], "value", 2e-15)
        .run(&mut report, |row| {
            debye::debye_function(row.get("n"), row.get("beta"), row.get("x"))
        });
    // The factor (scale/x)^n carries a rounding error proportional to n.
    let table = table!("debye_large_order");
    Check::new(
        &table,
        "D_n(beta, x), large n",
        &["n", "beta", "x"],
        "value",
        1.5e-14,
    )
    .run(&mut report, |row| {
        debye::debye_function(row.get("n"), row.get("beta"), row.get("x"))
    });
    report.finish();
}

#[test]
fn dawson_integral() {
    let table = table!("dawson");
    let mut report = Report::default();
    Check::new(&table, "D(x)", &["x"], "value", 5e-15)
        .parity("scipy")
        .run(&mut report, |row| dawson::dawson(row.get("x")));
    report.finish();
}

#[test]
fn voigt_function() {
    let table = table!("voigt");
    let mut report = Report::default();
    Check::new(&table, "K(x, y)", &["x", "y"], "value", 5e-15)
        .parity("scipy")
        .run(&mut report, |row| voigt::voigt(row.get("x"), row.get("y")));
    report.finish();
}

#[test]
fn fresnel_integrals() {
    let table = table!("fresnel");
    let inputs = &["x"];
    let mut report = Report::default();
    Check::new(&table, "C(x)", inputs, "c", 2e-13)
        .parity("scipy_c")
        .run(&mut report, |row| fresnel::fresnel_c(row.get("x")));
    Check::new(&table, "S(x)", inputs, "s", 2e-14)
        .parity("scipy_s")
        .run(&mut report, |row| fresnel::fresnel_s(row.get("x")));

    let table = table!("fresnel_complex");
    let inputs = &["z_re", "z_im"];
    Check::new(&table, "C(z)", inputs, "c", 5e-14).run_complex(&mut report, |row| {
        fresnel::fresnel_c_complex(row.complex("z"))
    });
    Check::new(&table, "S(z)", inputs, "s", 5e-14).run_complex(&mut report, |row| {
        fresnel::fresnel_s_complex(row.complex("z"))
    });
    Check::new(&table, "E(z)", inputs, "e", 5e-14).run_complex(&mut report, |row| {
        fresnel::fresnel_e_complex(row.complex("z"))
    });
    report.finish();
}

#[test]
fn marcum_q_function() {
    let table = table!("marcum_q");
    let mut report = Report::default();
    Check::new(&table, "Q_mu(a, b)", &["mu", "a", "b"], "value", 1e-13)
        .parity("scipy")
        .run(&mut report, |row| {
            marcum_q::marcum_q(row.get("mu"), row.get("a"), row.get("b"))
        });

    // Below 1e-220 a relative change of eps in b changes Q by more than 1e-13.
    let table = table!("marcum_q_tiny");
    Check::new(&table, "Q_mu(a, b)", &["mu", "a", "b"], "value", 1e-12).run(&mut report, |row| {
        marcum_q::marcum_q(row.get("mu"), row.get("a"), row.get("b"))
    });

    // At mu > 135 between the two limits in b, Q comes from a sum of about 10 a
    // incomplete gamma functions, whose errors add up.
    let table = table!("marcum_q_large_order");
    Check::new(&table, "Q_mu(a, b)", &["mu", "a", "b"], "value", 1e-11).run(&mut report, |row| {
        marcum_q::marcum_q(row.get("mu"), row.get("a"), row.get("b"))
    });

    // At large M the error is that of the exponent, whose terms are of order M ln b.
    for (table, tolerance) in [
        (table!("marcum_q_db"), 1e-13),
        (table!("marcum_q_db_large_order"), 5e-13),
        (table!("marcum_q_db_large_argument"), 5e-13),
    ] {
        let inputs = &["m", "a", "b"];
        Check::new(&table, "dQ_M/db", inputs, "value", tolerance).run(&mut report, |row| {
            let order = std::num::NonZeroU32::new(row.get("m") as u32);
            order.map_or(f64::NAN, |m| marcum_q::dq_db(m, row.get("a"), row.get("b")))
        });
    }
    report.finish();
}

#[test]
fn parabolic_cylinder_functions() {
    let mut report = Report::default();
    let table = table!("parabolic_cylinder_uv");
    let inputs = &["a", "x"];
    let cases: [(&str, &str, Real2); 4] = [
        ("U(a, x)", "u", pcf::u),
        ("dU/dx", "du", pcf::du),
        ("V(a, x)", "v", pcf::v),
        ("dV/dx", "dv", pcf::dv),
    ];
    for (quantity, expected, function) in cases {
        Check::new(&table, quantity, inputs, expected, 5e-13)
            .run(&mut report, |row| function(row.get("a"), row.get("x")));
    }

    let table = table!("parabolic_cylinder_w");
    let cases: [(&str, &str, f64, Real2); 2] = [
        ("W(a, x)", "w", 2e-10, pcf::w),
        ("dW/dx", "dw", 5e-11, pcf::dw),
    ];
    for (quantity, expected, tolerance, function) in cases {
        Check::new(&table, quantity, inputs, expected, tolerance)
            .run(&mut report, |row| function(row.get("a"), row.get("x")));
    }

    let table = table!("parabolic_cylinder_d");
    let inputs = &["nu", "x"];
    Check::new(&table, "D_nu(x)", inputs, "d", 5e-13)
        .parity("scipy")
        .run(&mut report, |row| {
            pcf::parabolic_cylinder_d(row.get("nu"), row.get("x"))
        });
    Check::new(&table, "dD_nu/dx", inputs, "dd", 5e-13).run(&mut report, |row| {
        pcf::d_parabolic_cylinder_d(row.get("nu"), row.get("x"))
    });
    report.finish();
}

#[test]
fn whittaker_functions() {
    let table = table!("whittaker");
    let inputs = &["kappa", "mu", "z"];
    let mut report = Report::default();
    let cases: [(&str, &str, f64, Real3); 4] = [
        ("M(kappa, mu, z)", "m", 2e-13, whittaker::whittaker_m),
        ("dM/dz", "dm", 5e-13, whittaker::d_whittaker_m),
        ("W(kappa, mu, z)", "w", 2e-13, whittaker::whittaker_w),
        ("dW/dz", "dw", 5e-13, whittaker::d_whittaker_w),
    ];
    for (quantity, expected, tolerance, function) in cases {
        Check::new(&table, quantity, inputs, expected, tolerance).run(&mut report, |row| {
            function(row.get("kappa"), row.get("mu"), row.get("z"))
        });
    }

    let table = table!("whittaker_near_terminating");
    let cases: [(&str, &str, Real3); 4] = [
        ("W(kappa, mu, z)", "w", whittaker::whittaker_w),
        ("dW/dz", "dw", whittaker::d_whittaker_w),
        ("W (complex)", "w", |k, m, z| {
            whittaker::whittaker_w_complex(k.into(), m.into(), z.into()).re
        }),
        ("dW/dz (complex)", "dw", |k, m, z| {
            whittaker::d_whittaker_w_complex(k.into(), m.into(), z.into()).re
        }),
    ];
    for (quantity, expected, function) in cases {
        Check::new(&table, quantity, inputs, expected, 1e-12).run(&mut report, |row| {
            function(row.get("kappa"), row.get("mu"), row.get("z"))
        });
    }

    let table = table!("whittaker_complex");
    let inputs = &["kappa_re", "kappa_im", "mu_re", "mu_im", "z_re", "z_im"];
    let cases: [(&str, &str, f64, Complex3); 4] = [
        ("M (complex)", "m", 5e-11, whittaker::whittaker_m_complex),
        (
            "dM/dz (complex)",
            "dm",
            5e-11,
            whittaker::d_whittaker_m_complex,
        ),
        ("W (complex)", "w", 2e-13, whittaker::whittaker_w_complex),
        (
            "dW/dz (complex)",
            "dw",
            2e-13,
            whittaker::d_whittaker_w_complex,
        ),
    ];
    for (quantity, expected, tolerance, function) in cases {
        Check::new(&table, quantity, inputs, expected, tolerance).run_complex(&mut report, |row| {
            function(row.complex("kappa"), row.complex("mu"), row.complex("z"))
        });
    }

    let table = table!("whittaker_w_complex_large");
    let cases: [(&str, &str, Complex3); 2] = [
        ("W (complex)", "w", whittaker::whittaker_w_complex),
        ("dW/dz (complex)", "dw", whittaker::d_whittaker_w_complex),
    ];
    for (quantity, expected, function) in cases {
        Check::new(&table, quantity, inputs, expected, 1e-11).run_complex(&mut report, |row| {
            function(row.complex("kappa"), row.complex("mu"), row.complex("z"))
        });
    }
    report.finish();
}

#[test]
fn coulomb_normalization_and_auxiliary() {
    let table = table!("coulomb_normalization");
    let mut report = Report::default();
    Check::new(&table, "C_l(eta)", &["ell", "eta"], "value", 2e-13).run(&mut report, |row| {
        coulomb::normalization(row.get("ell"), row.get("eta"))
    });

    let table = table!("coulomb_auxiliary");
    let inputs = &["ell", "eta", "rho"];
    Check::new(&table, "phase", inputs, "phase", 1e-13).run(&mut report, |row| {
        coulomb::phase(row.get("ell"), row.get("eta"), row.get("rho"))
    });
    Check::new(&table, "aux_g", inputs, "aux_g", 1e-13).run(&mut report, |row| {
        coulomb::aux_g(row.get("ell"), row.get("eta"))
    });
    Check::new(&table, "phi_dot", inputs, "phi_dot", 1e-12).run_complex(&mut report, |row| {
        coulomb::phi_dot(row.get("ell"), row.get("eta"), row.get("rho"), None)
    });
    Check::new(&table, "psi", inputs, "psi", 1e-12).run_complex(&mut report, |row| {
        coulomb::psi(row.get("ell"), row.get("eta"), row.get("rho"), None)
    });
    Check::new(&table, "i", inputs, "i", 1e-12).run_complex(&mut report, |row| {
        coulomb::i(row.get("ell"), row.get("eta"), row.get("rho"), None)
    });

    let table = table!("coulomb_large_argument");
    Check::new(&table, "F (complex)", inputs, "f", 1e-12).run_complex(&mut report, |row| {
        coulomb::f_complex(
            row.get("ell").into(),
            row.get("eta").into(),
            row.get("rho").into(),
        )
    });
    Check::new(&table, "phi", inputs, "phi", 1e-12).run_complex(&mut report, |row| {
        coulomb::phi(row.get("ell"), row.get("eta"), row.get("rho"))
    });
    Check::new(&table, "phi_dot", inputs, "phi_dot", 1e-11).run_complex(&mut report, |row| {
        coulomb::phi_dot(row.get("ell"), row.get("eta"), row.get("rho"), None)
    });

    let table = table!("kummer_regularized");
    let inputs = &["a_re", "a_im", "b_re", "b_im", "z_re", "z_im"];
    Check::new(&table, "M/Gamma(b)", inputs, "m", 1e-12).run_complex(&mut report, |row| {
        coulomb::m_regularized(row.complex("a"), row.complex("b"), row.complex("z"))
    });

    let table = table!("coulomb_auxiliary_complex");
    let inputs = &["ell", "eta_re", "eta_im", "rho_re", "rho_im"];
    Check::new(&table, "psi (complex)", inputs, "psi", 1e-13).run_complex(&mut report, |row| {
        coulomb::psi_complex(row.get("ell"), row.complex("eta"), row.complex("rho"), None)
    });
    Check::new(&table, "i (complex)", inputs, "i", 1e-13).run_complex(&mut report, |row| {
        coulomb::i_complex(row.get("ell"), row.complex("eta"), row.complex("rho"), None)
    });
    report.finish();
}

#[test]
fn coulomb_wave_functions() {
    let tables = [table!("coulomb"), table!("coulomb_low_order")];
    let inputs = &["ell", "eta", "rho"];
    let mut report = Report::default();
    let cases: [(&str, &str, Real3); 4] = [
        ("F_l(eta, rho)", "f", coulomb::f),
        ("G_l(eta, rho)", "g", coulomb::g),
        ("Re H+ = G", "g", |l, e, r| coulomb::h_plus(l, e, r).re),
        ("Im H+ = F", "f", |l, e, r| coulomb::h_plus(l, e, r).im),
    ];
    for table in &tables {
        for (quantity, expected, function) in cases {
            Check::new(table, quantity, inputs, expected, 1e-12).run(&mut report, |row| {
                function(row.get("ell"), row.get("eta"), row.get("rho"))
            });
        }
    }
    report.finish();
}

#[test]
fn coulomb_wave_functions_of_complex_arguments() {
    type Complex3 = fn(Complex64, Complex64, Complex64) -> Complex64;
    let table = table!("coulomb_complex");
    let inputs = &["ell_re", "ell_im", "eta_re", "eta_im", "rho_re", "rho_im"];
    let mut report = Report::default();
    let cases: [(&str, &str, Complex3); 3] = [
        ("H+ (complex)", "h_plus", coulomb::h_plus_complex),
        ("H- (complex)", "h_minus", coulomb::h_minus_complex),
        ("G (complex)", "g", coulomb::g_complex),
    ];
    for (quantity, expected, function) in cases {
        Check::new(&table, quantity, inputs, expected, 2e-13).run_complex(&mut report, |row| {
            function(row.complex("ell"), row.complex("eta"), row.complex("rho"))
        });
    }
    report.finish();
}

#[test]
fn struve_functions() {
    let table = table!("struve");
    let inputs = &["nu", "x"];
    let mut report = Report::default();
    Check::new(&table, "H_nu(x)", inputs, "h", 5e-13)
        .parity("scipy_h")
        .run(&mut report, |row| {
            struve::struve_h(row.get("nu"), row.get("x"))
        });
    Check::new(&table, "L_nu(x)", inputs, "l", 5e-13)
        .parity("scipy_l")
        .run(&mut report, |row| {
            struve::struve_l(row.get("nu"), row.get("x"))
        });
    report.finish();
}

/// Orders around (1/2, 1], where the quadrature meets an end-point singularity.
#[test]
fn struve_functions_of_low_order() {
    let table = table!("struve_low_order");
    let mut report = Report::default();
    Check::new(&table, "H_nu(x)", &["nu", "x"], "h", 5e-13)
        .parity("scipy_h")
        .run(&mut report, |row| {
            struve::struve_h(row.get("nu"), row.get("x"))
        });
    report.finish();
}

/// Large orders of both signs. Where the reference is infinite or below the
/// smallest `f64`, `Check` requires the same value.
#[test]
fn struve_functions_of_large_order() {
    let table = table!("struve_large_order");
    let inputs = &["nu", "x"];
    let mut report = Report::default();
    Check::new(&table, "H_nu(x)", inputs, "h", 2e-11).run(&mut report, |row| {
        struve::struve_h(row.get("nu"), row.get("x"))
    });
    Check::new(&table, "L_nu(x)", inputs, "l", 2e-11).run(&mut report, |row| {
        struve::struve_l(row.get("nu"), row.get("x"))
    });
    report.finish();
}

/// Mathieu functions are checked on the scale of their absolute error (see the
/// `mathieu` module documentation): characteristic values relative to
/// `max(|a|, m², |q|, 1)`, functions and derivatives relative to
/// `max(|value|, 1)` and `max(|value|, m, 1)`.
#[test]
fn mathieu_functions() {
    use mathieu::{MathieuFunction, Parity};
    let table = table!("mathieu");
    let initial_brackets = table!("mathieu_initial_bracket");
    let mut worst = [
        (0.0_f64, String::new()),
        (0.0, String::new()),
        (0.0, String::new()),
    ];
    let mut scipy_worst = [0.0_f64; 3];
    let rows = || table.rows().chain(initial_brackets.rows());
    for row in rows() {
        let parity = if row.get("odd") == 0.0 {
            Parity::Even
        } else {
            Parity::Odd
        };
        let (m, q, x) = (row.get("m"), row.get("q"), row.get("x"));
        let f = MathieuFunction::new(parity, m as u32, q).expect("valid order and q");
        let scales = [
            row.get("characteristic")
                .abs()
                .max(m * m)
                .max(q.abs())
                .max(1.0),
            row.get("value").abs().max(1.0),
            row.get("derivative").abs().max(m).max(1.0),
        ];
        let got = [f.characteristic_value(), f.value(x), f.derivative(x)];
        let columns = ["characteristic", "value", "derivative"];
        for i in 0..3 {
            let want = row.get(columns[i]);
            let err = (got[i] - want).abs() / scales[i];
            if err > worst[i].0 || err.is_nan() {
                worst[i] = (
                    err,
                    format!(
                        "{parity:?} m={m} q={q} x={x}: got {:e}, want {want:e}",
                        got[i]
                    ),
                );
            }
            let scipy = row.get(&format!("scipy_{}", columns[i]));
            scipy_worst[i] = scipy_worst[i].max((scipy - want).abs() / scales[i]);
        }
    }
    let tolerances = [1e-14, 5e-14, 5e-14];
    for i in 0..3 {
        println!(
            "mathieu {:<15} n={} max {:.1e} tol {:.0e}, scipy max {:.1e}  worst at {}",
            ["characteristic", "value", "derivative"][i],
            rows().count(),
            worst[i].0,
            tolerances[i],
            scipy_worst[i],
            worst[i].1
        );
    }
    for i in 0..3 {
        assert!(worst[i].0 <= tolerances[i], "{}", worst[i].1);
    }
}

#[test]
fn jahnke_emden_lambda() {
    let table = table!("jahnke_emden");
    let inputs = &["nu", "x"];
    let mut report = Report::default();
    Check::new(&table, "Lambda_nu(x)", inputs, "value", 2e-13)
        .parity("scipy")
        .run(&mut report, |row| {
            jahnke_emden::lambda(row.get("nu"), row.get("x"))
        });
    Check::new(&table, "Lambda_nu'(x)", inputs, "derivative", 2e-13)
        .parity("scipy_derivative")
        .run(&mut report, |row| {
            jahnke_emden::lambda_derivative(row.get("nu"), row.get("x"))
        });
    report.finish();
}
