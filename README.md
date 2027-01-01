# few-special-functions

[![CI](https://github.com/MartinMikkelsen/few_special_functions/actions/workflows/ci.yml/badge.svg)](https://github.com/MartinMikkelsen/few_special_functions/actions/workflows/ci.yml)
[![docs.rs](https://img.shields.io/docsrs/few_special_functions)](https://docs.rs/few_special_functions)
[![Crates.io](https://img.shields.io/crates/v/few_special_functions)](https://crates.io/crates/few_special_functions)

A pure Rust crate of special functions, with no native build-time
dependencies. It includes:

- [Clausen functions](https://en.wikipedia.org/wiki/Clausen_function)
- [Marcum Q-function](https://en.wikipedia.org/wiki/Marcum_Q-function)
- [Debye functions](https://en.wikipedia.org/wiki/Debye_function)
- [Fermi-Dirac integrals](https://en.wikipedia.org/wiki/Incomplete_Fermi%E2%80%93Dirac_integral)
- Bose-Einstein integrals
- [Fresnel integrals](https://en.wikipedia.org/wiki/Fresnel_integral)
- [Parabolic-cylinder functions](https://en.wikipedia.org/wiki/Parabolic_cylinder_function)
- [Whittaker functions](https://en.wikipedia.org/wiki/Whittaker_function)
- [Coulomb wave functions](https://en.wikipedia.org/wiki/Coulomb_wave_function)
- [Dawson function](https://en.wikipedia.org/wiki/Dawson_function)
- [Voigt profile](https://en.wikipedia.org/wiki/Voigt_profile)
- [Mathieu functions](https://en.wikipedia.org/wiki/Mathieu_function) `ce_m`, `se_m` and characteristic values `a_m`, `b_m`
- [Struve functions](https://en.wikipedia.org/wiki/Struve_function) `H_ν` and `L_ν` of real order
- Jahnke–Emden lambda function `Λ_ν` and its derivative

The API uses `f64` for real-valued functions and `Complex<f64>` where the
[FewSpecialFunctions.jl](https://github.com/MartinMikkelsen/FewSpecialFunctions.jl)
API supports complex arguments; complex variants end in `_complex`.

## Install

```toml
[dependencies]
few_special_functions = "0.2"
```

The minimum supported Rust version is 1.96.

## Examples

```rust
use few_special_functions::clausen::{ClausenOrder, clausen};
use few_special_functions::fermi_dirac::fermi_dirac_integral;
use few_special_functions::fresnel::fresnel_c;
use few_special_functions::marcum_q::marcum_q;

fn main() {
    // Fermi-Dirac integral F_{3/2}(1.0)
    println!("{}", fermi_dirac_integral(1.5, 1.0)); // 2.661682624732004

    // Clausen function Cl_2(π/2) = Catalan's constant
    println!("{}", clausen(ClausenOrder::Two, std::f64::consts::FRAC_PI_2)); // 0.9159655941772190

    // Fresnel cosine integral C(1.0)
    println!("{}", fresnel_c(1.0)); // 0.7798934003...

    // Marcum Q-function Q_1(1.0, 2.0)
    println!("{}", marcum_q(1.0, 1.0, 2.0));
}
```

The `examples/` directory has runnable examples; the plotting ones save an SVG:

```
cargo run --example fresnel      # → fresnel.svg
cargo run --example fermi_dirac  # → fermi_dirac.svg
cargo run --example clausen      # → clausen.svg
cargo run --example debye        # → debye.svg
cargo run --example evaluate -- clausen 2 1.5707963
```

## Errors

Arguments outside a function's domain give NaN. Functions whose algorithm
iterates also have a `*_checked` form that returns
`Result<_, SpecialError>`; it reports `SpecialError::NoConvergence` when an
iteration reaches its cap, and Whittaker W reports
`SpecialError::LossOfAccuracy` when rounding errors leave few or no correct
digits. The plain form returns NaN in these cases. Each module documents its
caps and tolerances. Parameters that select an algorithm or a finite set of
orders are typed (`clausen::ClausenOrder`, `clausen::TailNodes`), and counts
that must be positive are `NonZeroUsize` or `NonZeroU32` (`marcum_q::dq_db`,
`debye::debye_function_tol`), so invalid ones do not compile.

## SciPy counterparts

| This crate | SciPy |
|---|---|
| `fresnel::fresnel_c`, `fresnel::fresnel_s` | `scipy.special.fresnel(x)`, which returns `(S, C)` |
| `dawson::dawson` | `scipy.special.dawsn` |
| `voigt::voigt(x, y)` | `scipy.special.wofz(x + 1j*y).real`, or `sqrt(pi) * scipy.special.voigt_profile(x, 1/sqrt(2), y)` |
| `marcum_q::marcum_q(mu, a, b)` | `scipy.stats.ncx2.sf(b**2, 2*mu, a**2)` (`a > 0`) |
| `parabolic_cylinder::parabolic_cylinder_d(nu, x)`, `d_parabolic_cylinder_d` | `scipy.special.pbdv(nu, x)` |
| `parabolic_cylinder::u(a, x)` | `scipy.special.pbdv(-a - 0.5, x)[0]` |
| `parabolic_cylinder::v(a, x)` | `scipy.special.pbvv(-a - 0.5, x)[0]` |
| `parabolic_cylinder::w(a, x)` | `scipy.special.pbwa(a, x)[0]` |
| `mathieu::mathieu_a`, `mathieu_b` | `scipy.special.mathieu_a`, `mathieu_b` |
| `mathieu::mathieu_ce(m, q, x)`, `mathieu_se`, `_derivative` | `scipy.special.mathieu_cem(m, q, x_degrees)`, `mathieu_sem` (derivative in radians) |
| `struve::struve_h(nu, x)`, `struve::struve_l(nu, x)` | `scipy.special.struve`, `scipy.special.modstruve` |
| `jahnke_emden::lambda(nu, x)`, `lambda_derivative` | `scipy.special.lmbda(nu, x)`, last entries (`nu ≥ 0`, `x ≥ 0`) |

The Clausen, Fermi–Dirac, Bose–Einstein, Debye, Whittaker and Coulomb
families have no SciPy counterpart.

## Accuracy

Every family is compared with reference values computed by
[mpmath](https://mpmath.org) at 50 significant digits. The tables live in
`tests/reference/`; each one records its definition, the mpmath, SciPy and
Python versions, and the generation date. Where the generator can, it
computes each table two independent ways, for example by quadrature of the
defining integral or from a Wronskian identity, and stops if the two
disagree. To regenerate the tables:

```
uv run scripts/generate_reference.py            # all tables
uv run scripts/generate_reference.py coulomb    # one family (about 15 minutes)
```

`tests/mpmath_reference.rs` asserts a stated tolerance on the relative error
of every function. To print the measured errors:

```
cargo test --release --test mpmath_reference -- --nocapture --test-threads=1
```

Measured maximum relative error on the reference tables. Where SciPy has the
function, its error on the same points is shown for comparison.

| Function | Region | Max. relative error | SciPy |
|---|---|---|---|
| `clausen` | n = 1..6, θ ∈ [−10, 100], \|θ\| ≥ 1e-15 | 1.1e-14 | — |
| `clausen::ci_complex` | Re z ≥ 0, \|z\| ≤ 100 | 2.9e-15 | — |
| `fermi_dirac_integral`, `_norm` | j ∈ [−0.5, 10], x ∈ [−50, 10⁴] | 8.1e-15 | — |
| `bose_einstein_integral`, `_norm` | k ∈ [−4.5, 4.5], η ∈ [−50, 0] | 1.1e-15 | — |
| `debye_function` | n ∈ [0.25, 4], β ∈ [0.23, 3], β ≤ n + 1 − 1e-12, x ∈ [1e-3, 40] | 1.4e-15 | — |
| `debye_function` | n ∈ {9.6, 30, 40, 100}, β ∈ [1, n + 1 − 1e-6], x ∈ [0.05, 40] | 7.2e-15 | — |
| `dawson` | \|x\| ∈ [1e-10, 1e10] | 2.2e-16 | 8.3e-16 |
| `voigt` | \|x\| ≤ 10⁶, y ∈ [0, 10³] | 1.2e-15 | 7.2e-15 |
| `fresnel_c`, `fresnel_s` | \|x\| ∈ [1e-6, 1.8e16] | 3.1e-16 | 8.5e-10 |
| `fresnel_c_complex`, `fresnel_s_complex`, `fresnel_e_complex` | \|z\| ≤ 6.5 | 3.7e-14 | — |
| `marcum_q` | μ ∈ [0.5, 25], a, b ∈ [0, 30] | 5.0e-14 | 5.5e-14 |
| `marcum_q` | values from 1e-300 to 1e-220: μ ∈ [0.5, 50], a ∈ [8, 22], b − a ∈ [32, 38] | 2.3e-13 | — |
| `marcum_q` | μ ∈ [40, 1000], a ∈ [8, 291], b up to 5 standard deviations from the middle of the transition | 7.8e-12 | — |
| `dq_db` | M ∈ {1, 2, 3, 5}, a ∈ [1e-200, 26], b ∈ [0.1, 27] | 6.7e-14 | — |
| `dq_db` | M ∈ {20, 50, 100, 135, 200}, a ∈ [1e-12, 15], b ∈ [0.5, 30] | 1.9e-13 | — |
| `dq_db` | M ∈ [1, 1000], ab ∈ [715, 10300] | 3.4e-13 | — |
| `parabolic_cylinder::u`, `du`, `v`, `dv` | a ∈ [−10, 20], x ∈ [−20, 10] | 1.8e-13 | — |
| `parabolic_cylinder::w`, `dw` | a ∈ [−3, 3], x ∈ [−4, 4] | 4.6e-11 | — |
| `parabolic_cylinder_d`, `d_parabolic_cylinder_d` | ν ∈ [−3.5, 5], x ∈ [−5, 10] | 7.6e-15 | 1.0e-10 |
| `whittaker_m`, `d_whittaker_m` | κ ∈ [−5, 5], μ ∈ [−1.3, 3.5], z ∈ [0.01, 1000] | 2.9e-13 | — |
| `whittaker_w`, `d_whittaker_w` | same | 1.4e-13 | — |
| `whittaker_w`, `d_whittaker_w`, `whittaker_w_complex`, `d_whittaker_w_complex` | 242 points at and next to κ = μ + 1/2 + N, N ≤ 30, z ∈ [0.01, 45] | 3.1e-14 | — |
| `whittaker_w_complex`, `d_whittaker_w_complex` | 121 points with \|κ\| ≤ 5, \|μ\| ≤ 2.3, \|z\| ≤ 200 | 1.7e-14 | — |
| `whittaker_m_complex`, `d_whittaker_m_complex` | same | 3.3e-11 | — |
| `whittaker_w_complex`, `d_whittaker_w_complex` | 30 points with \|κ\| ≤ 35, \|μ\| ≤ 21, \|z\| ≤ 20 | 3.4e-12 | — |
| `coulomb::f`, `coulomb::g`, `coulomb::h_plus`, `coulomb::h_minus` | ℓ ∈ {0, 0.5, 1, 2, 5, 10, 20}, η ∈ [−50, 50], ρ ∈ [1e-3, 1e3] | 3.6e-13 | — |
| `coulomb::f`, `coulomb::g`, `coulomb::h_plus`, `coulomb::h_minus` | ℓ + 1 ∈ {1e-14, 1e-12, 1e-8, 1e-6, 1e-3, 0.1, 0.4, 0.8}, η ∈ {−3, −0.5, 0, 1e-9, 0.5, 4}, ρ ∈ [0.05, 60], and ℓ = −1/2, η = 1/2, ρ ∈ [0.05, 0.6] | 1.5e-13 | — |
| `coulomb::h_plus_complex`, `h_minus_complex`, `g_complex` | ℓ ∈ {0, 0.5, 1, 1 + 1e-9, 2, 5, 0.4 + 0.2i}, complex η, \|η\| ≤ 5, complex ρ, \|ρ\| ∈ [0.01, 40] | 7.2e-14 | — |
| `coulomb::normalization` | ℓ ∈ [0, 5], η ∈ [−5, 10] | 6.2e-14 | — |
| `mathieu_a`, `mathieu_b` (error / max(\|a\|, m², \|q\|)) | m ∈ [0, 25], q ∈ [−1000, 1000] | 6.7e-16 | 0.50 (m = 25, q = 250) |
| `mathieu_ce`, `mathieu_se` (error / max(\|value\|, 1)) | same, x ∈ [0, 7.5] | 9.5e-15 | 1.9 (m = 25, q = 250) |
| `mathieu_ce_derivative`, `mathieu_se_derivative` (error / max(\|value\|, m)) | same | 2.4e-14 | 1.3 |
| `struve_h`, `struve_l` | ν ∈ [−10.5, 50], x ∈ [1e-3, 1e3] | 6.6e-14 | 2.2e-10 |
| `struve_h`, `struve_l` | ν ∈ {120, 300}, x ∈ [30, 200] | 3.7e-13 | 3.0e-13 |
| `struve_h` | ν ∈ [0.51, 1.25], x ∈ [1, 150] | 5.6e-14 | 1.0e-15 |
| `jahnke_emden::lambda`, `lambda_derivative` | ν ∈ [−2.5, 200], \|x\| ∈ [1e-8, 1e5] | 1.4e-13 | 9.6e-13 (NaN at x = 1e5) |
| `coulomb::phase`, `coulomb::aux_g` | the 61 points of `phi_dot` | 2.2e-14 | — |
| `coulomb::f_complex`, `coulomb::phi` | ℓ ∈ {0, 1, 2.5, 6}, η ∈ [−2, 12], ρ ∈ [5, 100] | 6.7e-14 | — |
| `coulomb::phi_dot` | same | 3.4e-12 | — |
| `coulomb::m_regularized` | 81 points with \|a\| ≤ 27, b ∈ [−12, 48], \|z\| ∈ [8, 150] | 5.8e-14 | — |
| `coulomb::phi_dot`, `coulomb::psi`, `coulomb::i` | ℓ ∈ {0, 0.5, 1, 1.5, 2, 3.5, 4, 6}, η ∈ {−0.7, 0.2, 0.5, 1.2, 2}, ρ ∈ [0.5, 5] | 2.1e-13 | — |
| `coulomb::psi_complex`, `coulomb::i_complex` | 12 points with complex η, ρ | 2.7e-14 | — |

Complex Whittaker M has a known limitation for large negative `Re μ`. A
fixed-seed Python scan (seed `0x4D555F2026`) of 4,000 points used independent
uniform draws for `Re κ ∈ [−40, 40]`, `Im κ ∈ [−10, 10]`, `Re μ ∈ [−30, 0]`,
`Im μ ∈ [−10, 10]`, and uniform radius and angle for `|z| ∈ [0.01, 60]`.
Relative errors exceeded `1e-8` for 959 M values and 963 dM/dz values on main
at `899d48c`. Treat this region as unverified.

## Provenance and license

Each source file states at the top where its code came from. Most modules
are ported from
[FewSpecialFunctions.jl](https://github.com/MartinMikkelsen/FewSpecialFunctions.jl)
at a named commit, and the rest of the code is written for this crate from
DLMF and the cited papers. No code is taken from GSL or Numerical Recipes.

The crate is MIT-licensed (`LICENSE`). The `dawson` and `fresnel` modules
are adapted from M. R. Zaghloul's MIT-licensed reference implementations;
their notices, and the FewSpecialFunctions.jl notice, are in `LICENSES/`.
