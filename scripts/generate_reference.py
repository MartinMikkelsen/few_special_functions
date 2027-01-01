# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.18.1"]
# ///
"""Generate the mpmath reference tables in tests/reference/.

Run from the repository root:

    uv run scripts/generate_reference.py            # every table
    uv run scripts/generate_reference.py coulomb    # one family

Every table is computed with mpmath at `DPS` significant digits and written
with `DIGITS` significant digits, so the stored value is the correctly rounded
reference to well beyond f64 precision. Inputs are Python floats, so they are
exactly representable in f64 and the Rust tests evaluate at the same points.
Where SciPy implements the same function, its f64 value is stored in a
`scipy` column for parity comparison; it is never used as the reference.

Several definitions are evaluated two independent ways (for example a
quadrature of the defining integral and a closed form); the script stops if
the two disagree, so a table is never written from a single unchecked path.
"""

from __future__ import annotations

import datetime
import math
import pathlib
import platform
import sys

import mpmath
import scipy
import scipy.special as sc
import scipy.stats as st
from mpmath import mp, mpc, mpf

DPS = 50
DIGITS = 22
OUT = pathlib.Path(__file__).resolve().parent.parent / "tests" / "reference"

mp.dps = DPS
# Bits below which mpmath may report an exactly zero hypergeometric sum as 0.
ZEROPREC = 4 * mp.prec


def fmt(value) -> str:
    return mpmath.nstr(mpf(value), DIGITS, strip_zeros=False, min_fixed=0, max_fixed=0)


def fmt_float(value: float) -> str:
    return repr(float(value))


def agree(a, b, what: str, rel: float = mpf(10) ** (-(DPS - 15)),
          absolute: float = mpf(10) ** (-(DPS - 5))) -> None:
    scale = max(abs(a), abs(b))
    if abs(a - b) > rel * scale and abs(a - b) > absolute:
        raise RuntimeError(f"cross-check failed for {what}: {a} vs {b}")


def write(name: str, definition: str, columns: list[str], rows: list[list[str]], *,
          working_precision: int = DPS) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    header = [
        f"# dataset: {name}",
        f"# definition: {definition}",
        "# generator: scripts/generate_reference.py",
        f"# mpmath {mpmath.__version__}, scipy {scipy.__version__}, "
        f"python {platform.python_version()}, generated {datetime.date.today().isoformat()}",
        f"# working precision: {working_precision} digits; values written to {DIGITS} digits",
        "\t".join(columns),
    ]
    with open(OUT / f"{name}.tsv", "w") as handle:
        handle.write("\n".join(header) + "\n")
        for row in rows:
            assert len(row) == len(columns), (name, row)
            handle.write("\t".join(row) + "\n")
    print(f"{name}: {len(rows)} rows", file=sys.stderr)


def complex_cols(value) -> list[str]:
    value = mpc(value)
    return [fmt(value.real), fmt(value.imag)]


# ----------------------------------------------------------------------------
# Clausen functions


def clausen_tables() -> None:
    thetas = [1e-8, 1e-4, 0.01, 0.1, 0.5, 1.0, 1.25, 2.0, 2.5, 3.0, 3.5, 4.0,
              5.0, 6.0, 6.2, 7.5, 10.0, 100.0, -0.3, -2.7,
              1e-15, 9e-15, 1.1e-14, -1e-15, -9e-15, -1.1e-14, -1e-8, -1e-4, -3.5, -6.2, -10.0]
    rows = []
    for n in range(1, 7):
        for theta in thetas:
            t = mpf(theta)
            value = mpmath.clsin(n, t) if n % 2 == 0 else mpmath.clcos(n, t)
            li = mpmath.polylog(n, mpmath.expjpi(t / mpmath.pi))
            series = li.imag if n % 2 == 0 else li.real
            agree(value, series, f"Cl_{n}({theta})", rel=mpf(10) ** -25)
            rows.append([str(n), fmt_float(theta), fmt(value)])
    write("clausen", "Cl_n(theta) = sum_k sin(k theta)/k^n (n even), cos(k theta)/k^n (n odd)",
          ["n", "theta", "value"], rows)

    # Re z >= 0: both halves of the imaginary axis, points next to it, and E1's
    # switch between its two methods.
    points = [(re, sign * im) for im in (1e-3, 0.3, 1.0, 1.9, 2.1, 2.5, 5.0, 20.0, 100.0)
              for sign in (1, -1) for re in (0.0, 1e-12, 0.5)]
    points += [(re, im) for re in (0.1, 1.0, 3.0, 10.0, 40.0) for im in (0.0, 2.0, -2.0)]
    rows = []
    for re, im in points:
        z = mpc(re, im)
        with mpmath.workdps(DPS + int(abs(z))):
            # DLMF 6.6.6, which is analytic for |ph z| < pi.
            series = mpmath.euler + mpmath.log(z) + mpmath.nsum(
                lambda k: (-1) ** int(k) * z ** (2 * k) / (2 * k * mpmath.factorial(2 * k)), [1, mpmath.inf],
                method="direct")
        value = mpmath.ci(z)
        agree(value, series, f"Ci({z})", rel=mpf(10) ** -25)
        rows.append([fmt_float(re), fmt_float(im), *complex_cols(value)])
    write("cosine_integral", "Ci(z), principal branch (DLMF 6.2.11), Re z >= 0",
          ["z_re", "z_im", "value_re", "value_im"], rows)


# ----------------------------------------------------------------------------
# Fermi-Dirac and Bose-Einstein integrals


def fermi_dirac_quad(j, x):
    f = lambda t: t**j / (mpmath.exp(t - x) + 1)
    points = [0, max(x, 0) + 1, max(x, 0) + 40, mpmath.inf]
    return mpmath.quad(f, points)


def fermi_dirac_tables() -> None:
    js = [-0.5, -0.4, 0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.3, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.3, 10.0]
    xs = [-50.0, -20.0, -5.0, -2.0, -1.0, -0.999, -0.5, 0.0, 0.001, 0.5, 1.0, 2.0, 5.0, 10.0,
          20.0, 50.0, 100.0, 1000.0, 10000.0]
    boundaries = [-1.0, 1.0, 3.0, 7.0, 15.0, 31.0]
    half_integer_xs = sorted(set(xs).union(
        x for b in boundaries for x in (math.nextafter(b, -math.inf), b,
                                        math.nextafter(b, math.inf))
    ))
    rows = []
    for j in js:
        test_xs = half_integer_xs if j in (-0.5, 0.5, 1.5) else xs
        for x in test_xs:
            jj, xx = mpf(j), mpf(x)
            closed = -mpmath.gamma(jj + 1) * mpmath.polylog(jj + 1, -mpmath.exp(xx))
            quad = fermi_dirac_quad(jj, xx)
            agree(closed, quad, f"F_{j}({x})", rel=mpf(10) ** -25)
            rows.append([fmt_float(j), fmt_float(x), fmt(quad), fmt(quad / mpmath.gamma(jj + 1))])
    write("fermi_dirac", "F_j(x) = int_0^inf t^j/(exp(t-x)+1) dt; norm = F_j(x)/Gamma(j+1)",
          ["j", "x", "value", "norm"], rows)


def bose_einstein_tables() -> None:
    ks = [-4.5, -3.0, -2.5, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.5]
    etas = [-50.0, -10.0, -3.0, -1.0, -0.5, -0.1, -0.01, -1e-4, 0.0]
    rows = []
    for k in ks:
        for eta in etas:
            if eta == 0.0 and k <= 0.0:
                continue  # Li_{k+1}(1) diverges for k + 1 <= 1
            kk, ee = mpf(k), mpf(eta)
            norm = mpmath.polylog(kk + 1, mpmath.exp(ee))
            if k > -1:
                f = lambda t: t**kk / (mpmath.exp(t - ee) - 1)
                quad = mpmath.quad(f, [0, 1, 40, mpmath.inf])
                agree(quad, mpmath.gamma(kk + 1) * norm, f"BE_{k}({eta})", rel=mpf(10) ** -25)
                value = fmt(mpmath.gamma(kk + 1) * norm)
            else:
                value = "nan"
            rows.append([fmt_float(k), fmt_float(eta), value, fmt(norm)])
    write("bose_einstein",
          "norm = Li_{k+1}(exp(eta)); value = Gamma(k+1) norm = int_0^inf t^k/(exp(t-eta)-1) dt (k > -1, else nan)",
          ["k", "eta", "value", "norm"], rows)


# ----------------------------------------------------------------------------
# Debye functions


def debye_near_singular(n, beta, x):
    """D_n(beta, x) for beta next to n + 1, where t^(n-beta) defeats direct
    quadrature: with that power's integral subtracted, and by parts."""
    q = n + 1 - beta
    g = lambda t: (t / mpmath.expm1(t)) ** beta if t else mpf(1)
    dg = lambda t: beta * g(t) * (1 / t - 1 - 1 / mpmath.expm1(t))
    inner = {mpf(1) / 2, mpf(3), mpf(12)} | ({1 / beta, 6 / beta} if beta > 5 else set())
    points = [mpf(0)] + sorted(p for p in inner if p < x) + [x]
    subtracted = x**q / q + mpmath.quad(lambda t: t ** (q - 1) * (g(t) - 1), points)
    by_parts = (x**q * g(x) - mpmath.quad(lambda t: t**q * dg(t), points)) / q
    agree(subtracted, by_parts, f"D_{n}({beta}, {x})", rel=mpf(10) ** -25)
    return n / x**n * subtracted


def debye_peaked(n, beta, x):
    """D_n(beta, x) for large n and beta <= n, where the integrand has a narrow
    peak: with breakpoints next to the peak, in t and in ln t. The integrand is
    divided by its maximum, because mpmath.quad has an absolute tolerance."""
    q = n + 1 - beta
    log_f = lambda t: (q - 1) * mpmath.log(t) + beta * mpmath.log(t / mpmath.expm1(t))
    # d/dt log_f = 0 at t = (n/beta) (1 - exp(-t)), which has a root t > 0 for n > beta.
    peak = n / beta
    for _ in range(200):
        peak = n / beta * -mpmath.expm1(-peak)
    top = log_f(min(peak, x))
    width = 1 / mpmath.sqrt(beta)
    inner = {peak * mpf(k) / 4 for k in range(1, 5)} | {peak + k * width for k in range(-8, 13, 2)}
    points = [mpf(0)] + sorted(p for p in inner if 0 < p < x) + [x]
    direct = mpmath.quad(lambda t: mpmath.exp(log_f(t) - top) if t else mpf(0), points)
    logs = [mpmath.log(p) for p in points[1:]]
    logs = [logs[0] - 150 / q, logs[0] - 30 / q, logs[0] - 5 / q] + logs
    in_log = mpmath.quad(lambda y: mpmath.exp(y + log_f(mpmath.exp(y)) - top), logs)
    agree(direct, in_log, f"D_{n}({beta}, {x})", rel=mpf(10) ** -25)
    return n / x**n * direct * mpmath.exp(top)


def debye_tables() -> None:
    ns = [0.5, 1.0, 2.0, 2.5, 3.0, 4.0]
    betas = [0.5, 1.0, 1.5, 2.0, 3.0]
    xs = [1e-3, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0]
    rows = []
    for n in ns:
        for beta in betas:
            if n - beta <= -1:
                continue  # the defining integral diverges at t = 0
            for x in xs:
                nn, bb, xx = mpf(n), mpf(beta), mpf(x)
                f = lambda t: t**nn / mpmath.expm1(t) ** bb
                value = nn / xx**nn * mpmath.quad(f, [0, xx])
                rows.append([fmt_float(n), fmt_float(beta), fmt_float(x), fmt(value)])
    # beta next to n (a weak end-point singularity of the integrand) and to n + 1.
    for n in [0.25, 1.0, 2.0]:
        for beta in [n - 0.02, n - 1e-3, n - 1e-6, n + 0.1, n + 0.7, n + 0.99,
                     n + 1 - 3e-4, n + 1 - 1e-4, n + 1 - 1e-9, n + 1 - 1e-12]:
            for x in [0.05, 1.0, 6.0, 40.0]:
                value = debye_near_singular(mpf(n), mpf(beta), mpf(x))
                rows.append([fmt_float(n), fmt_float(beta), fmt_float(x), fmt(value)])
    write("debye", "D_n(beta, x) = (n/x^n) int_0^x t^n/(exp(t)-1)^beta dt",
          ["n", "beta", "x", "value"], rows)


def debye_large_order_tables() -> None:
    """Larger n: a narrow peak, or beta next to n + 1."""
    rows = []
    for n in [9.6, 30.0, 40.0, 100.0]:
        for beta in [1.0, n / 2, n - 1, n + 0.3, n + 0.9, n + 0.99, n + 1 - 1e-6]:
            for x in [0.05, 1.0, 6.0, 40.0]:
                value = (debye_near_singular if beta > n else debye_peaked)(
                    mpf(n), mpf(beta), mpf(x))
                rows.append([fmt_float(n), fmt_float(beta), fmt_float(x), fmt(value)])
    write("debye_large_order", "D_n(beta, x) = (n/x^n) int_0^x t^n/(exp(t)-1)^beta dt",
          ["n", "beta", "x", "value"], rows)


# ----------------------------------------------------------------------------
# Dawson, Voigt and Fresnel


def dawson_tables() -> None:
    xs = [1e-10, 1e-5, 0.01, 0.1, 0.5, 0.9, 0.924, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0,
          10.0, 20.0, 50.0, 100.0, 1e3, 1e5, 1e10]
    xs += [-v for v in xs[::3]]
    # Both sides of every switch in src/dawson.rs.
    boundaries = [1 + i / 4 for i in range(17)] + [math.sqrt(100 / i) for i in (3, 2, 1)] + [2.0**26]
    xs += [x for b in boundaries for x in (math.nextafter(b, 0), b, math.nextafter(b, math.inf)) if x not in xs]
    rows = []
    for x in xs:
        xx = mpf(x)
        value = mpmath.sqrt(mpmath.pi) / 2 * mpmath.exp(-xx**2) * mpmath.erfi(xx)
        if abs(x) < 10:
            quad = mpmath.exp(-xx**2) * mpmath.quad(lambda t: mpmath.exp(t**2), [0, xx])
            agree(value, quad, f"dawson({x})", rel=mpf(10) ** -25)
        rows.append([fmt_float(x), fmt(value), fmt_float(sc.dawsn(x))])
    write("dawson", "D(x) = exp(-x^2) int_0^x exp(t^2) dt", ["x", "value", "scipy"], rows)


def voigt_quad(x, y):
    """(y/pi) int exp(-t^2)/((x-t)^2 + y^2) dt, with the Lorentzian peak at t = x
    resolved by breakpoints at multiples of y."""
    points = {-mpmath.inf, mpf(-6), mpf(0), mpf(6), mpmath.inf}
    if abs(x) < 40:
        points |= {x + d for d in (-1, -100 * y, -y, 0, y, 100 * y, 1)}
    points = sorted(points)
    return y / mpmath.pi * mpmath.quad(lambda t: mpmath.exp(-t**2) / ((x - t) ** 2 + y**2), points)


def voigt_tables() -> None:
    xs = [0.0, 0.1, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 5.5, 7.0, 10.0, 15.0, 30.0, 70.0, 100.0, 300.0, 1e3, 1e4, 1e6, -1.5]
    ys = [0.0, 1e-12, 1e-8, 1e-6, 1e-4, 1e-3, 0.01, 0.03, 0.1, 0.3, 0.5, 0.7, 1.0, 2.0, 5.0, 10.0, 30.0, 70.0, 100.0, 1e3]
    points = [(x, y) for x in xs for y in ys]
    contour_limit = 0.5
    contour_neighbors = [math.nextafter(contour_limit, direction) for direction in (0.0, math.inf)]
    points += [(x, y) for x in (0.0, 1.0, 6.0, 12.0) for y in contour_neighbors]
    for y in (1e-30, 0.1, 0.5, 1.0, 30.0):
        edge = math.sqrt(100**2 - y*y)
        points += [(edge + delta, y) for delta in (-1e-10, 0.0, 1e-10)]
    rows = []
    for x, y in points:
        xx, yy = mpf(x), mpf(y)
        if y == 0:
            value = mpmath.exp(-xx**2)
        else:
            z = mpc(xx, yy)
            # Re w loses about log10(|w| / Re w) <= log10(1 + |x|/y) digits to cancellation.
            with mp.workdps(DPS + 20 + int(mpmath.log10(1 + abs(xx) / yy))):
                value = (mpmath.exp(-z**2) * mpmath.erfc(-1j * z)).real
            if abs(x) <= 1e3:
                agree(value, voigt_quad(xx, yy), f"voigt({x}, {y})", rel=mpf(10) ** -25)
        rows.append([fmt_float(x), fmt_float(y), fmt(value), fmt_float(sc.wofz(complex(x, y)).real)])
    write("voigt", "K(x, y) = (y/pi) int exp(-t^2)/((x-t)^2+y^2) dt = Re w(x + i y)",
          ["x", "y", "value", "scipy"], rows)


def fresnel_tables() -> None:
    xs = [1e-6, 0.01, 0.1, 0.5, 1.0, 1.4, 1.42, 1.5, 2.0, 2.5, 2.6, 2.63, 2.8, 3.0, 3.1, 3.19, 3.2, 3.3,
          3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 4.0, 4.1, 4.5, 4.99, 5.0, 5.2, 5.7, 5.8, 5.9, 10.0, 30.0, 100.0,
          1e3, -0.7, -3.2, -4.2]
    # Both sides of every switch in src/fresnel/real.rs: x^2 = 32/i and x = 2^54.
    boundaries = [math.sqrt(32 / i) for i in range(1, 17)] + [2.0**54]
    xs += [x for b in boundaries for x in (math.nextafter(b, 0), b, math.nextafter(b, math.inf)) if x not in xs]
    # Arguments whose square is not exact in f64.
    xs += [12345.678, 1e6 + 0.1, 1e8 / 3, 1e12 / 7]
    rows = []
    for x in xs:
        xx = mpf(x)
        c, s = mpmath.fresnelc(xx), mpmath.fresnels(xx)
        if abs(x) <= 5:
            agree(c, mpmath.quad(lambda t: mpmath.cos(mpmath.pi * t**2 / 2), [0, xx]), f"C({x})",
                  rel=mpf(10) ** -25)
        ss, cc = sc.fresnel(x)
        rows.append([fmt_float(x), fmt(c), fmt(s), fmt_float(cc), fmt_float(ss)])
    write("fresnel", "C(x) = int_0^x cos(pi t^2/2) dt, S(x) = int_0^x sin(pi t^2/2) dt",
          ["x", "c", "s", "scipy_c", "scipy_s"], rows)

    zs = [(0.5, 0.5), (1.0, 1.0), (2.0, -1.0), (-1.5, 0.3), (3.0, 0.1), (0.1, 2.0), (4.0, 2.0), (-0.2, -0.7)]
    for radius in (1.3, 1.5, 2.2, 2.7, 3.1, 3.2, 3.6, 4.1, 5.1, 5.3, 6.5):
        for degrees in (2, 20, 40, 45, 50, 70, 88, 110, 200, 290, 340):
            angle = math.radians(degrees)
            zs.append((radius * math.cos(angle), radius * math.sin(angle)))
    rows = []
    for re, im in zs:
        z = mpc(re, im)
        c, s = mpmath.fresnelc(z), mpmath.fresnels(z)
        e = c + 1j * s
        # DLMF 7.5.8
        agree(e, (1 + 1j) / mpf(2) * mpmath.erf(mpmath.sqrt(mpmath.pi) / 2 * (1 - 1j) * z), f"E({z})",
              rel=mpf(10) ** -25)
        rows.append([fmt_float(re), fmt_float(im), *complex_cols(c), *complex_cols(s), *complex_cols(e)])
    write("fresnel_complex", "C(z), S(z) and E(z) = C(z) + i S(z) (entire functions)",
          ["z_re", "z_im", "c_re", "c_im", "s_re", "s_im", "e_re", "e_im"], rows)


# ----------------------------------------------------------------------------
# Marcum Q


def marcum_q_series(mu, a, b):
    x, y = a**2 / 2, b**2 / 2
    total, k = mpf(0), 0
    while True:
        term = mpmath.exp(-x) * x**k / mpmath.factorial(k) * mpmath.gammainc(mu + k, y, regularized=True)
        total += term
        if k > x + 10 and term < total * mpf(10) ** (-DPS):
            return total
        k += 1


def marcum_q_tables() -> None:
    mus = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 25.0]
    avals = [0.0, 0.1, 1.0, 2.0, 5.0, 10.0, 30.0]
    bvals = [0.0, 0.1, 1.0, 2.0, 5.0, 10.0, 30.0]
    points = [(mu, a, b) for mu in mus for a in avals for b in bvals]
    # One term of the large-xi expansion vanishes where b/a = (mu-1/2+n)/(mu-1/2-n),
    # exactly or up to rounding; and points next to these.
    vanishing = [(9.5, 8.0, 10.0), (6.0, 9.0, 13.0), (10.0, 15.0, 23.0), (25.0, 15.0, 27.0), (11.5, 10.0, 12.0),
                 (13.5, 12.0, 14.0), (2.5, 9.0, 27.0), (4.0, 20.0, 15.0)]
    points += [(mu, a, b + d) for mu, a, b in vanishing for d in (0.0, 1e-9, -1e-3)]
    # Both sides of a = b, and of the switch from the series at a^2/2 = 30.
    points += [(mu, a, b) for mu in (0.5, 1.0, 2.0, 9.5) for a in (7.8, 8.0, 21.0)
               for b in (math.nextafter(a, 0), a, math.nextafter(a, 99), a - 1e-9, a + 1e-9)]
    points += [(mu, a, b) for mu in (0.5, 3.0) for a in (7.745, 7.747) for b in (6.0, 9.0)]
    rows = []
    for mu, a, b in points:
        m, aa, bb = mpf(mu), mpf(a), mpf(b)
        value = marcum_q_series(m, aa, bb)
        if value < mpf(10) ** -300:
            continue
        if 0 < a <= 5 and 0 < b <= 10 or (mu, a, b) in vanishing:
            f = lambda t: t * (t / aa) ** (m - 1) * mpmath.exp(-(t**2 + aa**2) / 2) * mpmath.besseli(m - 1, aa * t)
            agree(value, mpmath.quad(f, [bb, bb + 10, mpmath.inf]), f"Q_{mu}({a},{b})",
                  rel=mpf(10) ** -25)
        scipy_value = float(st.ncx2.sf(b * b, 2 * mu, a * a)) if a > 0 else float(sc.gammaincc(mu, b * b / 2))
        rows.append([fmt_float(mu), fmt_float(a), fmt_float(b), fmt(value), fmt_float(scipy_value)])
    write("marcum_q", "Q_mu(a, b) = int_b^inf t (t/a)^(mu-1) exp(-(t^2+a^2)/2) I_{mu-1}(a t) dt",
          ["mu", "a", "b", "value", "scipy"], rows)

    points = [(m, a, b) for m in [1, 2, 3, 5] for a in [0.1, 1.0, 2.0, 5.0, 10.0]
              for b in [0.1, 1.0, 2.0, 5.0, 10.0, 20.0]]
    # Small a, where b^M / a^(M-1) overflows although the derivative does not, and
    # both sides of the switch at a b = 700.
    points += [(2, 1e-150, 1.0), (3, 1e-200, 2.0), (5, 1e-100, 10.0)]
    points += [(m, 26.0, b) for m in (1, 2, 5) for b in (26.92, 26.925)]
    marcum_q_db_table("marcum_q_db", points)
    marcum_q_db_table("marcum_q_db_large_order", [
        (m, a, b) for m in (20, 50, 100, 135, 200) for a in (1e-12, 0.01, 0.1, 2.0, 15.0) for b in (0.5, 5.0, 20.0, 30.0)])
    # a b > 700, at orders on both sides of sqrt(a b) and above a b.
    marcum_q_db_table("marcum_q_db_large_argument", [
        (m, a, b) for m in (1, 2, 5, 20, 30, 50, 80, 130, 400, 1000)
        for a, b in ((30.0, 30.0), (26.5, 27.0), (20.0, 45.0), (45.0, 40.0), (100.0, 103.0))])


def marcum_q_tiny_table() -> None:
    # Values from 1e-220 down to 1e-300, where exp(-(a-b)^2/2) is smaller still.
    tiny = [(22.5, 8.695866236368667, 45.963864392234385), (30.0, 10.0, 48.0),
            (39.87536883466635, 17.641940648746367, 52.51460759505024)]
    tiny += [(mu, a, a + d) for mu in (0.5, 5.0, 12.3, 20.0, 28.0) for a in (8.0, 12.0, 20.0) for d in (32.0, 34.5, 36.0)]
    # (b - a)^2 / 2 above 2 a b, and mu^2 next to the limit 2 a b of the expansion.
    tiny += [(8.0, 8.0, 46.0), (49.19425154855922, 21.02097871663992, 58.5568320116479), (47.32863826479688, 20.0, 56.0)]
    rows = []
    for mu, a, b in tiny:
        m, aa, bb = mpf(mu), mpf(a), mpf(b)
        value = marcum_q_series(m, aa, bb)
        if value < mpf(10) ** -300:
            continue
        # quad stops at an absolute error, so the integrand is scaled to 1 at b.
        f = lambda t: (t / bb) ** m * mpmath.exp((bb**2 - t**2) / 2) * mpmath.besseli(m - 1, aa * t)
        check = mpmath.quad(f, [bb, bb + mpf(1) / 4, bb + 1, bb + 4]) * bb * (bb / aa) ** (m - 1)
        agree(value, check * mpmath.exp(-(aa**2 + bb**2) / 2), f"Q_{mu}({a},{b})", rel=mpf(10) ** -25)
        rows.append([fmt_float(mu), fmt_float(a), fmt_float(b), fmt(value)])
    write("marcum_q_tiny", "Q_mu(a, b), as in marcum_q, between 1e-300 and 1e-220", ["mu", "a", "b", "value"], rows)


def marcum_q_large_order_table() -> None:
    """Large mu, with y = b^2/2 on both sides of x + mu -+ sqrt(4x + 2 mu), x = a^2/2, where the method changes."""
    points = [(119.71845948377825, 56.03454824248284, 59.75684627097208),
              (128.64629582516255, 57.167784196342296, 60.757125134019375), (300.0, 200.0, 203.0),
              (657.123368944504, 290.88823124870305, 294.8658237900578)]
    for mu, a in ((40.0, 8.0), (90.5, 20.0), (130.0, 60.0), (140.0, 60.0), (300.0, 30.0), (700.0, 100.0), (1000.0, 250.0)):
        x = a * a / 2
        ys = [x + mu + t * math.sqrt(4 * x + 2 * mu) for t in (-5.0, -2.0, -1.01, -0.99, 0.99, 1.01, 2.0, 5.0)]
        points += [(mu, a, round(math.sqrt(2 * y), 6)) for y in ys if y > 0]
    rows = []
    for mu, a, b in points:
        m, aa, bb = mpf(mu), mpf(a), mpf(b)
        # The series of marcum_q_series, with Q(mu + k, y) from Q(mu, y) by its recurrence, whose terms are positive.
        x, y = aa**2 / 2, bb**2 / 2
        gamma_q = mpmath.gammainc(m, y, regularized=True)
        step = mpmath.exp(m * mpmath.log(y) - y - mpmath.loggamma(m + 1))
        weight, value, k = mpmath.exp(-x), mpf(0), 0
        while k <= x or weight > value * mpf(10) ** (-DPS):
            value += weight * gamma_q
            gamma_q += step
            k += 1
            step *= y / (m + k)
            weight *= x / k
        # The integrand is close to a Gaussian of width 1; the smaller side is integrated.
        f = lambda t: t * mpmath.exp((m - 1) * mpmath.log(t / aa) - (t**2 + aa**2) / 2) * mpmath.besseli(m - 1, aa * t)
        upper = value < 0.5
        ends = [bb + k for k in range(0, 17, 2)] if upper else [max(bb - k, 0) for k in range(16, -1, -2)]
        check = mpmath.quad(f, ends)
        agree(value if upper else 1 - value, check, f"Q_{mu}({a},{b})", rel=mpf(10) ** -20)
        rows.append([fmt_float(mu), fmt_float(a), fmt_float(b), fmt(value)])
    write("marcum_q_large_order", "Q_mu(a, b), as in marcum_q, at large mu", ["mu", "a", "b", "value"], rows)


def marcum_q_db_table(name, points) -> None:
    rows = []
    for m, a, b in points:
        aa, bb = mpf(a), mpf(b)
        value = -(bb**m) / aa ** (m - 1) * mpmath.exp(-(aa**2 + bb**2) / 2) * mpmath.besseli(m - 1, aa * bb)
        check = mpmath.diff(lambda t: marcum_q_series(mpf(m), aa, t), bb)
        agree(value, check, f"dQ_{m}/db({a},{b})", rel=mpf(10) ** -20)
        if abs(value) < mpf(10) ** -300:
            continue
        rows.append([str(m), fmt_float(a), fmt_float(b), fmt(value)])
    write(name, "dQ_M/db = -(b^M/a^(M-1)) exp(-(a^2+b^2)/2) I_{M-1}(a b)",
          ["m", "a", "b", "value"], rows)


# ----------------------------------------------------------------------------
# Parabolic-cylinder functions


def pcf_uv(a, x):
    """U(a, x) and V(a, x) from the even and odd solutions (DLMF sections 12.4 and 12.7).

    At a = -n - 1/2 the polynomial factor of u1 or u2 has exact zeros on the
    grid (for example 1 - x^2 at a = -5/2), so the hypergeometric sums are
    told to accept a zero result. Unlike mpmath's pcfv, this form has no removable singularity at
    a = -n - 1/2, so it also covers the points where pcfv fails to converge.
    """
    # The sums cancel by up to exp(x^2/2) where a solution is recessive.
    with mp.workdps(2 * DPS + int(mpf(x) ** 2 / 4)):
        a, x = mpf(a), mpf(x)
        g = mpmath.exp(-x**2 / 4)
        u1 = g * mpmath.hyp1f1(a / 2 + mpf(1) / 4, mpf(1) / 2, x**2 / 2, zeroprec=ZEROPREC)
        u2 = x * g * mpmath.hyp1f1(a / 2 + mpf(3) / 4, mpf(3) / 2, x**2 / 2, zeroprec=ZEROPREC)
        u0 = mpmath.sqrt(mpmath.pi) * mpmath.rgamma(mpf(3) / 4 + a / 2) / 2 ** (a / 2 + mpf(1) / 4)
        du0 = -mpmath.sqrt(mpmath.pi) * mpmath.rgamma(mpf(1) / 4 + a / 2) / 2 ** (a / 2 - mpf(1) / 4)
        v0 = 2 ** (a / 2 + mpf(1) / 4) * mpmath.sinpi(mpf(3) / 4 - a / 2) * mpmath.rgamma(mpf(3) / 4 - a / 2)
        dv0 = 2 ** (a / 2 + mpf(3) / 4) * mpmath.sinpi(mpf(1) / 4 - a / 2) * mpmath.rgamma(mpf(1) / 4 - a / 2)
        return u0 * u1 + du0 * u2, v0 * u1 + dv0 * u2


def parabolic_cylinder_tables() -> None:
    avals = [-10.0, -5.0, -3.3, -2.5, -1.0, -0.5, 0.0, 0.3, 0.5, 1.0, 1.7, 2.5, 5.0, 7.5, 10.0, 20.0]
    xvals = [-20.0, -10.0, -5.0, -2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 5.0, 10.0]
    points = [(a, x) for a in avals for x in xvals]
    # a next to -1/2 and -3/2, where 1/2 + a, the exponent of the integral for U, tends to 0.
    points += [(a, x) for a in (-0.4, -0.496, -0.4999, -0.49999999, -1.496, -1.4999) for x in (1.5, 3.0)]
    rows = []
    for a, x in points:
        aa, xx = mpf(a), mpf(x)
        u, v = pcf_uv(aa, xx)
        agree(u, mpmath.pcfu(aa, xx, zeroprec=ZEROPREC), f"U({a}, {x})", rel=mpf(10) ** -25)
        try:
            agree(v, mpmath.pcfv(aa, xx, zeroprec=ZEROPREC), f"V({a}, {x})", rel=mpf(10) ** -25)
        except ValueError:
            pass  # pcfv does not converge here; the series form stands alone
        if x < 0:
            # DLMF 12.2.15 and 12.2.16 from the values at -x.
            up, vp = pcf_uv(aa, -xx)
            agree(u, -mpmath.sinpi(aa) * up + mpmath.pi * mpmath.rgamma(aa + mpf(1) / 2) * vp,
                  f"U({a}, {x}) reflection", rel=mpf(10) ** -25, absolute=0)
            agree(v, mpmath.cospi(aa) * mpmath.rgamma(mpf(1) / 2 - aa) * up + mpmath.sinpi(aa) * vp,
                  f"V({a}, {x}) reflection", rel=mpf(10) ** -25, absolute=0)
        du = mpmath.diff(lambda t: pcf_uv(aa, t)[0], xx)
        dv = mpmath.diff(lambda t: pcf_uv(aa, t)[1], xx)
        rows.append([fmt_float(a), fmt_float(x), fmt(u), fmt(du), fmt(v), fmt(dv)])
    write("parabolic_cylinder_uv", "U(a, x), V(a, x) (DLMF 12.2) and their x-derivatives",
          ["a", "x", "u", "du", "v", "dv"], rows)

    rows = []
    for a in [-3.0, -1.0, 0.0, 0.5, 1.0, 3.0]:
        for x in [-4.0, -2.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0]:
            aa, xx = mpf(a), mpf(x)
            w = mpmath.pcfw(aa, xx)
            dw = mpmath.diff(lambda t: mpmath.pcfw(aa, t), xx)
            if x == 0:
                ratio = mpmath.gamma(mpc(mpf(1) / 4, aa / 2)) / mpmath.gamma(mpc(mpf(3) / 4, aa / 2))
                agree(w, 2 ** mpf(-0.75) * mpmath.sqrt(abs(ratio)), f"W({a}, 0)")  # DLMF section 12.14
            mirror = mpmath.pcfw(aa, -xx)
            dmirror = mpmath.diff(lambda t: mpmath.pcfw(aa, t), -xx)
            # Wronskian W{W(a,x), W(a,-x)} = 1 (DLMF section 12.14)
            agree(w * -dmirror - dw * mirror, mpf(1), f"Wronskian W({a}, {x})", rel=mpf(10) ** -25)
            rows.append([fmt_float(a), fmt_float(x), fmt(w), fmt(dw)])
    write("parabolic_cylinder_w", "W(a, x) (DLMF 12.14) and its x-derivative",
          ["a", "x", "w", "dw"], rows)

    rows = []
    points = [(nu, x) for nu in [-3.5, -1.0, 0.0, 1.0, 2.5, 5.0]
              for x in [-5.0, -2.0, -0.5, 0.0, 0.5, 1.0, 2.0, 5.0, 10.0]]
    # nu just below 0, 1 and 5.
    points += [(nu, x) for nu in (-0.004, -1e-4, -1e-8, 0.996, 1 - 1e-6, 4.996) for x in (1.5, 3.0)]
    for nu, x in points:
        nn, xx = mpf(nu), mpf(x)
        d = pcf_uv(-nn - mpf(1) / 2, xx)[0]
        agree(d, mpmath.pcfd(nn, xx, zeroprec=ZEROPREC), f"D_{nu}({x})", rel=mpf(10) ** -25)
        dd = mpmath.diff(lambda t: pcf_uv(-nn - mpf(1) / 2, t)[0], xx)
        rows.append([fmt_float(nu), fmt_float(x), fmt(d), fmt(dd), fmt_float(sc.pbdv(nu, x)[0])])
    write("parabolic_cylinder_d", "D_nu(x) = U(-nu-1/2, x) and its x-derivative",
          ["nu", "x", "d", "dd", "scipy"], rows)


# ----------------------------------------------------------------------------
# Whittaker functions


def whittaker_w_degenerate(kappa, mu, z):
    """W for kappa - mu - 1/2 = N a non-negative integer (either sign of mu, as W is
    even in mu): (-1)^N N! exp(-z/2) z^(mu+1/2) L_N^(2 mu)(z) (DLMF section 13.18).
    Returns None for other parameters."""
    for m in (mu, -mu):
        n = kappa - m - mpf(1) / 2
        if n >= 0 and n == int(n):
            n = int(n)
            # Explicit sum: mpmath.laguerre fails to converge at the zeros.
            laguerre = mpmath.fsum(mpmath.binomial(n + 2 * m, n - j) * (-z) ** j / mpmath.factorial(j)
                                   for j in range(n + 1))
            return (-1) ** n * mpmath.factorial(n) * mpmath.exp(-z / 2) * z ** (m + mpf(1) / 2) * laguerre
    return None


def whittaker_tables() -> None:
    rows = []
    # kappa -/+ mu - 1/2 a non-negative integer, where W reduces to a Laguerre
    # polynomial, occurs for example at (kappa, mu) = (1.5, 1.0), (2.0, 0.5),
    # (3.0, 1.5), (5.0, 2.5), (1.5, 0.0) and (1.2, -1.3).
    points = [(kappa, mu, z) for kappa in [-5.0, -2.0, -1.3, -0.5, 0.0, 0.5, 1.2, 1.5, 2.0, 3.0, 4.75, 5.0]
              for mu in [-1.3, 0.0, 0.25, 0.5, 1.0, 1.5, 2.3, 2.5, 3.5]
              for z in [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 50.0, 100.0, 1e3]]
    # 1/2 + mu - kappa, the exponent of the integral for W, next to 0 and -1.
    points += [(mu + 0.5 + order - a, mu, z) for mu in (0.0, 0.5, 1.0) for order in (0, 1)
               for a in (5e-3, 1e-4, 1e-8) for z in (0.1, 5.0)]
    # mu next to a half-integer, with mu + kappa - 1/2 next to an integer in the first cases.
    points += [(kappa, mu, z) for kappa, mu in ((3.0, 1.500001), (2.0, 1.4999), (0.0, 1.4999999999999984), (0.3, 1.0000000000001))
               for z in (0.1, 2.5, 5.0)]
    for kappa, mu, z in points:
        k, m, zz = mpf(kappa), mpf(mu), mpf(z)
        # Degenerate parameters put exact zeros on the grid (M and W are
        # proportional to 1 - z at kappa = 3/2, mu = 0).
        wm = mpmath.whitm(k, m, zz, zeroprec=ZEROPREC)
        dm = mpmath.diff(lambda t: mpmath.whitm(k, m, t, zeroprec=ZEROPREC), zz)
        if whittaker_w_degenerate(k, m, zz) is None:
            ww = mpmath.whitw(k, m, zz)
            dw = mpmath.diff(lambda t: mpmath.whitw(k, m, t), zz)
        else:
            ww = whittaker_w_degenerate(k, m, zz)
            dw = mpmath.diff(lambda t: whittaker_w_degenerate(k, m, t), zz)
            try:
                agree(ww, mpmath.whitw(k, m, zz), f"W({kappa}, {mu}, {z}) Laguerre form",
                      rel=mpf(10) ** -25)
            except ValueError:
                pass  # whitw does not converge at the zeros of the polynomial
        # Wronskian W{M, W} = -Gamma(1+2mu)/Gamma(1/2+mu-kappa) (DLMF section 13.14)
        agree(wm * dw - dm * ww, -mpmath.gamma(1 + 2 * m) * mpmath.rgamma(mpf(1) / 2 + m - k),
              f"Wronskian M,W({kappa}, {mu}, {z})", rel=mpf(10) ** -25)
        rows.append([fmt_float(kappa), fmt_float(mu), fmt_float(z), fmt(wm), fmt(dm), fmt(ww), fmt(dw)])
    write("whittaker", "M_{kappa,mu}(z), W_{kappa,mu}(z) (DLMF 13.14) and their z-derivatives",
          ["kappa", "mu", "z", "m", "dm", "w", "dw"], rows)


def whittaker_near_terminating_table() -> None:
    """W at and next to kappa = mu + 1/2 + N, where it changes from one power of z to another at small z
    and oscillates at larger z."""
    points = [(7.0000000000000995, 3.5, 0.02), (7.000000000000001, 3.5, 0.02), (5.5000000000001, 3.0, 0.05),
              (8.5000000000001, 4.0, 0.01), (8.330380134562994, 7.830380137880858, 0.09515405269521031)]
    points += [(mu + 0.5 + order + d, mu, z) for mu in (0.0, 0.5, 2.0, 3.5, 2.7, 2.5000001) for order in (0, 1, 3)
               for d in (1e-13, -1e-8, 1e-4) for z in (0.01, 0.3, 4.0)]
    # Larger orders at moderate z, where W oscillates.
    points += [(24.93465402737456, 2.43465402737453, 6.595365051341462),
               (28.314143082420873, 0.8141430824208618, 29.08994554388662),
               (35.19862897602021, 7.698628976020285, 18.033126045087986)]
    points += [(mu + 0.5 + order + d, mu, z) for mu in (0.8, 2.5, 7.7) for order in (9, 16, 30)
               for d in (1e-13, -1e-9) for z in (6.0, 18.0, 45.0)]
    # Terminating series whose terms cancel.
    points += [(mu + 0.5 + order, mu, z) for mu in (0.0, 2.5, 8.0) for order in (16, 30) for z in (6.0, 18.0, 45.0)]
    rows = []
    for kappa, mu, z in points:
        k, m, zz = mpf(kappa), mpf(mu), mpf(z)
        w = mpmath.whitw(k, m, zz)
        dw = (mpf(1) / 2 - k / zz) * w - mpmath.whitw(k + 1, m, zz) / zz  # DLMF section 13.15
        wm = mpmath.whitm(k, m, zz)
        dm = (mpf(1) / 2 - k / zz) * wm + (mpf(1) / 2 + m + k) * mpmath.whitm(k + 1, m, zz) / zz
        agree(wm * dw - dm * w, -mpmath.gamma(1 + 2 * m) * mpmath.rgamma(mpf(1) / 2 + m - k),
              f"Wronskian M,W({kappa}, {mu}, {z})", rel=mpf(10) ** -20, absolute=mpf(10) ** -30 * abs(wm * dw))
        rows.append([fmt_float(kappa), fmt_float(mu), fmt_float(z), fmt(w), fmt(dw)])
    write("whittaker_near_terminating", "W_{kappa,mu}(z) and its z-derivative at and next to kappa = mu + 1/2 + N",
          ["kappa", "mu", "z", "w", "dw"], rows)


def whittaker_complex_tables() -> None:
    # The complex Wronskian can cancel far beyond the default 50 digits here.
    previous_dps = mpmath.mp.dps
    mpmath.mp.dps = 180
    rows = []
    cases = [((0.5, 0.2), (0.75, -0.1), (1.0, 2.0)), ((-1.0, 0.0), (1.5, 0.0), (2.0, -1.0)),
             ((0.0, 1.0), (0.5, 0.5), (0.5, 0.5)), ((2.0, -0.5), (0.3, 0.0), (5.0, 3.0)),
             ((0.0, 0.0), (0.5, 0.0), (-1.0, 1.0)), ((1.0, 0.0), (1.0, 0.0), (3.0, 0.0))]
    # W where its two M terms cancel: moderate z in every direction, and mu at and next to half-integers.
    cases += [(k, m, (r * math.cos(t), r * math.sin(t)))
              for k, m in (((0.3, 0.0), (0.7, 0.0)), ((0.0, 0.0), (1.0, 0.0)), ((-5.0, 0.0), (0.5, 0.0)),
                           ((0.3, 0.0), (1.500000000001, 0.0)), ((1.5, -0.8), (2.2, 0.6)))
              for r in (2.0, 10.0, 25.0, 40.0) for t in (0.0, 0.8, -1.5, 2.2, -3.0)]
    # M a polynomial times exp(-z/2) (kappa = 1, 3.5) or exp(z/2) (kappa = -1), on its decaying side and across.
    cases += [((k, 0.0), (m, 0.0), z) for k, m in ((1.0, 0.5), (3.5, 1.0), (-1.0, 0.5))
              for z in ((25.0, 96.82458365518542), (50.0, 193.64916731037084), (-8.0, 30.0), (-90.0, 10.0), (0.0, 40.0))]
    # M where the Kummer series has large complex terms, and both sides of the
    # point where the peak-term-to-value estimate starts selecting the stable path.
    cases += [((0.3, 0.0), (0.7, 0.0), z) for z in ((30.0, 95.0), (30.0, -95.0), (10.0, 30.0), (10.0, -30.0))]
    cases += [((0.3, 0.0), (0.7, 0.0), (real, sign * math.sqrt(400.0 - real * real)))
              for real in (13.06, 13.07, 13.08) for sign in (-1.0, 1.0)]
    # Exercise the large-|z| asymptotic branch on and away from the real axis.
    cases += [((0.3, 0.0), (0.7, 0.0), z) for z in ((400.0, 0.0), (200.0, 250.0))]
    # Large negative arguments where the formula is accurate and avoids radial propagation.
    cases += [((0.8444525669855167, sign * 3.704683245229406),
               (-29.22970424375834, -sign * 7.011393523060492),
               (-449.2217930660054, -sign * 61.68044084675845)) for sign in (-1.0, 1.0)]
    for kappa, mu, z in cases:
        k, m, zz = mpc(*kappa), mpc(*mu), mpc(*z)
        wm, ww = mpmath.whitm(k, m, zz), mpmath.whitw(k, m, zz)
        # DLMF section 13.15
        dm = (mpf(1) / 2 - k / zz) * wm + (mpf(1) / 2 + m + k) * mpmath.whitm(k + 1, m, zz) / zz
        dw = (mpf(1) / 2 - k / zz) * ww - mpmath.whitw(k + 1, m, zz) / zz
        wronskian = -mpmath.gamma(1 + 2 * m) * mpmath.rgamma(mpf(1) / 2 + m - k)
        if wronskian == 0:  # W is a multiple of M
            agree(wm * dw, dm * ww, f"Wronskian M,W({kappa}, {mu}, {z})", rel=mpf(10) ** -25)
        else:
            agree(wm * dw - dm * ww, wronskian, f"Wronskian M,W({kappa}, {mu}, {z})", rel=mpf(10) ** -25)
        rows.append([*map(fmt_float, (*kappa, *mu, *z)), *complex_cols(wm), *complex_cols(dm),
                     *complex_cols(ww), *complex_cols(dw)])
    write("whittaker_complex", "M_{kappa,mu}(z), W_{kappa,mu}(z) on the principal branch and their z-derivatives",
          ["kappa_re", "kappa_im", "mu_re", "mu_im", "z_re", "z_im", "m_re", "m_im", "dm_re", "dm_im",
           "w_re", "w_im", "dw_re", "dw_im"], rows, working_precision=180)
    mpmath.mp.dps = previous_dps


def whittaker_w_complex_large_tables() -> None:
    """W for larger parameters, where no single method is accurate everywhere."""
    rows = []
    for kappa, mu in (((20.3, 0.0), (8.0, 0.0)), ((34.3, 0.0), (10.0, 0.0)), ((11.5, -3.0), (6.2, 1.8)),
                      ((25.6, 0.0), (12.38, 0.0)), ((-20.0, 5.0), (12.5, 0.0)), ((30.0, 6.0), (-20.0, 2.0))):
        for z in ((0.1, 0.05), (-0.5, 0.2), (-3.0, 2.0), (2.0, -6.0), (15.0, 12.0)):
            k, m, zz = mpc(*kappa), mpc(*mu), mpc(*z)
            w = mpmath.whitw(k, m, zz)
            # DLMF section 13.15
            dw = (mpf(1) / 2 - k / zz) * w - mpmath.whitw(k + 1, m, zz) / zz
            # DLMF 13.14.3 and 13.3.22, with U from its expression in M next to integer 2 mu
            m1 = m + mpf(10) ** -30
            a, b = mpf(1) / 2 + m1 - k, 1 + 2 * m1
            with mpmath.workdps(120):
                u, up = [mpmath.gamma(1 - q) * mpmath.rgamma(p - q + 1) * mpmath.hyp1f1(p, q, zz)
                         + mpmath.gamma(q - 1) * mpmath.rgamma(p) * zz ** (1 - q)
                         * mpmath.hyp1f1(p - q + 1, 2 - q, zz) for p, q in ((a, b), (a + 1, b + 1))]
                scale = mpmath.exp(-zz / 2) * zz ** (m1 + mpf(1) / 2)
                w1, dw1 = scale * u, scale * (((m1 + mpf(1) / 2) / zz - mpf(1) / 2) * u - a * up)
            agree(w, w1, f"W({kappa}, {mu}, {z})", rel=mpf(10) ** -25)
            agree(dw, dw1, f"dW({kappa}, {mu}, {z})", rel=mpf(10) ** -25)
            rows.append([*map(fmt_float, (*kappa, *mu, *z)), *complex_cols(w), *complex_cols(dw)])
    write("whittaker_w_complex_large", "W_{kappa,mu}(z) on the principal branch and its z-derivative",
          ["kappa_re", "kappa_im", "mu_re", "mu_im", "z_re", "z_im", "w_re", "w_im", "dw_re", "dw_im"], rows)


# ----------------------------------------------------------------------------
# Coulomb wave functions


def coulomb_tables() -> None:
    rows = []
    for ell in [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]:
        for eta in [-50.0, -20.0, -5.0, -2.0, -0.5, 0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]:
            for rho in [1e-3, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 100.0, 300.0, 1000.0]:
                l, e, r = mpf(ell), mpf(eta), mpf(rho)
                f = mpmath.coulombf(l, e, r)
                g = mpmath.coulombg(l, e, r)
                if abs(g) > mpf(10) ** 300 or abs(f) < mpf(10) ** -300:
                    continue  # outside the f64 range
                df = mpmath.diff(lambda t: mpmath.coulombf(l, e, t), r)
                dg = mpmath.diff(lambda t: mpmath.coulombg(l, e, t), r)
                # Wronskian F'G - FG' = 1 (DLMF section 33.2)
                agree(df * g - f * dg, mpf(1), f"Wronskian F,G({ell}, {eta}, {rho})", rel=mpf(10) ** -25)
                rows.append([fmt_float(ell), fmt_float(eta), fmt_float(rho), fmt(f), fmt(g)])
    write("coulomb", "F_l(eta, rho), G_l(eta, rho) (DLMF 33.2); H+- = G +- i F",
          ["ell", "eta", "rho", "f", "g"], rows)

    rows = []
    for ell in [0.0, 1.0, 2.0, 5.0, 0.5]:
        for eta in [-5.0, -0.5, 0.0, 0.5, 2.0, 10.0]:
            rows.append([fmt_float(ell), fmt_float(eta), fmt(mpmath.coulombc(mpf(ell), mpf(eta)))])
    write("coulomb_normalization", "C_l(eta) = 2^l exp(-pi eta/2) |Gamma(l+1+i eta)| / Gamma(2l+2)",
          ["ell", "eta", "value"], rows)


def coulomb_low_order_tables() -> None:
    """F and G for -1 < ell < 0, mostly close to ell = -1."""
    points = [(ell, eta, rho) for ell in [-1 + 1e-14, -1 + 1e-12, -1 + 1e-8, -1 + 1e-6, -0.999, -0.9, -0.6, -0.2]
              for eta in [-3.0, -0.5, 0.0, 1e-9, 0.5, 4.0] for rho in [0.05, 0.7, 2.0, 11.0, 60.0]]
    # Two consecutive Taylor coefficients of the solutions vanish at ell = -1/2, eta = 1/2.
    points += [(-0.5 + d, 0.5 + e, rho) for d, e in ((0, 0), (1e-12, 0), (0, 1e-12), (1e-6, 0), (0, -1e-6))
               for rho in (0.05, 0.2, 0.4, 0.6)]
    rows = []
    for ell, eta, rho in points:
        l, e, r = mpf(ell), mpf(eta), mpf(rho)
        f = mpmath.coulombf(l, e, r)
        g = mpmath.coulombg(l, e, r)
        df = mpmath.diff(lambda t: mpmath.coulombf(l, e, t), r)
        dg = mpmath.diff(lambda t: mpmath.coulombg(l, e, t), r)
        agree(df * g - f * dg, mpf(1), f"Wronskian F,G({ell}, {eta}, {rho})", rel=mpf(10) ** -20)
        rows.append([fmt_float(ell), fmt_float(eta), fmt_float(rho), fmt(f), fmt(g)])
    write("coulomb_low_order", "F_l(eta, rho), G_l(eta, rho) (DLMF 33.2) for -1 < l < 0",
          ["ell", "eta", "rho", "f", "g"], rows)


def coulomb_h(ell, eta, rho, sign):
    """H+ (sign = 1) or H- (sign = -1) from DLMF 33.2.7, with W written as Tricomi's U."""
    lg = mpmath.loggamma
    sigma = (lg(ell + 1 + 1j * eta) - lg(ell + 1 - 1j * eta)) / 2j
    a, b, z = ell + 1 + sign * 1j * eta, 2 * ell + 2, -sign * 2j * rho
    phase = mpmath.exp(-sign * 1j * mpmath.pi * ell / 2 + mpmath.pi * eta / 2 + sign * 1j * sigma)
    return phase * mpmath.exp(-z / 2) * z ** (ell + 1) * mpmath.hyperu(a, b, z)


def coulomb_complex_tables() -> None:
    ells = [0.0, 0.5, 1.0, 1.0 + 1e-9, 2.0, 5.0, complex(0.4, 0.2)]
    etas = [0.0, complex(0.5, 0.1), 0.5, -1.2, 0.7, complex(-3.0, 0.5), 5.0]
    rhos = [complex(0.01, 0.002), complex(0.5, -0.1), 2.0, complex(2.0, 0.3), complex(5.0, -0.4),
            complex(3.0, 0.5), complex(1.0, 4.0), complex(12.0, 1.0), complex(12.0, -6.0), 40.0]
    rows = []
    for ell in ells:
        for eta in etas:
            for rho in rhos:
                l, e, r = mpmath.mpmathify(ell), mpmath.mpmathify(eta), mpmath.mpmathify(rho)
                f, g = mpmath.coulombf(l, e, r), mpmath.coulombg(l, e, r)
                waves = [coulomb_h(l, e, r, 1), coulomb_h(l, e, r, -1)]
                what = f"({ell}, {eta}, {rho})"
                scale = max(abs(f), abs(g))
                for wave, sign in zip(waves, (1, -1)):
                    agree(wave, g + sign * 1j * f, f"H{sign:+d}{what}", rel=mpf(10) ** -25,
                          absolute=mpf(10) ** -30 * scale)
                rows.append([fmt_float(part) for v in (ell, eta, rho)
                             for part in (complex(v).real, complex(v).imag)]
                            + [col for v in (f, g, *waves) for col in complex_cols(v)])
    write("coulomb_complex", "F_l, G_l and H+-_l = G +- i F at complex arguments (DLMF 33.2)",
          [f"{name}_{part}" for name in ("ell", "eta", "rho", "f", "g", "h_plus", "h_minus")
           for part in ("re", "im")], rows)


def coulomb_phi(ell, eta, rho):
    """phi_l(eta, rho) = (2 eta rho)^(l+1) e^(i rho) M(l+1+i eta, 2l+2, -2 i rho) / Gamma(2l+2).

    The regularized Kummer function is summed directly, so negative integer
    2l+2 (reached by l -> -l-1) needs no limit.
    """
    a, b, z = ell + 1 + 1j * eta, 2 * ell + 2, -2j * rho
    total, term, k = mpc(0), mpc(1), 0
    while True:
        contribution = term * mpmath.rgamma(b + k)
        total += contribution
        if k > abs(z) + 10 and abs(contribution) < abs(total) * mpf(10) ** (-DPS):
            break
        term *= (a + k) * z / (k + 1)
        k += 1
    return (2 * eta * rho) ** (ell + 1) * mpmath.expj(rho) * total


def coulomb_phi_dot(ell, eta, rho):
    """d phi_l / d l, from the series of `coulomb_phi` differentiated term by term.

    With c_k = (a)_k z^k / k!, a = l+1+i eta and b = 2l+2, the term
    c_k / Gamma(b+k) has l-derivative (dc_k/da) / Gamma(b+k) + 2 c_k (1/Gamma)'(b+k),
    where (1/Gamma)'(x) = -psi(x)/Gamma(x), and (-1)^n n! at x = -n.
    """
    a, b, z = ell + 1 + 1j * eta, 2 * ell + 2, -2j * rho

    def rgamma_prime(x):
        if x == mpmath.floor(x) and x <= 0:
            n = int(-x)
            return (-1) ** n * mpmath.factorial(n)
        return -mpmath.digamma(x) * mpmath.rgamma(x)

    value, derivative = mpc(0), mpc(0)
    term, term_d_a, k = mpc(1), mpc(0), 0
    while True:
        r, r_prime = mpmath.rgamma(b + k), rgamma_prime(b + k)
        value += term * r
        contribution = term_d_a * r + 2 * term * r_prime
        derivative += contribution
        if k > abs(z) + 10 and abs(contribution) < abs(derivative) * mpf(10) ** (-DPS) \
                and abs(term * r) < abs(value) * mpf(10) ** (-DPS):
            break
        term_d_a = (term_d_a * (a + k) + term) * z / (k + 1)
        term *= (a + k) * z / (k + 1)
        k += 1
    base = 2 * eta * rho
    return base ** (ell + 1) * mpmath.expj(rho) * (mpmath.log(base) * value + derivative)


def coulomb_psi_i(ell, eta, rho):
    """(psi, i) at integer or half-integer l, with d phi/dl evaluated two ways."""
    def dphi(order):
        numeric = mpmath.diff(lambda t: coulomb_phi(t, eta, rho), order)
        analytic = coulomb_phi_dot(order, eta, rho)
        agree(numeric, analytic, f"dphi/dl at ({order}, {eta}, {rho})", rel=mpf(10) ** -25)
        return analytic

    start = 0 if ell == int(ell) else mpf(1) / 2
    gamow = mpmath.fprod(1 + (start + j) ** 2 / eta**2 for j in range(int(ell - start) + 1))
    psi = gamow * dphi(ell) / 2 + dphi(-ell - 1) / 2
    # C_l(eta) Gamma(2l+2) written with log-gamma, as in the complex Rust code.
    normalization_gamma = mpmath.exp(ell * mpmath.log(2) - mpmath.pi * eta / 2
                                     + (mpmath.loggamma(ell + 1 + 1j * eta)
                                        + mpmath.loggamma(ell + 1 - 1j * eta)) / 2)
    return psi, normalization_gamma / (2 * eta) ** (ell + 1) * psi


def coulomb_auxiliary_tables() -> None:
    rows = []
    points = [(1.0, 0.5, 2.0), (1.0, 0.2, 1.5), (2.0, 1.2, 3.0), (0.0, 2.0, 0.7)]
    points += [(ell, eta, rho) for ell in (0.0, 1.0, 2.0, 4.0, 6.0)
               for eta in (0.5, -0.7, 2.0) for rho in (0.5, 2.0, 5.0)]
    points += [(ell, eta, rho) for ell in (0.5, 1.5, 3.5) for eta in (0.5, -0.7)
               for rho in (1.0, 4.0)]
    for ell, eta, rho in points:
        l, e, r = mpf(ell), mpf(eta), mpf(rho)
        phase = r - l * mpmath.pi / 2 - e * mpmath.log(2 * r) + mpmath.loggamma(mpc(l + 1, e)).imag
        aux_g = mpmath.digamma(mpc(l + 1, e)).real - mpmath.log(abs(e))
        psi, i_value = coulomb_psi_i(l, e, r)
        rows.append([fmt_float(ell), fmt_float(eta), fmt_float(rho), fmt(phase), fmt(aux_g),
                     *complex_cols(coulomb_phi_dot(l, e, r)),
                     *complex_cols(psi), *complex_cols(i_value)])
    write("coulomb_auxiliary",
          "phase = rho - l pi/2 - eta ln(2 rho) + arg Gamma(l+1+i eta); "
          "aux_g = Re psi(l+1+i eta) - ln|eta|; "
          "phi_dot = d phi_l/dl with phi_l = (2 eta rho)^(l+1) e^(i rho) M(l+1+i eta, 2l+2, -2 i rho) / Gamma(2l+2); "
          "psi = w_l(eta) phi_dot_l / 2 + phi_dot_{-l-1} / 2 with w_l = prod_j (1 + j^2/eta^2), "
          "j = 0, 1, ..., l or 1/2, 3/2, ..., l; "
          "i = C_l(eta) Gamma(2l+2) / (2 eta)^(l+1) psi",
          ["ell", "eta", "rho", "phase", "aux_g", "phi_dot_re", "phi_dot_im",
           "psi_re", "psi_im", "i_re", "i_im"], rows)

    rows = []
    for ell in (1.0, 2.0, 1.5):
        for eta in (complex(0.5, 0.2), complex(-0.7, 0.1)):
            for rho in (complex(1.2, 0.1), complex(2.0, -0.3)):
                e, r = mpc(eta), mpc(rho)
                psi, i_value = coulomb_psi_i(mpf(ell), e, r)
                rows.append([fmt_float(ell), fmt_float(eta.real), fmt_float(eta.imag),
                             fmt_float(rho.real), fmt_float(rho.imag),
                             *complex_cols(psi), *complex_cols(i_value)])
    write("coulomb_auxiliary_complex",
          "psi and i of coulomb_auxiliary at complex eta and rho; "
          "C_l(eta) Gamma(2l+2) = exp(l ln 2 - pi eta/2 + (lnGamma(l+1+i eta) + lnGamma(l+1-i eta))/2)",
          ["ell", "eta_re", "eta_im", "rho_re", "rho_im", "psi_re", "psi_im", "i_re", "i_im"], rows)


def coulomb_large_argument_table() -> None:
    """The functions built on M(a, b, z) where the terms of its power series cancel."""
    rows = []
    for ell, eta in ((0.0, 0.5), (0.0, -2.0), (1.0, 2.0), (2.5, 0.7), (6.0, -0.7), (0.0, 12.0)):
        for rho in (5.0, 10.0, 15.0, 20.0, 30.0, 38.0, 100.0):
            # The largest term of the series is about e^(2 rho) times the sum.
            with mp.workdps(DPS + int(rho)):
                l, e, r = mpf(ell), mpf(eta), mpf(rho)
                phi = coulomb_phi(l, e, r)
                f = mpmath.coulombf(l, e, r)
                norm = mpmath.coulombc(l, e) * mpmath.gamma(2 * l + 2) / mpc(2 * e) ** (l + 1)
                agree(f, norm * phi, f"F from phi({ell}, {eta}, {rho})", rel=mpf(10) ** -25)
                phi_dot = coulomb_phi_dot(l, e, r)
                agree(phi_dot, mpmath.diff(lambda t: coulomb_phi(t, e, r), l), f"phi_dot({ell}, {eta}, {rho})",
                      rel=mpf(10) ** -15)
                rows.append([fmt_float(ell), fmt_float(eta), fmt_float(rho), *complex_cols(f),
                             *complex_cols(phi), *complex_cols(phi_dot)])
    write("coulomb_large_argument", "F_l(eta, rho), and phi_l and phi_dot_l as in coulomb_auxiliary",
          ["ell", "eta", "rho", "f_re", "f_im", "phi_re", "phi_im", "phi_dot_re", "phi_dot_im"], rows)


def kummer_regularized_table() -> None:
    rows = []
    points = [(a, b, z)
              for a, b in ((0.7, 1.5), (2.3, 1.0), (-1.4, 3.0), (complex(1.0, 5.0), 4.0), (0.3, -2.0), (0.6, -1.5),
                           (3.0, 12.0))
              for z in (30j, -80j, complex(5.0, 40.0), complex(-20.0, 25.0), complex(2.0, -8.0), 85.0, -85.0, 150j)]
    # Large negative a, and a at and next to nonpositive integers.
    points += [(a, b, z)
               for a, b in ((complex(-23.4, 4.0), 47.4), (-26.2, 3.4), (-2.0 + 2.0**-45, -4.0), (-5.0 + 2.0**-43, -3.875),
                            (-4.0, -12.0 + 2.0**-46))
               for z in (complex(98.0, 22.0), complex(10.0, 0.75), 11j, complex(46.0, -18.0), complex(-1.5, -26.0))]
    for a, b, z in points:
        with mp.workdps(DPS + int(abs(z))):
            aa, bb, zz = mpmath.mpmathify(a), mpmath.mpmathify(b), mpmath.mpmathify(z)
            total, term, k = mpc(0), mpc(1), 0
            while True:
                contribution = term * mpmath.rgamma(bb + k)
                total += contribution
                if k > abs(z) + 10 and abs(contribution) < abs(total) * mpf(10) ** (-DPS):
                    break
                term *= (aa + k) * zz / (k + 1)
                k += 1
            if b <= 0 and b == int(b):  # DLMF 13.2.5
                n = 1 - int(b)
                check = mpmath.rf(aa, n) / mpmath.factorial(n) * zz**n * mpmath.hyp1f1(aa + n, n + 1, zz)
            else:
                check = mpmath.hyp1f1(aa, bb, zz) * mpmath.rgamma(bb)
            agree(total, check, f"M/Gamma({a}, {b}, {z})", rel=mpf(10) ** -25)
            rows.append([fmt_float(part) for v in (a, b, z) for part in (complex(v).real, complex(v).imag)]
                        + complex_cols(total))
    write("kummer_regularized", "M(a, b, z) / Gamma(b) (DLMF 13.2.4)",
          ["a_re", "a_im", "b_re", "b_im", "z_re", "z_im", "m_re", "m_im"], rows)


# ----------------------------------------------------------------------------
# Struve functions


def struve_h_minus_y(nu, x):
    """H_nu(x) - Y_nu(x) by the positive integral DLMF 11.5.2."""
    if (nu + mpf(0.5)) <= 0 and nu + mpf(0.5) == mpmath.floor(nu + mpf(0.5)):
        return mpf(0)
    integral = mpmath.quad(lambda t: mpmath.exp(-x * t) * (1 + t * t) ** (nu - mpf(0.5)),
                           [0, 1 / x, 1, mpmath.inf])
    return 2 * (x / 2) ** nu / (mpmath.sqrt(mpmath.pi) * mpmath.gamma(nu + mpf(0.5))) * integral


def struve_l_integral(nu, x):
    """L_nu(x) by DLMF 11.5.4 for nu > -1/2, and the recurrence DLMF 11.4.24
    downward from orders above -1/2 otherwise."""
    if nu > -mpf(0.5):
        integral = mpmath.quad(lambda t: mpmath.sinh(x * mpmath.cos(t)) * mpmath.sin(t) ** (2 * nu),
                               [0, mpmath.pi / 2])
        return 2 * (x / 2) ** nu / (mpmath.sqrt(mpmath.pi) * mpmath.gamma(nu + mpf(0.5))) * integral
    # L_nu = L_{nu+2} + 2(nu+1)/x L_{nu+1} + (x/2)^{nu+1} / (sqrt(pi) Gamma(nu+5/2)).
    return (struve_l_integral(nu + 2, x) + 2 * (nu + 1) / x * struve_l_integral(nu + 1, x)
            + (x / 2) ** (nu + 1) * mpmath.rgamma(nu + mpf(2.5)) / mpmath.sqrt(mpmath.pi))


def struve_tables() -> None:
    orders = [-2.5, -1.7, -1.0, -0.5, -0.3, 0.0, 0.25, 0.5, 1.0, 2.5, 10.0, 50.0]
    xs = [1e-3, 0.5, 2.0, 7.0, 15.0, 29.999999, 30.0, 30.000001, 35.0, 60.0, 100.0, 1e3]
    points = [(nu, x) for nu in orders for x in xs]
    # The series/integral switch x^2 = 8(nu + 3/2) beyond x = 30, and the tails.
    points += [(nu, x) for nu in (120.0, 300.0) for x in (30.0, 31.0, 34.0, 35.0, 49.0, 52.0, 200.0)]
    points += [(0.0, -3.0), (1.0, -3.0), (2.0, -40.0), (-1.0, -0.5)]
    # Next to the zeros of 1/Gamma(nu + 3/2). The integrals below are nearly
    # singular there, so the check is the direct sum.
    near_poles = [(pole + sign * distance, x) for pole in (-1.5, -2.5, -3.5, -4.5, -10.5)
                  for distance in (1e-4, 1e-8, 1e-12) for sign in (1, -1) for x in (0.5, 2.0, 15.0)]
    points += near_poles
    rows = []
    for nu, x in points:
        nn, xx = mpf(nu), mpf(x)
        h = mpmath.struveh(nn, xx)
        if (nu, x) in near_poles:
            agree(h, struve_series(nu, x, -1), f"struve_h({nu}, {x})", rel=mpf(10) ** -22)
        elif xx > 0:
            y = mpmath.bessely(nn, xx)
            if nn > -mpf(0.5) and abs(y) > mpf(10) ** 10 * abs(h):
                # H = Y + I cancels for x << nu; DLMF 11.5.1 does not.
                integral = mpmath.quad(lambda t: (1 - t * t) ** (nn - mpf(0.5)) * mpmath.sin(xx * t), [0, 1])
                other = 2 * (xx / 2) ** nn / (mpmath.sqrt(mpmath.pi) * mpmath.gamma(nn + mpf(0.5))) * integral
                agree(h, other, f"struve_h({nu}, {x}) by 11.5.1", rel=mpf(10) ** -20)
            else:
                agree(h, y + struve_h_minus_y(nn, xx), f"struve_h({nu}, {x})",
                      rel=mpf(10) ** -25, absolute=mpf(10) ** -30 * abs(y))
        lvalue = mpmath.struvel(nn, xx) if abs(x) < 700 else None
        if (nu, x) in near_poles:
            agree(lvalue, struve_series(nu, x, 1), f"struve_l({nu}, {x})", rel=mpf(10) ** -22)
        elif lvalue is not None and 0 < xx <= 100:
            agree(lvalue, struve_l_integral(nn, xx), f"struve_l({nu}, {x})", rel=mpf(10) ** -20)
        rows.append([fmt_float(nu), fmt_float(x), fmt(h),
                     fmt(lvalue) if lvalue is not None else "nan",
                     fmt_float(sc.struve(nu, x)), fmt_float(sc.modstruve(nu, x))])
    write("struve", "H_nu(x) (DLMF 11.2.1), L_nu(x) (DLMF 11.2.2); cross-checked by 11.5.2, "
          "11.5.4 and 11.4.24, or by direct summation next to the zeros of 1/Gamma(nu + 3/2); "
          "l = nan where L overflows binary64",
          ["nu", "x", "h", "l", "scipy_h", "scipy_l"], rows)


def struve_series(nu, x, sign):
    """H_nu(x) (sign -1) or L_nu(x) (sign 1) by direct summation of DLMF
    11.2.1 or 11.2.2, with the working precision raised until at least 90 bits
    survive the cancellation."""
    prec = 250
    while True:
        with mpmath.workprec(prec):
            shift, q = mpf(nu) + mpf(1.5), (mpf(x) / 2) ** 2
            # The first terms vanish at the poles of Gamma(k + nu + 3/2).
            k = int(1 - shift) if shift <= 0 and shift == mpmath.floor(shift) else 0
            term = (mpf(x) / 2) ** (2 * k + mpf(nu) + 1) * sign ** k
            term *= mpmath.rgamma(k + mpf(1.5)) * mpmath.rgamma(k + shift)
            total, largest = term, abs(term)
            while True:
                product = (k + shift) * (k + mpf(1.5))
                term *= sign * q / product
                total += term
                largest = max(largest, abs(term))
                if k + shift > 0 and product > 2 * q and abs(term) < mpmath.ldexp(largest, -prec):
                    break
                k += 1
            lost = int(mpmath.log(largest / abs(total), 2)) if total else prec
        if prec - lost > 90:
            return total
        prec += lost + 60


def struve_low_order_tables() -> None:
    """Orders around (1/2, 1], where the integrand of DLMF 11.5.1 has an
    algebraic singularity at the end point."""
    rows = []
    for nu in (0.51, 0.6, 0.75, 0.9, 0.99, 1.0, 1.01, 1.25):
        for x in (1.0, 7.498942093324562, 20.0, 60.0, 150.0):
            value = struve_series(nu, x, -1)
            agree(value, mpmath.struveh(mpf(nu), mpf(x)), f"struve_h({nu}, {x})", rel=mpf(10) ** -22)
            rows.append([fmt_float(nu), fmt_float(x), fmt(value), fmt_float(sc.struve(nu, x))])
    write("struve_low_order", "H_nu(x) (DLMF 11.2.1) by direct summation; cross-checked by mpmath's struveh",
          ["nu", "x", "h", "scipy_h"], rows)


def struve_large_order_tables() -> None:
    """Large orders of both signs: below, at and above x = |nu|, overflow included."""
    points = [(nu, x) for nu in (-10000.0, -3000.25, -1000.0, -316.22776601683796, -100.5, -40.3)
              for x in (0.3 * abs(nu), 0.8 * abs(nu), abs(nu), 1.3 * abs(nu))]
    points += [(-316.22776601683796, x) for x in (158.48931924611142, 630.957344480193, 2500.0)]
    points += [(-10000.0, x) for x in (158.48931924611142, 2511.88643150958)]
    points += [(nu, x) for nu in (400.3, 1000.0, 5000.0, 10000.0) for x in (0.4 * nu, 0.7 * nu, nu, 1.5 * nu)]
    points += [(-12.3, 30.0), (-25.75, 14.0), (-7.2, 100.0), (-2.6, 45.0), (-1.7, 60.0)]
    rows = []
    for nu, x in points:
        values = []
        for sign, check in ((-1, mpmath.struveh), (1, mpmath.struvel)):
            value = struve_series(nu, x, sign)
            if abs(nu) < 500 and x < 200:
                agree(value, check(mpf(nu), mpf(x)), f"struve({nu}, {x})", rel=mpf(10) ** -22)
            overflow = abs(value) > mpf(sys.float_info.max)
            values.append(("inf" if value > 0 else "-inf") if overflow else fmt(value))
        rows.append([fmt_float(nu), fmt_float(x), *values,
                     fmt_float(sc.struve(nu, x)), fmt_float(sc.modstruve(nu, x))])
    write("struve_large_order", "H_nu(x) (DLMF 11.2.1), L_nu(x) (DLMF 11.2.2) by direct summation; "
          "cross-checked by mpmath's struveh and struvel for |nu| < 500; inf where binary64 overflows",
          ["nu", "x", "h", "l", "scipy_h", "scipy_l"], rows)


# ----------------------------------------------------------------------------
# Mathieu functions


def mathieu_solve(even: bool, m: int, q, extra: int = 40):
    """Characteristic value and Fourier coefficients (wavenumbers, coefficients)
    from the tridiagonal recurrence DLMF 28.4.5-28.4.8, by Sturm bisection and
    inverse iteration at working precision; normalized and signed as in
    DLMF 28.2(vi) (ce_m(0) > 0, se_m'(0) > 0, or the equivalent at pi/2)."""
    p = m % 2
    first, index = (p, m // 2) if even else ((1 if p else 2), (m - 1) // 2)
    size = index + extra + int(6 * mpmath.sqrt(abs(q))) + 20
    ks = [2 * i + first for i in range(size)]
    diag = [mpf(k) ** 2 for k in ks]
    off = [mpf(q)] * (size - 1)
    if p:
        diag[0] += q if even else -q
    if even and not p:
        off[0] *= mpmath.sqrt(2)

    def below(x):
        count, pivot = 0, mpf(1)
        for i in range(size):
            pivot = diag[i] - x - (off[i - 1] ** 2 / pivot if i else 0)
            if pivot == 0:
                pivot = -mpf(10) ** (-DPS * 2)
            count += pivot < 0
        return count

    lo = min(diag[i] - (abs(off[i - 1]) if i else 0) - (abs(off[i]) if i + 1 < size else 0) for i in range(size))
    hi = max(diag[i] + (abs(off[i - 1]) if i else 0) + (abs(off[i]) if i + 1 < size else 0) for i in range(size))
    while hi - lo > mpf(10) ** (-DPS + 5) * max(1, abs(lo)):
        mid = (lo + hi) / 2
        if below(mid) > index:
            hi = mid
        else:
            lo = mid
    a = (lo + hi) / 2
    shifted = [d - a - mpf(10) ** (-DPS + 10) for d in diag]

    def solve(rhs):
        # Thomas algorithm; at DPS digits its rounding stays far below the
        # checks (Mathieu's equation, normalization) applied to the result.
        cp, dp = [mpf(0)] * size, [mpf(0)] * size
        for i in range(size):
            denominator = shifted[i] - (off[i - 1] * cp[i - 1] if i else 0)
            cp[i] = off[i] / denominator if i + 1 < size else 0
            dp[i] = (rhs[i] - (off[i - 1] * dp[i - 1] if i else 0)) / denominator
        out = [mpf(0)] * size
        for i in reversed(range(size)):
            out[i] = dp[i] - (cp[i] * out[i + 1] if i + 1 < size else 0)
        return out

    v = [mpf(1)] * size
    for _ in range(3):
        v = solve(v)
        norm = mpmath.sqrt(sum(t * t for t in v))
        v = [t / norm for t in v]
    c = list(v)
    if even and not p:
        c[0] /= mpmath.sqrt(2)

    def series(x, derivative):
        total = mpf(0)
        for k, ck in zip(ks, c):
            if even:
                total += ck * (-k * mpmath.sin(k * x) if derivative else mpmath.cos(k * x))
            else:
                total += ck * (k * mpmath.cos(k * x) if derivative else mpmath.sin(k * x))
        return total

    n = m // 2
    half = mpmath.pi / 2
    if even:
        at_zero = series(0, False)
        at_half = (-1) ** n * series(half, False) if not p else (-1) ** (n + 1) * series(half, True)
    else:
        at_zero = series(0, True)
        at_half = (-1) ** n * series(half, False) if p else (-1) ** n * series(half, True)
    sign = mpmath.sign(at_zero if abs(at_zero) >= abs(at_half) else at_half)
    # The conditions at 0 and at pi/2 are equivalent; both must hold when
    # both are resolved.
    if min(abs(at_zero), abs(at_half)) > mpf(10) ** -30 and mpmath.sign(at_zero) != mpmath.sign(at_half):
        raise RuntimeError(f"mathieu sign conditions disagree: {even} {m} {q}")
    # `series` reads `c`, so the sign is applied to the coefficients only.
    c[:] = [sign * ck for ck in c]
    return a, ks, c, series


def mathieu_tables(boundaries_only: bool = False) -> None:
    orders = [0, 1, 2, 3, 5, 10, 25]
    qs = [-1000.0, -50.0, -2.5, -1e-3, 0.0, 1e-3, 0.7, 2.5, 10.0, 50.0, 250.0, 1000.0]
    xs = [0.0, 0.37, 1.2, 1.5, 2.9, 7.5]
    modes = [
        (even, m, q) for even in (True, False) for m in orders
        if even or m != 0 for q in qs
    ]
    name = "mathieu"
    if boundaries_only:
        # At |q| = 6.25 the prefix-size cutoff can switch for index 10.
        qs = [6.25 - 1e-10, 6.25, 6.25 + 1e-10]
        modes = [(even, m, q) for even, m in ((True, 20), (False, 21)) for q in qs]
        modes += [(True, 18, 19.0), (False, 23, -19.0), (True, 0, 750.0)]
        xs = [0.37, 1.2]
        name = "mathieu_initial_bracket"
    rows = []
    for even, m, q in modes:
        a, ks, c, f = mathieu_solve(even, m, mpf(q))
        # Truncation: a larger matrix gives the same value.
        a2 = mathieu_solve(even, m, mpf(q), extra=80)[0]
        agree(a, a2, f"mathieu a {even} {m} {q} truncation", rel=mpf(10) ** -30)
        # Normalization: the integral of the square over a period is pi.
        if abs(q) <= 50:
            norm = mpmath.quad(lambda x: f(x, False) ** 2, mpmath.linspace(0, 2 * mpmath.pi, 9))
            agree(norm, mpmath.pi, f"mathieu norm {even} {m} {q}", rel=mpf(10) ** -25)
        for x in xs:
            xx = mpf(x)
            value, deriv = f(xx, False), f(xx, True)
            # Mathieu's equation, by differentiating the derivative series.
            second = mpmath.diff(lambda t: f(t, True), xx)
            residual = second + (a - 2 * q * mpmath.cos(2 * xx)) * value
            scale = abs(a) + 2 * abs(q) + max(ks[:len(ks) // 2]) ** 2
            agree(residual, mpf(0), f"mathieu ode {even} {m} {q} {x}", absolute=mpf(10) ** -25 * scale)
            fn = sc.mathieu_cem if even else sc.mathieu_sem
            sv, sd = fn(m, q, x * 180 / math.pi)
            sa = (sc.mathieu_a if even else sc.mathieu_b)(m, q)
            rows.append([str(int(not even)), str(m), fmt_float(q), fmt_float(x), fmt(a),
                         fmt(value), fmt(deriv), fmt_float(sa), fmt_float(sv), fmt_float(sd)])
    write(name, "characteristic values a_m(q), b_m(q) and ce_m(x,q), se_m(x,q) with "
          "x-derivatives (DLMF 28.2, 28.4); odd = 0 for ce/a, 1 for se/b; cross-checked by "
          "a larger truncation, the normalization integral and Mathieu's equation",
          ["odd", "m", "q", "x", "characteristic", "value", "derivative",
           "scipy_characteristic", "scipy_value", "scipy_derivative"], rows)


def mathieu_initial_bracket_tables() -> None:
    mathieu_tables(boundaries_only=True)


# ----------------------------------------------------------------------------
# Jahnke-Emden lambda function


def jahnke_emden_tables() -> None:
    orders = [-2.5, -1.5, -0.7, -0.5, 0.0, 0.5, 1.0, 2.3, 10.0, 50.0, 200.0]
    xs = [1e-8, 0.1, 1.0, 2.4, 5.0, 10.0, 30.0, 100.0, 250.0, 1e3, 1e5]
    points = [(nu, x) for nu in orders for x in xs] + [(1.0, -3.0), (0.5, -10.0), (-0.7, -1e3)]
    rows = []
    for nu, x in points:
        nn, xx = mpf(nu), mpf(x)
        b = nn + 1
        value = mpmath.hyp0f1(b, -xx * xx / 4)
        deriv = -xx / (2 * b) * mpmath.hyp0f1(b + 1, -xx * xx / 4)
        # Bessel form, with a cancellation-free absolute scale near zeros of J.
        ax = abs(xx)
        prefactor = mpmath.gamma(b) * (2 / ax) ** nn
        agree(value, prefactor * mpmath.besselj(nn, ax), f"lambda({nu}, {x})",
              rel=mpf(10) ** -25, absolute=mpf(10) ** -30 * abs(prefactor))
        agree(deriv, -mpmath.sign(xx) * prefactor * mpmath.besselj(nn + 1, ax),
              f"lambda'({nu}, {x})", rel=mpf(10) ** -25, absolute=mpf(10) ** -30 * abs(prefactor))
        scipy_value = scipy_deriv = float("nan")
        if nu >= 0 and x > 0:
            vl, dl = sc.lmbda(nu, x)
            scipy_value, scipy_deriv = float(vl[-1]), float(dl[-1])
        rows.append([fmt_float(nu), fmt_float(x), fmt(value), fmt(deriv),
                     fmt_float(scipy_value), fmt_float(scipy_deriv)])
    write("jahnke_emden", "Lambda_nu(x) = 0F1(; nu+1; -x^2/4) = Gamma(nu+1) (2/x)^nu J_nu(x), "
          "and its x-derivative; cross-checked by the Bessel form",
          ["nu", "x", "value", "derivative", "scipy", "scipy_derivative"], rows)


TABLES = {
    "clausen": clausen_tables,
    "fermi_dirac": fermi_dirac_tables,
    "bose_einstein": bose_einstein_tables,
    "debye": debye_tables,
    "debye_large_order": debye_large_order_tables,
    "dawson": dawson_tables,
    "voigt": voigt_tables,
    "fresnel": fresnel_tables,
    "marcum_q": marcum_q_tables,
    "marcum_q_tiny": marcum_q_tiny_table,
    "marcum_q_large_order": marcum_q_large_order_table,
    "parabolic_cylinder": parabolic_cylinder_tables,
    "whittaker": whittaker_tables,
    "whittaker_complex": whittaker_complex_tables,
    "whittaker_near_terminating": whittaker_near_terminating_table,
    "whittaker_w_complex_large": whittaker_w_complex_large_tables,
    "coulomb": coulomb_tables,
    "coulomb_low_order": coulomb_low_order_tables,
    "coulomb_complex": coulomb_complex_tables,
    "coulomb_auxiliary": coulomb_auxiliary_tables,
    "coulomb_large_argument": coulomb_large_argument_table,
    "kummer_regularized": kummer_regularized_table,
    "mathieu": mathieu_tables,
    "mathieu_initial_bracket": mathieu_initial_bracket_tables,
    "struve": struve_tables,
    "struve_low_order": struve_low_order_tables,
    "struve_large_order": struve_large_order_tables,
    "jahnke_emden": jahnke_emden_tables,
}


def main() -> None:
    """Generate the tables named on the command line, or all of them."""
    names = sys.argv[1:] or list(TABLES)
    for name in names:
        TABLES[name]()


if __name__ == "__main__":
    main()
