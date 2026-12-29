# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0"]
# ///
"""Print the coefficient tables used by fresnel/real.rs.

    uv run scripts/generate_fresnel_coefficients.py

SERIES_C and SERIES_S are the Taylor coefficients of C(x)/x and S(x)/x^3 in
x^4 (DLMF 7.6.4 and 7.6.6).

AUXILIARY_F and AUXILIARY_G approximate x f(x) and x^3 g(x), where f and g are
the auxiliary functions of DLMF 7.2.10 and 7.2.11, as functions of s = 1/x^2.
Interval i of INTERVALS covers i <= 2 INTERVALS s <= i + 1. On each, the
function is interpolated at NODES Chebyshev points, the Chebyshev expansion is
cut at degree DEGREE, and the result is written in powers of
t = 4 INTERVALS s - (2 i + 1), which runs over [-1, 1].
"""

from mpmath import mp, mpf

SERIES_TERMS = 15
INTERVALS = 16
NODES = 30
DEGREE = 9


def auxiliary(s):
    x = 1 / mp.sqrt(s)
    theta = mp.pi * x**2 / 2
    c = mpf(1) / 2 - mp.fresnelc(x)
    s = mpf(1) / 2 - mp.fresnels(x)
    f = s * mp.cos(theta) - c * mp.sin(theta)
    g = c * mp.cos(theta) + s * mp.sin(theta)
    return x * f, x**3 * g


def powers(values, angles):
    """Coefficients in t^0, ..., t^DEGREE of the truncated interpolant."""
    chebyshev = [
        mp.fsum(v * mp.cos(m * a) for v, a in zip(values, angles)) * (1 if m == 0 else 2) / NODES
        for m in range(NODES)
    ]
    tail = mp.fsum(abs(c) for c in chebyshev[DEGREE + 1:])
    assert tail < mpf("1e-16") * min(values), mp.nstr(tail / min(values), 5)
    result = [mpf(0)] * (DEGREE + 1)
    previous, current = [mpf(1)], [mpf(0), mpf(1)]
    for c in chebyshev[:DEGREE + 1]:
        for k, a in enumerate(previous):
            result[k] += c * a
        following = [mpf(0)] + [2 * a for a in current]
        for k, a in enumerate(previous):
            following[k] -= a
        previous, current = current, following
    return result


def print_rows(rows):
    for row in rows:
        print("    [")
        for c in row:
            print(f"        {float(c)!r},")
        print("    ],")


def main():
    mp.dps = 60
    for name, odd in (("SERIES_C", 0), ("SERIES_S", 1)):
        print(f"const {name}: [f64; {SERIES_TERMS}] = [")
        for k in range(SERIES_TERMS):
            n = 2 * k + odd
            print(f"    {float((-1) ** k * (mp.pi / 2) ** n / (mp.factorial(n) * (2 * n + 1)))!r},")
        print("];")

    angles = [(k + mpf("0.5")) * mp.pi / NODES for k in range(NODES)]
    tables = ([], [])
    for i in range(INTERVALS):
        samples = [auxiliary((2 * i + 1 + mp.cos(a)) / (4 * INTERVALS)) for a in angles]
        for table, values in zip(tables, zip(*samples)):
            table.append(powers(values, angles))
    for name, table in zip(("AUXILIARY_F", "AUXILIARY_G"), tables):
        print(f"const {name}: [[f64; {DEGREE + 1}]; {INTERVALS}] = [")
        print_rows(table)
        print("];")


if __name__ == "__main__":
    main()
