# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0"]
# ///
"""Print the Chebyshev coefficient table used by fermi_dirac/half_integer.rs.

Run with mpmath 1.3.0. The coefficient sets use sampled values of the
unnormalized integral -Gamma(j + 1) Li_(j+1)(-exp(x)).
"""

from mpmath import mp

ORDERS = ("-0.5", "0.5", "1.5")
BOUNDARIES = (-1, 1, 3, 7, 15, 31)
NODES = 40


def coefficients(j, lo, hi):
    angles = [(k + mp.mpf("0.5")) * mp.pi / NODES for k in range(NODES)]
    midpoint = mp.mpf(lo + hi) / 2
    radius = mp.mpf(hi - lo) / 2

    def integral(x):
        return -mp.gamma(j + 1) * mp.re(mp.polylog(j + 1, -mp.exp(x)))

    values = [integral(midpoint + radius * mp.cos(angle)) for angle in angles]
    result = [
        mp.fsum(value * mp.cos(m * angle) for value, angle in zip(values, angles))
        * (1 if m == 0 else 2) / NODES
        for m in range(NODES)
    ]
    # The integral increases with x and |T_n| <= 1 on [-1, 1].
    budget = mp.mpf("2e-17") * integral(lo)
    tail = mp.mpf(0)
    while tail + abs(result[-1]) <= budget:
        tail += abs(result.pop())
    return result


def main():
    mp.dps = 60
    print("const COEFFICIENTS: [[&[f64]; 5]; 3] = [")
    for order in ORDERS:
        print(f"    [\n        // j = {order}")
        for lo, hi in zip(BOUNDARIES, BOUNDARIES[1:]):
            print(f"        &[\n            // [{lo}, {hi}]")
            for c in coefficients(mp.mpf(order), lo, hi):
                print(f"            {float(c)!r},")
            print("        ],")
        print("    ],")
    print("];")


if __name__ == "__main__":
    main()
