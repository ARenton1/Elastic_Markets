"""EXPLORATORY: does the market come back along the path it went out on?

Same warning as script 04: the quantities here are DEFINED, not derived from the
harmonic model. We plot cumulative signed shock (signed dollar volume) against
cumulative displacement (the cumulative index move) across one full
drawdown-and-recovery cycle.

A perfectly elastic material traces the same path out and back, and the loop
closes with zero area. Anything else means some of the work done on the way out
did not come back -- in a solid that is energy lost to heat, in a market it is
whatever part of the shock turned out to be permanent. The enclosed area is the
size of that gap.

The area is measured with the shoelace formula (Eq. 26), four lines of
arithmetic with no library involved, and calibrated against an ellipse of known
area pi*a*b before being pointed at market data.

Writes results/hysteresis.csv.
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import data as market_data  # noqa: E402
import synthetic  # noqa: E402

CYCLES = [("2007-10-01", "2010-12-31", "2008 drawdown and recovery"),
          ("2020-01-02", "2020-12-31", "Covid crash and recovery")]


def shoelace_area(x, y):
    """Enclosed area of a closed polygon (Eq. 26).

    Each term is twice the signed area of the triangle made by the origin and
    one edge; the signs cancel everywhere except inside the loop. The last point
    is joined back to the first with np.roll, which is what "closed" means here.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    return float(abs(cross.sum()) / 2.0)


def rescale_to_unit(values):
    """Squash a series onto [0, 1] using its own range.

    Cumulative dollar volume is in billions and cumulative returns are in
    fractions of a percent, so the raw enclosed area would be meaningless and
    dominated by units. Rescaling both axes makes the area a dimensionless
    number between 0 and 1 that can be compared across cycles.
    """
    values = np.asarray(values, dtype=float)
    span = values.max() - values.min()
    if span == 0:
        return np.zeros_like(values)
    return (values - values.min()) / span


def market_cycle_path(dataset, start, end):
    """Cumulative signed shock and cumulative displacement over one cycle.

    The shock is signed by the direction of the day's index move, so selling
    pressure and buying pressure push the path in opposite directions. Without
    the sign, the cumulative shock would only ever increase and no loop could
    ever form.
    """
    returns = dataset["returns"].loc[start:end]
    prices = dataset["prices"].reindex(returns.index)
    volumes = dataset["volumes"].reindex(returns.index)

    index_move = returns.mean(axis=1)  # equal-weight index, as in script 04
    dollar_volume = (prices * volumes).sum(axis=1) / 1e9

    shock = np.sign(index_move) * dollar_volume
    return shock.cumsum(), index_move.cumsum()


def cycle_row(label, shock, displacement):
    """One row of the hysteresis table, on rescaled axes."""
    x = rescale_to_unit(shock)
    y = rescale_to_unit(displacement)

    # How far the end of the path sits from its start, in the same rescaled
    # units. A loop that never returns is not hysteresis, it is a trend, and
    # this column is what tells the two apart.
    closure_gap = float(np.hypot(x[-1] - x[0], y[-1] - y[0]))
    return {"cycle": label, "n_days": len(x), "enclosed_area": shoelace_area(x, y),
            "closure_gap": closure_gap}


def plot_cycles(paths, label, path):
    """One panel per cycle: the loop, with start and end marked."""
    figure, axes = plt.subplots(1, len(paths), figsize=(5.6 * len(paths), 4.8),
                                squeeze=False)
    for axis, (name, x, y) in zip(axes[0], paths):
        axis.plot(x, y, linewidth=1.0)
        axis.scatter([x[0]], [y[0]], color="green", zorder=3, label="start")
        axis.scatter([x[-1]], [y[-1]], color="red", zorder=3, label="end")
        axis.set_xlabel("cumulative signed shock (rescaled)")
        axis.set_ylabel("cumulative displacement (rescaled)")
        axis.set_title(name)
        axis.legend()

    figure.suptitle("hysteresis loops, %s" % label)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)
    print("  figure -> %s" % path)


def run_synthetic():
    """Calibration: an ellipse whose area we already know."""
    a, b = 1.0, 0.5
    x, y = synthetic.ellipse_loop(a=a, b=b)
    measured = shoelace_area(x, y)
    true_area = np.pi * a * b
    relative_error = abs(measured - true_area) / true_area
    print("  ellipse with a=%.2f b=%.2f: true area pi*a*b = %.6f, shoelace = %.6f"
          % (a, b, true_area, measured))
    print("  relative error = %.2e (the small gap is the polygon vs the curve)"
          % relative_error)

    rows = [{"cycle": "synthetic ellipse (known area)", "n_days": len(x),
             "enclosed_area": measured, "closure_gap": 0.0}]
    path = os.path.join(ROOT, "results", "hysteresis_synthetic.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    print("  table -> %s" % path)
    plot_cycles([("ellipse, area = pi*a*b", x, y)], "synthetic",
                os.path.join(ROOT, "figures", "05_hysteresis_synthetic.png"))


def run_real():
    """The two market cycles."""
    dataset = market_data.load_real_returns()
    rows = []
    paths = []
    for start, end, label in CYCLES:
        shock, displacement = market_cycle_path(dataset, start, end)
        rows.append(cycle_row(label, shock, displacement))
        paths.append((label, rescale_to_unit(shock), rescale_to_unit(displacement)))
        print("  %-30s area = %.3f, closure gap = %.3f over %d days"
              % (label, rows[-1]["enclosed_area"], rows[-1]["closure_gap"],
                 rows[-1]["n_days"]))

    path = os.path.join(ROOT, "results", "hysteresis.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    print("  table -> %s" % path)
    plot_cycles(paths, "real", os.path.join(ROOT, "figures", "05_hysteresis.png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--real", action="store_true")
    args = parser.parse_args()
    if not args.synthetic and not args.real:
        args.synthetic = True

    if args.synthetic:
        print("=" * 70 + "\nSYNTHETIC LOOP (area known in advance)\n" + "=" * 70)
        run_synthetic()

    if args.real:
        print("\n" + "=" * 70 + "\nREAL DATA (definitions are choices -- see docstring)\n" + "=" * 70)
        os.chdir(ROOT)
        run_real()


if __name__ == "__main__":
    main()
