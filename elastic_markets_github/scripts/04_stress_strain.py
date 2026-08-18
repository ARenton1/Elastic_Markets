"""EXPLORATORY: how far does the market deform for a given amount of trading?

Read the warning before the numbers. Unlike scripts 01-03, the quantities here
are DEFINED, not derived. Nothing in Eq. 1-24 tells us what the "stress" on a
market is; we choose aggregate dollar volume because it is the obvious measure
of how hard the market is being pushed, and we choose the index displacement as
the "strain" because it is how far it moved. Those are modelling choices, and a
different sensible choice would give different numbers. Stress and strain here
are also jointly determined -- busy days and volatile days are the same days --
so none of this identifies a direction of causation.

What survives that caveat is worth keeping:

  * The effective modulus E_eff = stress/strain (Eq. 25) has a well-known
    reciprocal: 1/E_eff = |return| / dollar volume is the Amihud (2002)
    illiquidity ratio. Landing on a standard measure by a different route is a
    good sign that the quantity is real rather than invented.
  * Plotting the binned response against shock size shows where proportionality
    stops -- the YIELD POINT, past which deformation stops being recoverable.

Calibration first, as always: --synthetic runs the same machinery on a material
with a yield point we chose ourselves, so we can see whether it is found.

Writes results/stress_strain.csv.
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

N_BINS = 12
BASELINE_BINS = 4  # the calmest bins define "normal", proportional behaviour
ONSET_FACTOR = 1.05  # compliance this far above baseline = softening has begun
YIELD_FACTOR = 1.5  # compliance this many times the baseline counts as yielding


def market_stress_and_strain(dataset):
    """Aggregate dollar volume as stress, absolute index move as strain.

    The index is equal-weighted so that the "displacement" is a plain average of
    the same 40 nodes the network is built from, rather than a different,
    capitalisation-weighted object.

    Dollar volume uses the adjusted close, so historical dollar figures are in
    split-adjusted rather than contemporaneous dollars. That is fine here: only
    the ranking and relative size of stress matter, never its level.
    """
    returns = dataset["returns"]
    prices = dataset["prices"].reindex(returns.index)
    volumes = dataset["volumes"].reindex(returns.index)

    stress = (prices * volumes).sum(axis=1) / 1e9  # dollar volume, in $bn
    strain = returns.mean(axis=1).abs()  # size of the equal-weight index move
    keep = stress > 0  # a zero-volume row is a data gap, not a calm day
    return stress[keep], strain[keep]


def binned_response(stress, strain, n_bins=N_BINS):
    """Average the response inside equal-count bins of shock size.

    Binned averages rather than a fitted curve: a fit would impose the very
    shape (linear? quadratic?) that the experiment is supposed to reveal.
    """
    stress = np.asarray(stress)
    strain = np.asarray(strain)
    edges = np.quantile(stress, np.linspace(0.0, 1.0, n_bins + 1))
    labels = np.clip(np.digitize(stress, edges[1:-1]), 0, n_bins - 1)

    rows = []
    for b in range(n_bins):
        mask = labels == b
        mean_stress = float(stress[mask].mean())
        mean_strain = float(strain[mask].mean())
        rows.append({"bin": b, "n_days": int(mask.sum()),
                     "mean_stress": mean_stress, "mean_abs_strain": mean_strain,
                     "E_eff": mean_stress / mean_strain,  # Eq. 25
                     "amihud_1_over_E": mean_strain / mean_stress})
    return pd.DataFrame(rows)


def flag_yield_point(table, factor):
    """First bin whose compliance rises `factor` times above the calm baseline.

    A descriptive rule of thumb, deliberately not an estimator: compliance
    (strain per unit stress, i.e. 1/E_eff) is compared with its average over the
    calmest bins. Called twice -- once with a small factor to catch the ONSET of
    softening, once with a large one for an unambiguous yield -- because on the
    synthetic material the onset lands on the true yield point while the strict
    flag fires a bin later.
    """
    baseline = table["amihud_1_over_E"].head(BASELINE_BINS).mean()

    # Only look BEYOND the baseline bins. Those bins define the elastic region,
    # so letting one of them flag itself as the yield point would be circular.
    beyond = table.iloc[BASELINE_BINS:]
    exceeded = beyond[beyond["amihud_1_over_E"] > factor * baseline]
    if len(exceeded) == 0:
        return None, baseline
    return exceeded.iloc[0], baseline


def plot_stress_strain(stress, strain, table, yield_row, label, path):
    """Raw days in grey, binned averages on top, yield flag marked."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    axes[0].scatter(stress, strain, s=4, alpha=0.15, color="grey")
    axes[0].plot(table["mean_stress"], table["mean_abs_strain"], marker="o",
                 color="C0", label="binned average")
    if yield_row is not None:
        axes[0].axvline(yield_row["mean_stress"], color="red", linestyle="--",
                        label="yield flag")
    axes[0].set_xlabel("stress")
    axes[0].set_ylabel("strain (|index move|)")
    axes[0].set_title("response curve, %s" % label)
    axes[0].legend()

    axes[1].plot(table["mean_stress"], table["amihud_1_over_E"], marker="o")
    axes[1].set_xlabel("stress")
    axes[1].set_ylabel("compliance = strain/stress = 1/E_eff")
    axes[1].set_title("Amihud illiquidity by shock size")

    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)
    print("  figure -> %s" % path)


def run(stress, strain, label, suffix):
    """Bin, flag the yield point, save the table and the figure."""
    table = binned_response(stress, strain)
    onset_row, baseline = flag_yield_point(table, ONSET_FACTOR)
    yield_row, _ = flag_yield_point(table, YIELD_FACTOR)

    print(table.to_string(index=False))
    print("\n  baseline compliance (calmest %d bins) = %.4g" % (BASELINE_BINS, baseline))
    for name, row in [("softening onset", onset_row), ("yield flag", yield_row)]:
        if row is None:
            print("  no %s: the response stays proportional throughout" % name)
        else:
            print("  %-15s bin %2d, stress %.4g (compliance %.2fx baseline)"
                  % (name, row["bin"], row["mean_stress"],
                     row["amihud_1_over_E"] / baseline))

    path = os.path.join(ROOT, "results", "stress_strain%s.csv" % suffix)
    table.to_csv(path, index=False)
    print("  table -> %s" % path)
    plot_stress_strain(stress, strain, table, yield_row, label,
                       os.path.join(ROOT, "figures", "04_stress_strain%s.png" % suffix))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--real", action="store_true")
    args = parser.parse_args()
    if not args.synthetic and not args.real:
        args.synthetic = True

    if args.synthetic:
        print("=" * 70 + "\nSYNTHETIC MATERIAL (yield point set to 2.0 by hand)\n" + "=" * 70)
        stress, strain = synthetic.elastic_plastic_response(yield_stress=2.0)
        run(stress, strain, "synthetic", "_synthetic")

    if args.real:
        print("\n" + "=" * 70 + "\nREAL DATA (definitions are choices -- see docstring)\n" + "=" * 70)
        os.chdir(ROOT)
        stress, strain = market_stress_and_strain(market_data.load_real_returns())
        run(stress, strain, "real", "")


if __name__ == "__main__":
    main()
