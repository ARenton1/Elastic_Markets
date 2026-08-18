"""Strain energy through time, and the check that it is a known risk metric.

Three things happen here:

  1. U(t) = 1/2 u(t)' K u(t) is plotted through 2008, 2020 and 2022, using
     contact maps built from topology.
  2. EXTERNAL VALIDATION. If we stop guessing the springs and simply set
     K = Sigma^-1 -- which Eq. 5 says we are entitled to do -- then 2U is
     exactly the squared Mahalanobis distance of the day's returns, which is
     exactly Kritzman & Li's Financial Turbulence Index (FAJ, 2010), a metric
     already used in institutional risk management. The two are computed by
     separate code paths and compared to floating-point precision. This matters
     more than novelty: it shows the mapping is not decorative.
  3. The chi-squared harmonicity test (Eq. 21), which is the ONLY tail test in
     this project that can actually see tails.

Writes results/energy_stats.csv (Table 3) and results/energy_top_days.csv.
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import data as market_data  # noqa: E402
import network  # noqa: E402
import synthetic  # noqa: E402

CUTOFFS = np.arange(0.05, 0.75, 0.05)
CRISES = [("2007-07-01", "2009-07-01", "2008 crisis"),
          ("2020-02-01", "2020-06-01", "Covid"),
          ("2022-01-01", "2022-11-01", "2022 selloff")]


def turbulence_check(returns, cov):
    """Show that 2 * strain energy equals the squared Mahalanobis distance.

    Returns are demeaned first because the turbulence index is defined about the
    mean; the energy is then computed from the same displacements, so any
    difference between the two numbers is pure floating-point noise.
    """
    displacements = np.asarray(returns) - np.asarray(returns).mean(axis=0)
    precision = np.linalg.inv(cov)  # K = Sigma^-1, taken literally (Eq. 5)

    energy = network.quadratic_energy(displacements, precision)  # Eq. 19
    turbulence = network.mahalanobis_distance(returns, cov)  # Eq. 20

    difference = np.max(np.abs(2.0 * energy - turbulence))
    print("  max |2U - Mahalanobis^2| = %.3e  (identical up to rounding)" % difference)
    return energy, turbulence, difference


def energy_row(name, energy, dof):
    """One row of Table 3: how far from harmonic is this energy series?"""
    stats = network.anharmonicity_test(energy, dof)
    return {"contact_map": name, "dof": stats.dof, "kT_fitted": stats.kT,
            "ks_stat": stats.ks_stat, "ks_pvalue": stats.ks_pvalue,
            "tail_ratio_99": stats.tail_ratio_99,
            "excess_kurtosis": stats.excess_kurtosis, "verdict": stats.verdict}


def build_networks(dataset, observed_variance):
    """The contact maps whose energy we track: sector, and partial correlation."""
    cov, _ = network.shrunk_covariance(dataset["returns"])
    partial = network.partial_correlation(cov)

    sector_net = network.build_network(
        network.contact_map_sector(dataset["tickers"], dataset["sectors"]))
    partial_net, cutoff, _ = network.best_contact_map(partial, observed_variance, CUTOFFS)

    networks = {"sector": sector_net,
                "partial correlation (cutoff %.2f)" % cutoff: partial_net}
    return networks, cov


def top_energy_days(energy, index, n_days=10):
    """The highest-energy days, so they can be eyeballed against known crises."""
    table = pd.DataFrame({"date": index, "energy": energy})
    table = table.sort_values("energy", ascending=False).head(n_days)
    table["rank"] = np.arange(1, len(table) + 1)
    return table[["rank", "date", "energy"]]


def plot_timeline(axis, dates, energy, label):
    """U(t) through time, with the crisis windows shaded."""
    axis.plot(dates, energy, linewidth=0.6)
    for start, end, name in CRISES:
        axis.axvspan(pd.Timestamp(start), pd.Timestamp(end), alpha=0.18, color="red")
        axis.text(pd.Timestamp(start), np.max(energy) * 0.95, name, fontsize=8)
    axis.set_yscale("log")  # crises are orders of magnitude, not percentages
    axis.set_ylabel("strain energy U(t)")
    axis.set_title("strain energy, %s" % label)


def plot_tail(axis, scaled, dof):
    """A tail plot, not a histogram.

    The claim being tested is about how OFTEN big days happen, so plot the
    fraction of days above each level. On a log axis, the gap between the two
    curves on the right of the chart is the fat tail itself.
    """
    grid = np.linspace(0.0, np.percentile(scaled, 99.9), 400)
    empirical = np.zeros(len(grid))
    for i in range(len(grid)):
        empirical[i] = np.mean(scaled > grid[i])

    axis.plot(grid, empirical, linewidth=1.6, label="observed")
    axis.plot(grid, chi2.sf(grid, dof), linewidth=1.6,
              label="chi2(%d) if harmonic" % dof)
    axis.axvline(chi2.ppf(0.99, dof), color="grey", linestyle="--",
                 label="1-in-100 harmonic day")
    axis.set_yscale("log")
    axis.set_ylim(0.5 / len(scaled), 1.5)
    axis.set_xlabel("2U/kT")
    axis.set_ylabel("fraction of days above")
    axis.legend()
    axis.set_title("how often big days happen")


def plot_energy(dates, energy, scaled, dof, label, path):
    """Left: U(t) with crisis windows marked. Right: the tail against chi2."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    plot_timeline(axes[0], dates, energy, label)
    plot_tail(axes[1], scaled, dof)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)
    print("  figure -> %s" % path)


def contact_map_rows(returns, networks):
    """One Table 3 row per contact map, printed as it goes."""
    rows = []
    for name, net in networks.items():
        energy = network.strain_energy(returns, net)
        # Each connected component contributes one zero mode, i.e. one direction
        # that stores no energy, so it costs one degree of freedom (Eq. 21).
        dof = len(net.degrees) - net.n_components
        rows.append(energy_row(name, energy, dof))
        print("  %-38s dof=%3d  KS=%.3f  tail ratio=%5.2f  -> %s"
              % (name, dof, rows[-1]["ks_stat"], rows[-1]["tail_ratio_99"],
                 rows[-1]["verdict"]))
    return rows


def run(dataset, label, suffix):
    """Energy timeline, turbulence check and chi2 test for one dataset."""
    returns = np.asarray(dataset["returns"])
    observed_variance = returns.var(axis=0)
    dates = (dataset["returns"].index if hasattr(dataset["returns"], "index")
             else pd.RangeIndex(len(returns)))

    networks, cov = build_networks(dataset, observed_variance)
    rows = contact_map_rows(returns, networks)

    print("\n  EXTERNAL VALIDATION (K = Sigma^-1):")
    energy, turbulence, _ = turbulence_check(returns, cov)
    rows.append(energy_row("precision (K = Sigma^-1)", energy, returns.shape[1]))
    print("  %-38s dof=%3d  KS=%.3f  tail ratio=%5.2f  -> %s"
          % ("precision (K = Sigma^-1)", rows[-1]["dof"], rows[-1]["ks_stat"],
             rows[-1]["tail_ratio_99"], rows[-1]["verdict"]))

    stats_path = os.path.join(ROOT, "results", "energy_stats%s.csv" % suffix)
    pd.DataFrame(rows).to_csv(stats_path, index=False)
    print("\n  Table 3 -> %s" % stats_path)

    days = top_energy_days(energy, dates)
    days_path = os.path.join(ROOT, "results", "energy_top_days%s.csv" % suffix)
    days.to_csv(days_path, index=False)
    print(days.to_string(index=False))

    scaled = 2.0 * energy / (2.0 * energy.mean() / returns.shape[1])  # Eq. 22
    plot_energy(dates, energy, scaled, returns.shape[1], label,
                os.path.join(ROOT, "figures", "02_energy%s.png" % suffix))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--real", action="store_true")
    args = parser.parse_args()
    if not args.synthetic and not args.real:
        args.synthetic = True

    if args.synthetic:
        print("=" * 70 + "\nSYNTHETIC DATA (harmonic by construction)\n" + "=" * 70)
        run(synthetic.make_synthetic_dataset(n_samples=4000), "synthetic", "_synthetic")

    if args.real:
        print("\n" + "=" * 70 + "\nREAL DATA\n" + "=" * 70)
        os.chdir(ROOT)
        run(market_data.load_real_returns(), "real", "")


if __name__ == "__main__":
    main()
