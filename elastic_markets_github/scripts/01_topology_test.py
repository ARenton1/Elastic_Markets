"""Headline experiment: does a contact map built from topology rank volatility?

Two questions are easy to conflate, so they are run and labelled separately:

  (A) MACHINERY -- hand the code the TRUE generating graph. Does diag(K+) rank
      the observed variances? This is arithmetic; it must give rho ~ 0.99.
  (B) RECOVERY  -- can a thresholded association matrix rediscover that graph
      from returns alone? This is statistics, and it is much harder.

On real data there is no true graph, so only (B) is available, plus the sector
contact map, which uses no price data at all.

Writes results/summary_results.csv (Table 1) and results/per_stock.csv (Table 2).
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")  # write PNGs on a machine with no display attached
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import data as market_data  # noqa: E402
import network  # noqa: E402
import synthetic  # noqa: E402

CUTOFFS = np.arange(0.05, 0.75, 0.05)
TRADING_DAYS = 252


def machinery_check(dataset, observed_variance):
    """(A) Score the true generating graph. Synthetic data only."""
    net = network.build_network(dataset["adjacency"])
    score = network.score_network(net, observed_variance)
    row = network.describe_network(net)
    row.update({"contact_map": "TRUE GRAPH (machinery)", "cutoff": np.nan,
                "rho_model": score.rho_model, "p_value": score.p_value,
                "rho_degree": score.rho_degree, "uplift": score.uplift})
    return row, net


def sector_check(dataset, observed_variance):
    """Score the sector contact map: same sector, therefore a spring."""
    A = network.contact_map_sector(dataset["tickers"], dataset["sectors"])
    net = network.build_network(A)
    score = network.score_network(net, observed_variance)
    row = network.describe_network(net)
    row.update({"contact_map": "sector", "cutoff": np.nan,
                "rho_model": score.rho_model, "p_value": score.p_value,
                "rho_degree": score.rho_degree, "uplift": score.uplift})
    return row, net


def per_stock_table(net, dataset, observed_variance):
    """Table 2: one row per name, so the result can be inspected by eye."""
    tickers = [dataset["tickers"][i] for i in net.keep]
    predicted = np.diag(net.K_pinv)  # Eq. 12, up to the unknown scale kT
    observed = np.asarray(observed_variance)[net.keep]

    table = pd.DataFrame({
        "ticker": tickers,
        "sector": [dataset["sectors"][t] for t in tickers],
        "degree": net.degrees.astype(int),
        "predicted_fluctuation": predicted,
        "observed_annual_vol": np.sqrt(observed * TRADING_DAYS),
    })
    # Rank 1 = most volatile on both sides, so the two ranks are comparable and
    # their difference is a readable "how wrong is the model for this name".
    table["predicted_rank"] = table["predicted_fluctuation"].rank(ascending=False).astype(int)
    table["observed_rank"] = table["observed_annual_vol"].rank(ascending=False).astype(int)
    table["rank_error"] = table["predicted_rank"] - table["observed_rank"]
    table = table.sort_values("observed_annual_vol", ascending=False)
    return table[["ticker", "sector", "degree", "predicted_fluctuation",
                  "predicted_rank", "observed_annual_vol", "observed_rank", "rank_error"]]


def plot_topology(sweeps, table, label, path):
    """Left: rho against cutoff. Right: predicted vs observed ranks."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    for name, sweep in sweeps.items():
        axes[0].plot(sweep["cutoff"], sweep["rho_model"], marker="o", label=name)
    axes[0].axhline(0.0, color="grey", linewidth=0.8)
    axes[0].set_xlabel("contact-map cutoff")
    axes[0].set_ylabel("Spearman rho (predicted vs observed)")
    axes[0].set_title("(B) recovery: %s" % label)
    axes[0].legend()

    axes[1].scatter(table["predicted_rank"], table["observed_rank"], s=22)
    limit = len(table) + 1
    axes[1].plot([0, limit], [0, limit], color="grey", linewidth=0.8)  # perfect ranking
    axes[1].set_xlabel("predicted rank (1 = most volatile)")
    axes[1].set_ylabel("observed rank")
    axes[1].set_title("best network, %s" % label)

    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)
    print("  figure -> %s" % path)


def recovery_check(returns, observed_variance):
    """(B) Sweep the cutoff for both association matrices and report the best."""
    cov, _ = network.shrunk_covariance(returns)
    matrices = {
        "correlation": network.correlation_from_covariance(cov),
        "partial correlation": network.partial_correlation(cov),
    }

    sweeps = {}
    for name, matrix in matrices.items():
        sweep = network.sweep_cutoffs(matrix, observed_variance, CUTOFFS)
        sweep.insert(0, "contact_map", name)
        sweeps[name] = sweep
        print("    %-20s best rho = %.3f at cutoff %.2f"
              % (name, sweep["rho_model"].max(),
                 sweep.loc[sweep["rho_model"].idxmax(), "cutoff"]))
    return matrices, sweeps


def report_sector_map(dataset, observed_variance):
    """(C) Score the sector map and explain the answer if it cannot rank."""
    row, _ = sector_check(dataset, observed_variance)
    print("    rho = %.3f over %d components" % (row["rho_model"], row["n_components"]))
    if not np.isfinite(row["rho_model"]):
        # Sectors of equal size make every component an identical clique, so
        # every node has an identical position in an identical piece of graph
        # and diag(K+) is the same number for all of them. The map is not weak
        # here, it is silent -- reporting nan is the only honest answer.
        print("    (nan: equal-sized sectors give identical cliques, so the map "
              "predicts the same fluctuation for every name and ranks nothing)")
    return row


def write_tables(rows, dataset, matrices, observed_variance, suffix):
    """Save Table 1 and Table 2, and return the per-stock table for plotting."""
    summary = pd.DataFrame(rows)[["contact_map", "cutoff", "n_nodes", "n_edges",
                                  "mean_degree", "n_components", "rho_model",
                                  "p_value", "rho_degree", "uplift"]]
    summary_path = os.path.join(ROOT, "results", "summary_results%s.csv" % suffix)
    summary.to_csv(summary_path, index=False)
    print("\n  Table 1 -> %s" % summary_path)

    # Table 2 uses the partial-correlation map at its best cutoff, i.e. the
    # single configuration the sweep says is the strongest candidate.
    net, cutoff, _ = network.best_contact_map(matrices["partial correlation"],
                                              observed_variance, CUTOFFS)
    table = per_stock_table(net, dataset, observed_variance)
    stock_path = os.path.join(ROOT, "results", "per_stock%s.csv" % suffix)
    table.to_csv(stock_path, index=False)
    print("  Table 2 -> %s (partial correlation, cutoff %.2f)" % (stock_path, cutoff))
    print(table.head(10).to_string(index=False))
    return table


def run(dataset, label, suffix):
    """Run every configuration for one dataset and write both tables."""
    returns = np.asarray(dataset["returns"])
    observed_variance = returns.var(axis=0)
    rows = []

    if "adjacency" in dataset:
        print("\n(A) MACHINERY: scoring the true generating graph")
        row, _ = machinery_check(dataset, observed_variance)
        rows.append(row)
        print("    rho = %.3f (this must be ~0.99 or the code is broken)"
              % row["rho_model"])

    print("\n(B) RECOVERY: thresholding an association matrix")
    matrices, sweeps = recovery_check(returns, observed_variance)
    for sweep in sweeps.values():
        rows.extend(sweep.to_dict("records"))

    print("\n(C) SECTOR MAP: no price data used to build the graph")
    rows.append(report_sector_map(dataset, observed_variance))

    table = write_tables(rows, dataset, matrices, observed_variance, suffix)
    plot_topology(sweeps, table, label,
                  os.path.join(ROOT, "figures", "01_topology%s.png" % suffix))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", help="run on the known graph")
    parser.add_argument("--real", action="store_true", help="run on downloaded prices")
    args = parser.parse_args()
    if not args.synthetic and not args.real:
        args.synthetic = True  # the safe default: no network access needed

    if args.synthetic:
        print("=" * 70 + "\nSYNTHETIC DATA (ground truth known)\n" + "=" * 70)
        run(synthetic.make_synthetic_dataset(n_samples=4000), "synthetic", "_synthetic")

    if args.real:
        print("\n" + "=" * 70 + "\nREAL DATA\n" + "=" * 70)
        os.chdir(ROOT)  # so the data/ cache is found wherever the script is run from
        run(market_data.load_real_returns(), "real", "")


if __name__ == "__main__":
    main()
