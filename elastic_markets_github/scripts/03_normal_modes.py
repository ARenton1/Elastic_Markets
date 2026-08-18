"""Normal modes of the market network: which way is it soft, which way is it stiff?

Eigendecomposing K (Eq. 17) splits the network into independent ways of
vibrating. A mode with a small eigenvalue is SOFT: it costs little energy, so it
is excited often and with large amplitude. A large eigenvalue is STIFF: that
shape barely moves. The participation ratio (Eq. 18) says how many stocks a mode
actually involves -- about 1 means the whole market moving together, about 1/N
means a single name vibrating on its own.

Honest framing: this overlaps heavily with PCA on the covariance matrix, and it
should -- Eq. 5 says the two matrices are the same object. What the elastic
version adds is not the decomposition but the ordering and the units: modes are
ranked by stiffness and their excitations are energies, which is what makes the
crisis comparison below meaningful.

Writes results/normal_modes.csv and results/mode_collectivity.csv.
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
import network  # noqa: E402
import synthetic  # noqa: E402

CUTOFFS = np.arange(0.05, 0.75, 0.05)
N_SOFT_MODES = 5  # how many soft modes count as "the collective ones"
WINDOWS = [("2006-01-01", "2007-06-30", "calm 2006-07"),
           ("2008-09-01", "2009-03-31", "crisis 2008-09"),
           ("2013-01-01", "2014-12-31", "calm 2013-14"),
           ("2020-02-01", "2020-06-30", "crisis Covid"),
           ("2022-01-01", "2022-10-31", "crisis 2022"),
           ("2023-06-01", "2024-12-31", "calm 2023-24")]


def mode_table(net, tickers):
    """One row per normal mode: stiffness, participation ratio, biggest movers."""
    labels = [tickers[i] for i in net.keep]
    rows = []
    for i in range(len(net.eigenvalues)):
        loadings = net.eigenvectors[:, i]
        biggest = np.argsort(-np.abs(loadings))[:3]
        rows.append({
            "mode": i,
            "eigenvalue": float(net.eigenvalues[i]),
            "participation_ratio": network.participation_ratio(loadings),
            "is_zero_mode": bool(i < net.n_components),
            "top_names": ", ".join(labels[j] for j in biggest),
        })
    return pd.DataFrame(rows)


def softest_mode_loadings(net, tickers, sectors):
    """Loadings of the softest mode that actually stores energy.

    Mode 0 (and any further zero modes) is the rigid-body translation, which is
    physics rather than information -- it just says the whole market can drift
    without stretching a single spring. The first mode after it is the softest
    real one.
    """
    index = net.n_components
    labels = [tickers[i] for i in net.keep]
    table = pd.DataFrame({
        "ticker": labels,
        "sector": [sectors[t] for t in labels],
        "loading": net.eigenvectors[:, index],
    })
    return table.sort_values("loading"), index


def modal_energy_share(returns, net, n_modes=N_SOFT_MODES):
    """Fraction of each day's strain energy carried by the softest modes.

    The energy splits cleanly across modes because they are orthogonal:
    U = sum_i 1/2 * lambda_i * (v_i . u)^2, so the shares are well defined.
    """
    displacements = np.asarray(returns)[:, net.keep]
    amplitudes = displacements @ net.eigenvectors  # projection onto each mode
    mode_energy = 0.5 * (amplitudes ** 2) * net.eigenvalues

    soft = slice(net.n_components, net.n_components + n_modes)
    total = mode_energy.sum(axis=1)
    return mode_energy[:, soft].sum(axis=1) / total


def window_collectivity(returns, cutoff, share):
    """Rebuild the network inside each window and see how collective it becomes.

    Short crisis windows hold few days for 40 names, so the covariance is noisy
    and Ledoit-Wolf shrinks it hard. The shrinkage intensity is reported for
    exactly that reason: it is the honest measure of how much to trust the row.

    `share` is the soft-mode energy share measured against the FULL-sample
    network, which is the cleaner of the two numbers here: it holds the springs
    fixed and asks only how the market chose to move inside the window.
    """
    rows = []
    for start, end, label in WINDOWS:
        window = returns.loc[start:end]
        cov, shrinkage = network.shrunk_covariance(window)
        partial = network.partial_correlation(cov, verbose=False)
        net = network.build_network(network.contact_map_correlation(partial, cutoff),
                                    verbose=False)
        if net is None:
            continue
        loadings = net.eigenvectors[:, net.n_components]
        rows.append({"window": label, "n_days": len(window), "shrinkage": shrinkage,
                     "n_edges": int(net.adjacency.sum() / 2),
                     "pr_softest_mode": network.participation_ratio(loadings),
                     "n_components": net.n_components,
                     "soft_energy_share": float(share.loc[start:end].mean())})
    return pd.DataFrame(rows)


def plot_modes(modes, loadings, mode_index, label, path):
    """Left: participation ratio against stiffness. Right: the softest mode."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.0))

    real_modes = modes[~modes["is_zero_mode"]]
    axes[0].scatter(real_modes["eigenvalue"], real_modes["participation_ratio"], s=20)
    axes[0].scatter(real_modes["eigenvalue"].iloc[0],
                    real_modes["participation_ratio"].iloc[0], s=90, color="red",
                    label="softest real mode")
    axes[0].set_xlabel("eigenvalue (stiffness)")
    axes[0].set_ylabel("participation ratio")
    axes[0].set_title("soft modes are collective, stiff modes are not (%s)" % label)
    axes[0].legend()

    colours = pd.factorize(loadings["sector"])[0]
    axes[1].barh(range(len(loadings)), loadings["loading"],
                 color=plt.cm.tab10(colours % 10))
    axes[1].set_yticks(range(len(loadings)))
    axes[1].set_yticklabels(loadings["ticker"], fontsize=7)
    axes[1].axvline(0.0, color="black", linewidth=0.8)
    axes[1].set_xlabel("loading")
    axes[1].set_title("mode %d loadings (colour = sector)" % mode_index)

    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)
    print("  figure -> %s" % path)


def report_windows(returns, cutoff, share, suffix):
    """Crisis-vs-calm comparison, which only means anything on dated real data."""
    if not (hasattr(returns, "index") and hasattr(returns.index, "year")):
        # Synthetic returns are stationary by construction: every day is drawn
        # from the same distribution, so there are no crisis windows to compare.
        print("\n  (no window comparison on synthetic data: it is stationary)")
        return

    print("\n  collectivity by window (crisis vs calm):")
    windows = window_collectivity(returns, cutoff, pd.Series(share, index=returns.index))
    windows_path = os.path.join(ROOT, "results", "mode_collectivity%s.csv" % suffix)
    windows.to_csv(windows_path, index=False)
    print(windows.to_string(index=False))
    print("  -> %s" % windows_path)


def run(dataset, label, suffix):
    """Mode table, softest-mode loadings and (real data only) crisis windows."""
    returns = dataset["returns"]
    observed_variance = np.asarray(returns).var(axis=0)

    cov, _ = network.shrunk_covariance(returns)
    partial = network.partial_correlation(cov)
    net, cutoff, _ = network.best_contact_map(partial, observed_variance, CUTOFFS)
    print("  network: partial correlation at cutoff %.2f, %d nodes, %d edges"
          % (cutoff, len(net.degrees), net.adjacency.sum() / 2))

    modes = mode_table(net, dataset["tickers"])
    modes_path = os.path.join(ROOT, "results", "normal_modes%s.csv" % suffix)
    modes.to_csv(modes_path, index=False)
    print("\n  softest and stiffest modes:")
    print(pd.concat([modes.head(4), modes.tail(3)]).to_string(index=False))
    print("  -> %s" % modes_path)

    loadings, mode_index = softest_mode_loadings(net, dataset["tickers"],
                                                 dataset["sectors"])
    share = modal_energy_share(returns, net)
    print("\n  softest %d modes hold %.1f%% of the average day's energy"
          % (N_SOFT_MODES, 100.0 * float(np.mean(share))))

    report_windows(returns, cutoff, share, suffix)
    plot_modes(modes, loadings, mode_index, label,
               os.path.join(ROOT, "figures", "03_normal_modes%s.png" % suffix))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--real", action="store_true")
    args = parser.parse_args()
    if not args.synthetic and not args.real:
        args.synthetic = True

    if args.synthetic:
        print("=" * 70 + "\nSYNTHETIC DATA\n" + "=" * 70)
        run(synthetic.make_synthetic_dataset(n_samples=4000), "synthetic", "_synthetic")

    if args.real:
        print("\n" + "=" * 70 + "\nREAL DATA\n" + "=" * 70)
        os.chdir(ROOT)
        run(market_data.load_real_returns(), "real", "")


if __name__ == "__main__":
    main()
