"""Tests. Run with `pytest tests/` or plainly with `python tests/test_pipeline.py`.

These are deliberately about the physics and the arithmetic, not about code
plumbing. The load-bearing one is test_machinery_recovers_true_graph: everything
else in this project is interpretation, that one is either right or wrong.
"""

import os
import sys

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import network  # noqa: E402
import synthetic  # noqa: E402

CUTOFFS = np.arange(0.05, 0.75, 0.05)


def upper_triangle(matrix):
    """The off-diagonal entries of a symmetric matrix, flattened once."""
    rows, cols = np.triu_indices_from(matrix, k=1)
    return matrix[rows, cols]


def test_boltzmann_identity():
    """Sampled returns really do have covariance kT * K+ (Eq. 5, Eq. 12).

    This is the identity the whole project stands on, so it is checked directly
    rather than assumed.
    """
    data = synthetic.make_synthetic_dataset(n_samples=20000, kT=1.0, seed=0)
    sample_cov = np.cov(np.asarray(data["returns"]).T)
    predicted_cov = data["kT"] * np.linalg.pinv(data["K_true"])

    rho = spearmanr(upper_triangle(sample_cov), upper_triangle(predicted_cov)).statistic
    assert rho > 0.95, "sampled covariance does not match kT*K+ (rho=%.3f)" % rho


def test_machinery_recovers_true_graph():
    """Handed the true graph, diag(K+) must rank the observed variances.

    THE load-bearing test. If this fails, no result on real data means anything,
    because the code cannot reproduce an answer it was given.
    """
    data = synthetic.make_synthetic_dataset(n_samples=4000, seed=0)
    observed_variance = np.asarray(data["returns"]).var(axis=0)

    net = network.build_network(data["adjacency"])
    score = network.score_network(net, observed_variance)
    assert score.rho_model > 0.90, "machinery check failed (rho=%.3f)" % score.rho_model


def test_partial_correlation_beats_correlation():
    """The Trap 1 fix has to earn its extra complexity, not just look clever.

    Plain correlation is a poor guide to which pairs share a spring: inverting a
    Laplacian couples everything to everything, so Sigma is dense. The precision
    matrix undoes exactly that coupling.
    """
    data = synthetic.make_synthetic_dataset(n_samples=4000, seed=0)
    observed_variance = np.asarray(data["returns"]).var(axis=0)
    cov, _ = network.shrunk_covariance(data["returns"])

    plain = network.sweep_cutoffs(network.correlation_from_covariance(cov),
                                  observed_variance, CUTOFFS)
    partial = network.sweep_cutoffs(network.partial_correlation(cov),
                                    observed_variance, CUTOFFS)

    best_plain = np.nanmax(plain["rho_model"])
    best_partial = np.nanmax(partial["rho_model"])
    print("  best rho: correlation %.3f vs partial correlation %.3f"
          % (best_plain, best_partial))
    assert best_partial > best_plain + 0.10


def test_null_mode_is_dropped():
    """The near-zero eigenvalue of Sigma must be truncated, not inverted (Trap 1).

    Without truncation the rigid-body direction (Eq. 10) becomes a huge
    eigenvalue of the precision matrix, every partial correlation turns negative
    and the recovered graph is empty -- a silent, plausible-looking failure.
    """
    data = synthetic.make_synthetic_dataset(n_samples=4000, seed=0)
    cov, _ = network.shrunk_covariance(data["returns"])

    eigenvalues = np.linalg.eigvalsh(cov)
    gap = eigenvalues[1] / eigenvalues[0]
    print("  spectral gap: %.3e vs %.3e (factor %.1f)"
          % (eigenvalues[0], eigenvalues[1], gap))
    assert gap > 5.0, "expected an obvious null mode, found none"

    untruncated = network.partial_correlation(cov, rtol=0.0, verbose=False)
    truncated = network.partial_correlation(cov, rtol=1e-2, verbose=False)
    assert np.all(upper_triangle(untruncated) < 0), "null mode should poison every pair"
    assert np.any(upper_triangle(truncated) > 0.10), "no springs survived truncation"


def test_isolated_nodes_are_dropped_not_zeroed():
    """A bead attached to nothing has unbounded fluctuation, not zero.

    pinvh reports zero for such a node, which would rank it as the calmest name
    in the market. Dropping it is the only honest option.
    """
    A, _ = synthetic.stochastic_block_model()
    n_original = len(A)
    padded = np.zeros((n_original + 1, n_original + 1))
    padded[:n_original, :n_original] = A  # last node is deliberately unconnected

    net = network.build_network(padded)
    assert len(net.degrees) == n_original
    assert n_original not in net.keep


def test_laplacian_has_exactly_one_zero_mode_when_connected():
    """The rigid-body mode is physics, not a numerical bug -- so pin it down.

    Translating every bead by the same amount stretches no spring, so K has one
    zero eigenvalue per connected component (Eq. 10).
    """
    A, _ = synthetic.stochastic_block_model()
    net = network.build_network(A)
    assert net.n_components == 1
    assert net.eigenvalues[0] < 1e-8 * net.eigenvalues[-1]
    assert net.eigenvalues[1] > 1e-6 * net.eigenvalues[-1]


def test_degree_control_undefined_on_regular_graph():
    """Equal-sized sectors make the sector map say nothing, and it must admit it.

    Two separate degeneracies show up in the same graph, and both must return
    nan rather than a number:
      * every node has the same DEGREE, so the degree control cannot rank;
      * every node sits in an IDENTICAL clique, so diag(K+) is the same for all
        of them and the model itself cannot rank either. Before this was
        handled, Spearman happily ranked the 1e-16 rounding differences between
        those identical values and reported a small, entirely fictional rho.
    """
    data = synthetic.make_synthetic_dataset(n_samples=2000, seed=0)
    observed_variance = np.asarray(data["returns"]).var(axis=0)

    A = network.contact_map_sector(data["tickers"], data["sectors"])
    net = network.build_network(A)
    score = network.score_network(net, observed_variance)
    assert np.isnan(score.rho_degree), "regular graph should give an undefined control"
    assert np.isnan(score.rho_model), "identical cliques cannot rank anything"


def test_variance_ranking_is_blind_to_fat_tails():
    """Guardrail: variance scores CANNOT see tails, and must not be 'fixed' to.

    A Student-t rescaled to unit variance has exactly the same covariance as a
    Gaussian -- fat tails live in the higher moments. Any future change that
    makes this test fail has smuggled a false result into the project.
    """
    gaussian = synthetic.make_synthetic_dataset(n_samples=4000, seed=0)
    student = synthetic.make_synthetic_dataset(n_samples=4000, df=3, seed=0)

    net = network.build_network(gaussian["adjacency"])
    rho_gaussian = network.score_network(net, np.asarray(gaussian["returns"]).var(axis=0))
    rho_student = network.score_network(net, np.asarray(student["returns"]).var(axis=0))

    print("  variance score: gaussian %.3f vs t(3) %.3f"
          % (rho_gaussian.rho_model, rho_student.rho_model))
    assert abs(rho_gaussian.rho_model - rho_student.rho_model) < 0.05


def test_energy_distribution_detects_fat_tails():
    """The right tail test is distributional: 2U/kT ~ chi2(dof) exactly (Eq. 21).

    Same data as the test above, where the variance score saw nothing.
    """
    net = network.build_network(synthetic.make_synthetic_dataset(n_samples=10)["adjacency"])
    dof = len(net.degrees) - net.n_components

    stats = {}
    for name, df in [("gaussian", None), ("t(3)", 3)]:
        data = synthetic.make_synthetic_dataset(n_samples=8000, df=df, seed=0)
        energy = network.strain_energy(data["returns"], net)
        stats[name] = network.anharmonicity_test(energy, dof)
        print("  %-8s KS=%.3f tail ratio=%.2f -> %s"
              % (name, stats[name].ks_stat, stats[name].tail_ratio_99, stats[name].verdict))

    assert stats["gaussian"].ks_stat < 0.05 and stats["gaussian"].tail_ratio_99 < 2.0
    assert stats["t(3)"].ks_stat > 0.10 and stats["t(3)"].tail_ratio_99 > 3.0


def main():
    """Run every test in this file and report, so pytest is optional."""
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    failures = 0
    for test in tests:
        print("\n%s" % test.__name__)
        try:
            test()
            print("  PASS")
        except AssertionError as error:
            failures += 1
            print("  FAIL: %s" % error)
    print("\n%d/%d tests passed" % (len(tests) - failures, len(tests)))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
