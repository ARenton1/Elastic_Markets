"""The elastic machinery: covariance -> contact map -> stiffness K -> K+ -> scores.

The whole project rests on one algebraic identity (Eq. 5):

    Sigma = kT * K^-1        i.e.   an inverse covariance matrix IS a stiffness matrix

so a covariance matrix and a spring network are the same object written two ways.
Every function below is one step along that chain. Equation numbers refer to
EXPLAINER.md, which derives each step in full.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import eigh, pinvh
from scipy.stats import chi2, kstest, kurtosis, spearmanr
from sklearn.covariance import LedoitWolf

# A graph eigenvalue this far below the largest one is treated as zero.
# Used only to COUNT zero modes (i.e. connected components), not to alter them.
ZERO_MODE_TOLERANCE = 1e-8


@dataclass
class Network:
    """Everything we need about one spring network, grouped for convenience."""

    adjacency: np.ndarray  # A, unweighted and symmetric
    keep: np.ndarray  # indices of the original nodes that survived
    degrees: np.ndarray  # number of springs on each surviving node
    K: np.ndarray  # stiffness matrix = graph Laplacian (Eq. 9)
    K_pinv: np.ndarray  # pseudo-inverse K+ (Eq. 11)
    eigenvalues: np.ndarray  # normal-mode stiffnesses (Eq. 17)
    eigenvectors: np.ndarray  # normal-mode shapes, one per column
    n_components: int  # number of disconnected pieces = number of zero modes


@dataclass
class Score:
    """Result of ranking predicted fluctuations against observed variance."""

    rho_model: float  # Spearman rho of diag(K+) vs observed variance
    p_value: float
    rho_degree: float  # the same, but using -degree as the predictor
    uplift: float  # rho_model - rho_degree: what the elasticity actually added


def shrunk_covariance(returns):
    """Ledoit-Wolf shrunk covariance (Eq. 8) plus the shrinkage intensity.

    Shrinkage is not a nicety here. The sample covariance of N names from T days
    is close to singular once N approaches T, and we INVERT this matrix
    downstream (Eq. 13). Inverting a near-singular matrix amplifies the noisiest
    directions the most, so the answer would be dominated by estimation error.
    """
    estimator = LedoitWolf().fit(np.asarray(returns))  # Eq. 7 shrunk into Eq. 8
    print("  Ledoit-Wolf shrinkage intensity delta = %.4f" % estimator.shrinkage_)
    return estimator.covariance_, float(estimator.shrinkage_)


def correlation_from_covariance(cov):
    """Rescale a covariance matrix to correlations, so a cutoff is scale-free."""
    sigma = np.sqrt(np.diag(cov))
    return cov / np.outer(sigma, sigma)


def partial_correlation(cov, rtol=1e-2, verbose=True):
    """Partial correlations from a spectrally truncated precision matrix.

    Why not plain correlation? Because Sigma = kT*K+ and inverting a Laplacian
    couples every node to every other, so Sigma is dense: correlations say
    little about which pairs actually share a spring. The precision matrix
    Theta = Sigma^-1 is proportional to K itself (Eq. 13), which is what we want.

    Why the truncation? A harmonic network has a zero mode (Eq. 10), so Sigma is
    genuinely singular. Shrinkage nudges that eigenvalue to a small positive
    number; inverting it plants an enormous eigenvalue along the uniform vector
    that swamps the real K, and then EVERY partial correlation comes out
    negative and the recovered graph is empty. Dropping eigenvalues below
    rtol * lambda_max removes that direction instead of inverting it (Eq. 15).
    """
    eigenvalues, eigenvectors = eigh(cov)
    keep = eigenvalues > rtol * eigenvalues.max()
    if verbose:
        print("  partial_correlation: dropped %d of %d near-null mode(s)"
              % (np.sum(~keep), len(eigenvalues)))

    precision = (eigenvectors[:, keep] / eigenvalues[keep]) @ eigenvectors[:, keep].T
    scale = np.sqrt(np.diag(precision))
    partial = -precision / np.outer(scale, scale)  # Eq. 14
    np.fill_diagonal(partial, 1.0)
    return partial


def contact_map_correlation(matrix, cutoff):
    """Unweighted contact map: an edge wherever the association is >= cutoff.

    The comparison is SIGNED, not on absolute values. A spring with negative
    stiffness has energy that falls without bound as it stretches (Eq. 2 stops
    being positive semi-definite), so a strongly negative entry is not evidence
    of a spring -- it is evidence that the harmonic picture does not apply there.
    """
    A = (matrix >= cutoff).astype(float)  # Eq. 16
    np.fill_diagonal(A, 0.0)  # no self-springs: a node cannot pull on itself
    return A


def contact_map_sector(tickers, sectors):
    """Contact map from sector membership alone -- no price data is used at all.

    This is the closest analogue to the Gaussian Network Model, where the graph
    comes from measured physical distance rather than from the very fluctuations
    the model is supposed to predict.
    """
    n_nodes = len(tickers)
    A = np.zeros((n_nodes, n_nodes))
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if sectors[tickers[i]] == sectors[tickers[j]]:
                A[i, j] = 1.0
                A[j, i] = 1.0
    return A


def surviving_nodes(A, verbose=True):
    """Indices of the nodes that have at least one spring attached.

    Isolated nodes must be DROPPED, not kept. A bead attached to nothing is a
    free particle: its fluctuation is unbounded, but the pseudo-inverse quietly
    reports zero for it, which would read as "the least volatile stock in the
    market" -- exactly backwards.
    """
    degrees = A.sum(axis=1)
    keep = np.where(degrees > 0)[0]
    if verbose and len(keep) < len(degrees):
        print("  dropped %d isolated node(s): a free particle has unbounded, "
              "not zero, fluctuation" % (len(degrees) - len(keep)))
    return keep


def build_network(A, verbose=True):
    """Turn an adjacency matrix into K, K+ and its normal modes.

    Returns None when fewer than two nodes survive, because a network of one
    bead has nothing to compare. Callers treat that as an empty row, not a crash.
    """
    keep = surviving_nodes(A, verbose)
    if len(keep) < 2:
        return None

    A = A[np.ix_(keep, keep)]
    degrees = A.sum(axis=1)
    K = np.diag(degrees) - A  # Eq. 9
    eigenvalues, eigenvectors = eigh(K)

    n_components = int(np.sum(eigenvalues < ZERO_MODE_TOLERANCE * eigenvalues.max()))
    if verbose and n_components > 1:
        # Warn but do not drop: each component measures displacement about its
        # own centre of mass, so ranks are only trustworthy within a component.
        print("  WARNING: %d disconnected components -- K+ uses a separate "
              "origin per component, so cross-component ranks are shaky"
              % n_components)

    return Network(A, keep, degrees, K, pinvh(K), eigenvalues, eigenvectors, n_components)


def degree_control(net, observed):
    """The control variable: does simply counting neighbours do just as well?

    Mandatory in every results table. diag(K+) is strongly anti-correlated with
    degree, so a good model rho may be nothing more than "well-connected stocks
    are less volatile" restated in heavier notation.

    A regular graph (e.g. equal-sized sectors) gives every node the same degree,
    so the control has no variation to rank. nan is the honest answer there, and
    it is informative: rho cannot be a degree artefact on such a graph.
    """
    if np.allclose(net.degrees, net.degrees[0]):
        return np.nan
    return spearmanr(-net.degrees, observed).statistic


def score_network(net, observed_variance):
    """Spearman rho between predicted fluctuation diag(K+) and observed variance.

    Rank correlation, not Pearson: kT (and the damping constant) are unknown, so
    predictions are only correct up to one overall scale factor (Eq. 12). A
    Pearson number would largely be reporting that arbitrary scale.
    """
    predicted = np.diag(net.K_pinv)  # Eq. 12, up to the unknown factor kT
    observed = np.asarray(observed_variance)[net.keep]

    if np.allclose(predicted, predicted[0]):
        # A harsh cutoff can leave a graph of identical pieces (say, only
        # isolated pairs), where every node has the same predicted fluctuation.
        # There is no ranking to score, so nan rather than a meaningless number.
        rho_model, p_value = np.nan, np.nan
    else:
        rho_model, p_value = spearmanr(predicted, observed)

    rho_degree = degree_control(net, observed)
    return Score(float(rho_model), float(p_value), float(rho_degree),
                 float(rho_model - rho_degree))  # uplift, Eq. 24


def describe_network(net):
    """Plain size statistics of a network, for the results tables."""
    return {
        "n_nodes": len(net.degrees),
        "n_edges": int(net.adjacency.sum() / 2),  # each edge is stored twice
        "mean_degree": float(net.degrees.mean()),
        "n_components": net.n_components,
    }


def empty_row():
    """The row we record when a cutoff leaves no usable network."""
    return {"n_nodes": 0, "n_edges": 0, "mean_degree": 0.0, "n_components": 0,
            "rho_model": np.nan, "p_value": np.nan, "rho_degree": np.nan,
            "uplift": np.nan}


def sweep_cutoffs(matrix, observed_variance, cutoffs):
    """Score the contact map over a range of cutoffs, as GNM tunes its distance.

    The cutoff is the one free knob in the whole model, so it is swept in the
    open rather than picked quietly.
    """
    rows = []
    for cutoff in cutoffs:
        A = contact_map_correlation(matrix, cutoff)
        net = build_network(A, verbose=False)
        if net is None:
            row = empty_row()
        else:
            score = score_network(net, observed_variance)
            row = describe_network(net)
            row["rho_model"] = score.rho_model
            row["p_value"] = score.p_value
            row["rho_degree"] = score.rho_degree
            row["uplift"] = score.uplift
        row["cutoff"] = round(float(cutoff), 4)
        rows.append(row)

    columns = ["cutoff", "n_nodes", "n_edges", "mean_degree", "n_components",
               "rho_model", "p_value", "rho_degree", "uplift"]
    return pd.DataFrame(rows)[columns]


def best_contact_map(matrix, observed_variance, cutoffs):
    """Sweep the cutoffs and rebuild the network at the best-scoring one.

    Used by several scripts so they all agree on which network "the" network is.
    """
    sweep = sweep_cutoffs(matrix, observed_variance, cutoffs)
    cutoff = float(sweep.loc[sweep["rho_model"].idxmax(), "cutoff"])
    net = build_network(contact_map_correlation(matrix, cutoff), verbose=False)
    return net, cutoff, sweep


def quadratic_energy(displacements, K):
    """U = 1/2 u^T K u for every row of u (Eq. 2).

    An explicit day-by-day loop: it is the definition written out, and a few
    thousand days of 40 stocks costs nothing.
    """
    displacements = np.asarray(displacements)
    energy = np.zeros(len(displacements))
    for t in range(len(displacements)):
        u = displacements[t]
        energy[t] = 0.5 * u @ K @ u
    return energy


def strain_energy(returns, net):
    """Harmonic energy stored by one network on each day (Eq. 19)."""
    return quadratic_energy(np.asarray(returns)[:, net.keep], net.K)


@dataclass
class EnergyStats:
    """Result of the chi-squared harmonicity test on a strain-energy series."""

    dof: int
    kT: float
    ks_stat: float
    ks_pvalue: float
    tail_ratio_99: float
    excess_kurtosis: float
    verdict: str


def anharmonicity_test(energy, dof):
    """Test the DISTRIBUTION of the strain energy against chi-squared (Eq. 21).

    This is the correct way to look for fat tails. A variance-ranking score
    cannot do it: a Student-t rescaled to unit variance has exactly the same
    covariance as a Gaussian, so anything built from second moments is blind to
    tails by construction (see test_variance_ranking_is_blind_to_fat_tails).

    kT is not known in advance, so it is fixed by matching the mean, using the
    fact that a chi-squared variable with dof degrees of freedom has mean dof
    (Eq. 22). The shape of the distribution is then free to agree or disagree.
    """
    energy = np.asarray(energy)
    kT = 2.0 * energy.mean() / dof
    scaled = 2.0 * energy / kT  # should be chi2(dof) if the network is harmonic

    ks = kstest(scaled, "chi2", args=(dof,))

    # How many days land beyond the 1-in-100 harmonic threshold, relative to the
    # one in a hundred we should see. 1.0 is perfect; 9 means crises are nine
    # times more common than a harmonic market allows.
    tail_ratio = float(np.mean(scaled > chi2.ppf(0.99, dof)) / 0.01)

    verdict = "harmonic" if ks.statistic < 0.05 and tail_ratio < 2.0 else "anharmonic"
    return EnergyStats(int(dof), float(kT), float(ks.statistic), float(ks.pvalue),
                       tail_ratio, float(kurtosis(scaled)), verdict)


def participation_ratio(eigenvector):
    """How many stocks a normal mode actually moves (Eq. 18).

    ~1 means the whole market moves together; ~1/N means a single name is
    vibrating on its own.
    """
    v = np.asarray(eigenvector)
    return float(1.0 / (len(v) * np.sum(v ** 4)))


def mahalanobis_distance(returns, cov):
    """Squared Mahalanobis distance of each day (Eq. 20).

    Computed independently of strain_energy so that 02_energy_timeline.py can
    check the two against each other: with K = Sigma^-1 they must be equal up to
    a factor of two, which is Kritzman & Li's Financial Turbulence Index.
    """
    returns = np.asarray(returns)
    centred = returns - returns.mean(axis=0)
    precision = np.linalg.inv(cov)
    distances = np.zeros(len(centred))
    for t in range(len(centred)):
        distances[t] = centred[t] @ precision @ centred[t]
    return distances
