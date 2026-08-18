"""Synthetic ground truth: a spring network whose answer we already know.

This module is written and tested FIRST, before any market data is touched.
The reason is calibration: if the code cannot rediscover a network it was
literally handed, then any number it produces on real prices is meaningless.
Everything here is a stand-in for a real cross-section of stocks --
nodes are "stocks", blocks are "sectors", springs are co-movement.
"""

import numpy as np


def stochastic_block_model(n_blocks=5, block_size=8, p_in=0.7, p_out=0.05, seed=0):
    """Build an unweighted graph with dense blocks and sparse links between them.

    Blocks stand in for sectors: two names in the same sector are far more
    likely to be linked than two names in different sectors.
    Returns the adjacency matrix A and the block label of each node.
    """
    rng = np.random.default_rng(seed)
    n_nodes = n_blocks * block_size
    blocks = np.repeat(np.arange(n_blocks), block_size)
    A = np.zeros((n_nodes, n_nodes))

    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            probability = p_in if blocks[i] == blocks[j] else p_out
            if rng.random() < probability:
                A[i, j] = 1.0
                A[j, i] = 1.0

    # Chain consecutive nodes so the graph is guaranteed to be connected.
    # A disconnected graph carries one zero mode per component (Eq. 10), and
    # then K+ measures each node's displacement about ITS OWN component's
    # centre of mass -- fluctuations from different components are measured
    # against different origins and cannot be ranked against each other.
    for i in range(n_nodes - 1):
        A[i, i + 1] = 1.0
        A[i + 1, i] = 1.0

    return A, blocks


def draw_innovations(rng, shape, df=None):
    """Draw unit-variance shocks: Gaussian by default, Student-t if df is given.

    The t draws are rescaled by sqrt(df/(df-2)) so that they have variance 1,
    exactly like the Gaussian ones. That is deliberate: it means the two cases
    have the SAME covariance and differ only in the tails, which is what makes
    the fat-tail tests in tests/test_pipeline.py meaningful.
    """
    if df is None:
        return rng.standard_normal(shape)
    return rng.standard_t(df, shape) / np.sqrt(df / (df - 2.0))


def sample_returns(K, kT=1.0, n_samples=2000, df=None, seed=1):
    """Sample returns whose covariance is exactly kT * K+ (Eq. 5, Eq. 12).

    We sample in the eigenbasis of K and simply leave the zero mode out,
    rather than adding a small ridge to K to make it invertible. A ridge would
    quietly turn every node into a node tethered to the ground by an extra
    spring -- i.e. it would change the very network we are trying to test.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(K)

    # Keep only the modes that actually cost energy. The zero mode is the
    # rigid-body translation of the whole network (Eq. 10): it stretches no
    # spring, so it has no restoring force and no finite variance.
    keep = eigenvalues > 1e-9 * eigenvalues.max()
    eigenvalues = eigenvalues[keep]
    eigenvectors = eigenvectors[:, keep]

    # Mode i has variance kT / lambda_i: soft modes (small lambda) are the
    # large, cheap, collective movements.
    amplitude = np.sqrt(kT / eigenvalues)

    rng = np.random.default_rng(seed)
    z = draw_innovations(rng, (n_samples, len(eigenvalues)), df)
    return (z * amplitude) @ eigenvectors.T


def elastic_plastic_response(n_days=1500, yield_stress=2.0, modulus=1.0,
                             plastic_factor=3.0, noise=0.15, seed=3):
    """A material with a KNOWN yield point, for calibrating 04_stress_strain.py.

    Below the yield stress the response is linear (elastic, recoverable). Above
    it the same extra stress buys much more strain (plastic, not recoverable).
    Because we choose the yield point here, we can check that the binned-average
    plot in script 04 actually finds it before trusting it on market data.
    """
    rng = np.random.default_rng(seed)
    stress = rng.lognormal(mean=0.0, sigma=0.6, size=n_days)

    strain = np.zeros(n_days)
    for t in range(n_days):
        if stress[t] <= yield_stress:
            strain[t] = modulus * stress[t]
        else:
            strain[t] = modulus * yield_stress + \
                plastic_factor * modulus * (stress[t] - yield_stress)

    strain = strain * (1.0 + noise * rng.standard_normal(n_days))
    return stress, strain


def ellipse_loop(n_points=400, a=1.0, b=0.5):
    """A closed loop of known area (pi*a*b), for calibrating 05_hysteresis.py.

    The shoelace formula should return exactly this area. If it does not, the
    hysteresis number on real data means nothing.
    """
    theta = np.linspace(0.0, 2.0 * np.pi, n_points)
    return a * np.cos(theta), b * np.sin(theta)


def make_synthetic_dataset(n_samples=2000, kT=1.0, df=None, seed=0):
    """Convenience wrapper: the graph, its Laplacian, the labels and the returns.

    Returned as a plain dict so a reader can see every piece at a glance.
    """
    A, blocks = stochastic_block_model(seed=seed)
    degrees = A.sum(axis=1)
    K_true = np.diag(degrees) - A  # Laplacian = stiffness matrix (Eq. 9)
    returns = sample_returns(K_true, kT=kT, n_samples=n_samples, df=df, seed=seed + 1)
    # Named like the real data (ticker -> sector dict) so that the synthetic and
    # real pipelines can share every downstream function without a special case.
    tickers = ["N%02d" % i for i in range(len(blocks))]
    sectors = {tickers[i]: "BLOCK_%d" % blocks[i] for i in range(len(blocks))}
    return {
        "adjacency": A,
        "K_true": K_true,
        "returns": returns,
        "tickers": tickers,
        "sectors": sectors,
        "kT": kT,
    }
