# elastic-markets

Treating a cross-section of stocks as a network of masses connected by springs,
and testing whether tools from network elasticity say anything measurable about
volatility.

The project rests on an exact algebraic identity rather than an analogy. A
discrete elastic network with stiffness matrix `K` stores energy
`U = ½ uᵀKu`. At thermal equilibrium the Boltzmann distribution
`p(u) ∝ exp(−U/kT)` is identically a multivariate Gaussian with covariance
`Σ = kT·K⁻¹`. So **an inverse covariance matrix is a stiffness matrix** — the
two occupy the same slot in the same equation.

Running that backwards, following the Gaussian Network Model from protein
biophysics, gives one central question:

> **Build `K` from market topology alone. Does `diag(K⁺)` rank the observed
> variances?**

The full derivation, every equation, and every result is in
[METHODOLOGY.md](METHODOLOGY.md).

## Headline result

On 40 US large caps over 5427 trading days (2005-01-04 to 2026-07-31):

| | ρ (Spearman) |
|---|---|
| Machinery check on a synthetic network with known ground truth | **0.990** |
| Real data, partial-correlation contact map at cutoff 0.10 | **0.668** (p = 3.4e−06) |
| Degree-only control on the same graph | **0.527** |
| **Uplift from the elastic machinery** | **+0.141** |

The prediction is real and highly significant: network position ranks
volatility, with no volatility information used to build the graph. But roughly
four fifths of it is reproduced by simply counting each stock's neighbours, so
this is a **mixed result**, not a strong one, and it is reported that way
throughout.

Two by-products are worth more than the headline:

- **External validation.** With `K = Σ⁻¹`, the strain energy `U(t)` is exactly
  half the squared Mahalanobis distance, which is exactly Kritzman & Li's
  Financial Turbulence Index (FAJ, 2010) — a metric already used in
  institutional risk management. Computed by separate code paths, the two agree
  to 0.000e+00 across all 5427 days. The top ten highest-energy days are all in
  March 2020 or October 2008.
- **A clean negative.** The χ² test on the energy distribution shows tail days
  occur ~13× more often than a harmonic (Gaussian) network permits, so the
  model describes the middle of the distribution and fails in the tails.

## Running it

```bash
pip install -r requirements.txt
```

Tests first — they need no network connection and take a few seconds:

```bash
python tests/test_pipeline.py
```

Then any script, with `--synthetic` (offline, known ground truth) and/or
`--real` (downloads prices once into `data/`, cached thereafter):

```bash
python scripts/01_topology_test.py --synthetic --real
```

| script | what it does |
|---|---|
| `01_topology_test.py` | the headline experiment: machinery check, recovery check, cutoff sweep with the degree control |
| `02_energy_timeline.py` | `U(t)` through 2008/2020/2022, the turbulence-index identity, the χ² tail test |
| `03_normal_modes.py` | soft vs stiff modes, participation ratios, crisis vs calm windows |
| `04_stress_strain.py` | *exploratory*: effective modulus, Amihud ratio, yield point |
| `05_hysteresis.py` | *exploratory*: drawdown/recovery loops, shoelace area |

Outputs land in `results/` (CSV) and `figures/` (PNG). Files with a
`_synthetic` suffix come from the synthetic run; the rest are real data.

## Layout

```
elastic-markets/
├── METHODOLOGY.md          every equation, every result, in full
├── src/
│   ├── synthetic.py        ground-truth generator (written FIRST)
│   ├── network.py          covariance → contact map → K → K⁺, modes, energy
│   └── data.py             tickers, sectors, prices, log returns
├── scripts/                the five experiments
├── tests/test_pipeline.py  9 tests, all passing
├── results/                CSV tables
└── figures/                PNGs
```

## Two traps, both found by running the code

Both produce plausible-looking wrong answers, and both are handled explicitly
with comments in the source explaining why.

1. **Plain correlation is the wrong estimator of `K`.** Inverting a Laplacian
   couples every node to every other, so `Σ` is dense and its correlations say
   little about which pairs actually share a spring. The precision matrix
   `Θ = Σ⁻¹ ∝ K` is the right route (synthetic recovery: ρ 0.821 → 0.990).
   *But that fix needs a fix:* a harmonic network's `Σ` is genuinely singular,
   shrinkage nudges the null eigenvalue to a small positive number, and
   inverting it plants a huge eigenvalue along the uniform vector. Untreated,
   every partial correlation comes out negative and the recovered graph is
   empty. Eigenvalues below `rtol·λ_max` (rtol = 1e−2) are dropped first.
2. **Variance predictions cannot detect fat tails.** A Student-t rescaled to
   unit variance has *the same covariance* as a Gaussian, so variance-ranking
   scores are provably blind to tails (measured: ρ 0.990 vs 0.976 — nothing).
   `test_variance_ranking_is_blind_to_fat_tails` exists specifically to stop
   anyone later "fixing" this into a false result. The correct test is
   distributional: `2U/kT ~ χ²(dof)`, which separates the same two datasets at
   KS 0.009 vs 0.356.

A third turned up during the build: with equal-sized sectors, the sector contact
map is a union of *identical* cliques, so `diag(K⁺)` is the same number for every
node and the map cannot rank anything. Before that was handled, Spearman was
ranking 1e−16 rounding noise and reporting ρ = 0.09.

## Design constraints

Deliberately plain: `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`,
`yfinance` and nothing else; plain functions, no class hierarchies, no
decorators beyond `@dataclass`; every function under ~30 lines; explicit loops
wherever a loop is clearer than a vectorised one-liner. Every mathematical step
in the code cites a numbered equation in METHODOLOGY.md.

## Possible extensions

Things deliberately left out to keep the code simple and defensible:

- **Weighted springs.** Using the partial-correlation value as a spring constant
  rather than thresholding it to 0/1. It would probably raise ρ, at the cost of
  no longer testing *topology* alone.
- **Unequal sector sizes.** Would give the sector contact map real ranking
  content and restore the "graph from non-price information" test that GNM
  actually runs.
- **Graphical lasso** (`sklearn.covariance.GraphicalLasso`) to estimate a sparse
  precision matrix directly, instead of thresholding a dense one.
- **Out-of-sample cutoff selection**: choose the cutoff on 2005–2015 and confirm
  once on 2016–2026, rather than reporting the whole sweep in-sample.
- **A heavy-tailed model.** An elliptical or Student-t network would make the
  χ² test's failure into a modelling choice rather than a limitation.
- **Rolling windows** for `diag(K⁺)` to test whether the ranking is stable over
  time, or only holds on average across two decades.

## References

- Bahar, Atilgan & Erman (1997), *Folding & Design* — Gaussian Network Model.
- Kritzman & Li (2010), *Financial Analysts Journal* — Financial Turbulence Index.
- Ledoit & Wolf (2004), *Journal of Portfolio Management* — shrinkage covariance.
- Amihud (2002), *Journal of Financial Markets* — illiquidity ratio.
