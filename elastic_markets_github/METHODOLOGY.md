# Elastic network models of equity markets — methodology and results

This document is self-contained. It states the idea in plain
English, derives every piece of mathematics the code uses, and then reports what
actually happened when the code was run. Every equation is numbered so that the
comments in the source can point at it.

All numbers in section 4 come from real runs on 2026-08-17: 40 US large caps,
5427 trading days, 2005-01-04 to 2026-07-31, plus a synthetic network of 40
nodes and 4000 days.

---

## 1. The idea in plain English

Picture the stock market as a set of beads connected by springs. Each bead is a
company. A spring between two beads means those two companies tend to move
together — when one is pulled, the other follows.

Now shake the whole thing. Which beads move the most?

A bead held by many stiff springs barely moves: every direction it tries to go,
something pulls it back. A bead hanging off the edge on one weak spring flops
around freely. So the *position of a company in the network* should predict *how
volatile it is* — and, crucially, it should predict it **without ever looking at
that company's volatility**.

That is a real, falsifiable prediction, and it is the one this project tests.

The idea is borrowed, not invented. In protein biophysics, the **Gaussian
Network Model** (Bahar, Atilgan & Erman, 1997) builds a graph purely from which
amino acids sit physically near which, with no fitting at all, and predicts
measured atomic fluctuations at rank correlation ρ ≈ 0.6–0.7. The question here
is whether the same trick survives the move from proteins to prices.

What makes it more than an analogy is section 2.

---

## 2. The derivation, in full

### 2.1 One spring

Hooke's law says a spring pulls back in proportion to how far it is stretched,
$F = -kx$. The work done stretching it — the energy stored — is the integral of
that force:

$$U = \int_0^x k s \, ds = \tfrac{1}{2} k x^2 \tag{1}$$

Stiff spring (large $k$), or big stretch (large $x$): more stored energy.

### 2.2 A network of springs

Now take $N$ beads. Let $u_i$ be how far bead $i$ has moved from its resting
place, and collect these into a vector $\mathbf{u}$. Add up (1) over every
spring in the network. The total is a quadratic form:

$$U(\mathbf{u}) = \frac{1}{2}\mathbf{u}^\top K \mathbf{u} \tag{2}$$

where $K$ is the **stiffness matrix**. Section 3.4 shows what $K$ looks like for
a network of identical unit springs — it is the graph Laplacian.

### 2.3 Shaking it: the Boltzmann distribution

A system at temperature $T$ does not sit still; it rattles. Statistical
mechanics says the probability of finding it in a configuration of energy $U$ is

$$p(\mathbf{u}) \propto \exp\left(-\frac{U(\mathbf{u})}{k_B T}\right) \tag{3}$$

Higher-energy configurations are exponentially rarer. Substituting (2):

$$p(\mathbf{u}) \propto \exp\left(-\frac{1}{2}\mathbf{u}^\top \frac{K}{k_B T} \mathbf{u}\right)$$

### 2.4 The multivariate Gaussian

Separately, the density of a zero-mean multivariate Gaussian with covariance
$\Sigma$ is

$$p(\mathbf{u}) = \frac{1}{\sqrt{(2\pi)^N \det \Sigma}} \exp\left(-\frac{1}{2}\mathbf{u}^\top \Sigma^{-1} \mathbf{u}\right) \tag{4}$$

### 2.5 Matching the exponents

Compare the exponent of (3) with the exponent of (4). Both are
$-\frac{1}{2}\mathbf{u}^\top(\text{something})\mathbf{u}$, and a Gaussian is
determined by that something. So the two "somethings" are the same object:

$$\Sigma^{-1} = \frac{K}{k_B T} \qquad\Longleftrightarrow\qquad \boxed{\Sigma = k_B T \, K^{-1}} \tag{5}$$

**An inverse covariance matrix is a stiffness matrix.** Not "is like" — the two
occupy the same slot in the same equation. This is the load-bearing statement of
the whole project. Everything else is either a consequence of it or a
measurement problem.

### 2.6 What this does and does not license

It **does** license: treating $\Sigma^{-1}$ as a network of springs; reading
$\frac{1}{2}\mathbf{u}^\top \Sigma^{-1}\mathbf{u}$ as a stored energy; using the
machinery of normal modes, soft directions, and equipartition on financial data.

It does **not** license: claiming markets are physically elastic; claiming
anything about *why* two stocks co-move; or forgetting that (3) and (4) match
only for a **Gaussian**. Returns are not Gaussian, and section 4.2 measures
exactly how badly that assumption fails.

Note also that $k_B T$ is unknown, and so is the damping constant that would
convert energies into observed variances. Both are single overall scale factors.
That is why every score in this project is a **rank** correlation (3.13).

---

## 3. Every other piece of mathematics used

### 3.1 Log returns

$$r_t = \ln\left(\frac{P_t}{P_{t-1}}\right) \tag{6}$$

Logs rather than simple returns because they add over time
($r_{1\to3} = r_{1\to2} + r_{2\to3}$), are closer to symmetric, and are the
natural fit for a Gaussian model. A displacement $u_i$ in section 2 is the day's
log return of stock $i$.

### 3.2 The covariance matrix

$$\Sigma_{ij} = \mathbb{E}\left[(r_i - \mu_i)(r_j - \mu_j)\right] \tag{7}$$

Off-diagonal: do $i$ and $j$ move together. **Diagonal**: $\Sigma_{ii}$ is the
variance of stock $i$ — the thing we are trying to predict from topology alone,
and therefore the thing that must never be used to build the graph in the
strong version of the test.

### 3.3 Ledoit–Wolf shrinkage

The sample covariance $S$ of 40 names over $T$ days is noisy, and when $N$
approaches $T$ it becomes near-singular. Shrinkage pulls it toward a simple,
well-conditioned target $F$ (a scaled identity — equal variances, zero
correlations):

$$\hat{\Sigma} = (1-\delta) S + \delta F \tag{8}$$

$\delta \in [0,1]$ is chosen analytically to minimise expected squared error.
This is **not optional here**: we invert $\hat\Sigma$ in (13), and inverting a
near-singular matrix amplifies its noisiest directions most.

Measured: $\delta = 0.0071$ on the real data, $\delta = 0.0107$ on the
synthetic. Both small, because 5427 days against 40 names is a comfortable
sample. Inside short crisis windows it rose to $\delta = 0.083$ (Covid, 104
days), which is exactly the warning signal it should be.

### 3.4 Adjacency, degree, Laplacian — and why the Laplacian *is* the stiffness matrix

$A_{ij} = 1$ if beads $i$ and $j$ share a spring, else 0. $D$ is diagonal with
$D_{ii} = \sum_j A_{ij}$, the **degree** (number of springs on bead $i$).

$$L = D - A \tag{9}$$

*Proof that $L$ is the stiffness matrix of a network of unit springs.* The
energy of a network of unit springs is the sum over edges of (1) applied to the
*relative* stretch:

$$U = \frac{1}{2}\sum_{i<j} A_{ij}(u_i - u_j)^2$$

Expand the square and split the sum:

$$U = \frac{1}{2}\left[\frac{1}{2}\sum_{i,j} A_{ij}(u_i^2 + u_j^2) - \sum_{i,j}A_{ij}u_iu_j\right] = \frac{1}{2}\left[\sum_i D_{ii}u_i^2 - \sum_{i,j}A_{ij}u_iu_j\right]$$

$$U = \frac{1}{2}\mathbf{u}^\top(D - A)\mathbf{u} = \frac{1}{2}\mathbf{u}^\top L \mathbf{u}$$

which is exactly (2) with $K = L$. $\blacksquare$

### 3.5 Why $L$ is singular: the rigid-body mode

Let $\mathbf{1}$ be the vector of all ones. Row $i$ of $L\mathbf{1}$ is
$D_{ii} - \sum_j A_{ij} = 0$, so

$$L\mathbf{1} = \mathbf{0} \tag{10}$$

Physically: **translate every bead by the same amount and no spring stretches**,
so no energy is stored and there is no restoring force. In a market this is the
market-wide move — everything up 1% together — which the network cannot resist
and cannot say anything about. $L$ therefore has no inverse, and one zero
eigenvalue per connected component.

### 3.6 The Moore–Penrose pseudo-inverse

Write $L = \sum_i \lambda_i \mathbf{v}_i\mathbf{v}_i^\top$. The pseudo-inverse
inverts every direction *except* the flat ones:

$$L^+ = \sum_{\lambda_i > 0} \frac{1}{\lambda_i}\mathbf{v}_i\mathbf{v}_i^\top \tag{11}$$

"Invert everything except that direction" — the rigid-body mode is set aside
rather than divided by zero.

### 3.7 The prediction

Combining (5) and (11), the mean-square fluctuation of bead $i$ is the $i$-th
diagonal entry:

$$\langle u_i^2 \rangle = k_B T \, [L^+]_{ii} \tag{12}$$

This is the whole prediction. Build the graph, take the Laplacian, pseudo-invert
it, read off the diagonal, and that is a ranking of predicted volatilities.
No fitted parameters.

Note the trap this implies for isolated nodes: a bead with no springs is a free
particle whose fluctuation is *unbounded*, but (11) drops its direction and (12)
then reports **zero** — i.e. "the calmest stock in the market". The code drops
such nodes rather than scoring them.

### 3.8 The precision matrix and partial correlation

$$\Theta = \Sigma^{-1} \tag{13}$$

By (5), $\Theta \propto K$ directly, whereas $\Sigma$ itself is *dense*:
inverting a Laplacian couples every node to every other, so raw correlations mix
direct links with long chains of indirect ones. Normalising $\Theta$ gives
**partial correlation**:

$$p_{ij} = -\frac{\Theta_{ij}}{\sqrt{\Theta_{ii}\Theta_{jj}}} \tag{14}$$

*The crowd-and-wave intuition.* In a stadium crowd doing a Mexican wave, everyone
is correlated with everyone — the wave passes through all of them. But if you
ask "given what their immediate neighbours are doing, does person A still tell
you anything about person Z?", the answer is no. Correlation sees the wave;
partial correlation sees who is actually touching whom.

### 3.9 Spectral truncation (the fix the fix needed)

Shrinkage (8) leaves the near-zero eigenvalue of $\Sigma$ from (10) as a *small
positive* number. Inverting it in (13) turns it into an enormous eigenvalue
along the uniform vector, which swamps the real $K$. So before inverting we
drop the near-null directions:

$$\Theta_{\text{rtol}} = \sum_{\lambda_i > \text{rtol}\cdot\lambda_{\max}} \frac{1}{\lambda_i}\mathbf{v}_i\mathbf{v}_i^\top, \qquad \text{rtol} = 10^{-2} \tag{15}$$

Untreated, **every** partial correlation comes out negative and the recovered
graph is empty — a silent failure that looks like a real result. On the
synthetic data the null mode is unmistakable: the smallest eigenvalue of
$\hat\Sigma$ is $2.18\times10^{-3}$ against $8.45\times10^{-2}$ for the next,
a factor of 39. `test_null_mode_is_dropped` asserts both the gap and the sign
flip. On real data 8 of 40 modes fall below the threshold.

### 3.10 The contact map

$$A_{ij} = \begin{cases} 1 & M_{ij} \ge c, \ i \ne j \\ 0 & \text{otherwise}\end{cases} \tag{16}$$

where $M$ is correlation or partial correlation and $c$ is the cutoff. Note the
comparison is **signed**, not on $|M_{ij}|$: a spring of negative stiffness has
energy that falls without bound as it stretches, which would break (2)'s
positive semi-definiteness. GNM does the same thing with a distance cutoff.

The resulting graph is **unweighted** — every spring identical. That is a
feature, not laziness: it is what makes the test a test of *topology* rather
than a repackaging of the correlation values themselves.

### 3.11 Normal modes

$$K = \sum_{i} \lambda_i \mathbf{v}_i \mathbf{v}_i^\top \tag{17}$$

Each eigenvector is an independent way the network can vibrate; each eigenvalue
is that mode's stiffness. **Soft** modes (small $\lambda$) cost little energy,
so they are excited often and with large amplitude; **stiff** modes barely move.
Energy splits cleanly across modes because they are orthogonal:
$U = \sum_i \frac{1}{2}\lambda_i(\mathbf{v}_i\cdot\mathbf{u})^2$.

### 3.12 Participation ratio

$$\text{PR}(\mathbf{v}) = \frac{1}{N\sum_i v_i^4} \tag{18}$$

for a normalised $\mathbf{v}$. PR ≈ 1 means every stock participates equally
(the whole market moving); PR ≈ 1/N means one name vibrating alone.

### 3.13 Strain energy through time

$$U(t) = \frac{1}{2}\mathbf{u}(t)^\top K \mathbf{u}(t) \tag{19}$$

One number per day: how hard the market is straining against its own network of
co-movements.

### 3.14 Mahalanobis distance, and why this matters

$$d^2(t) = (\mathbf{r}_t - \boldsymbol{\mu})^\top \Sigma^{-1}(\mathbf{r}_t - \boldsymbol{\mu}) \tag{20}$$

Set $K = \Sigma^{-1}$ in (19), as (5) entitles us to, and immediately
$U(t) = \tfrac{1}{2}d^2(t)$. Equation (20) is precisely Kritzman & Li's
**Financial Turbulence Index** (*Financial Analysts Journal*, 2010), a metric
already used in institutional risk management.

This is the most valuable single result in the project, and it is not a novelty
claim — it is the opposite. Deriving the elastic strain energy from scratch and
landing on a metric practitioners already use is **external validation** that the
mapping is not decorative. Script 02 computes both by separate code paths and
checks they agree.

### 3.15 The $\chi^2$ result — the correct tail test

If $\mathbf{u} \sim \mathcal{N}(0, k_BT K^+)$ then $2U/k_BT$ follows a
chi-squared distribution:

$$\frac{2U}{k_B T} \sim \chi^2_{\text{dof}}, \qquad \text{dof} = N - (\text{number of components}) \tag{21}$$

*Derivation sketch.* Diagonalise: write $\mathbf{u}$ in the eigenbasis of $K$,
so $\mathbf{u} = \sum_i a_i\mathbf{v}_i$. Then
$2U = \sum_i \lambda_i a_i^2$, and by (5) each $a_i$ is independent Gaussian with
variance $k_BT/\lambda_i$. So $\lambda_i a_i^2/k_BT$ is the square of a standard
normal, and a sum of $m$ independent squared standard normals is by definition
$\chi^2_m$. Each zero mode contributes no term, hence one lost degree of freedom
per connected component.

$k_BT$ is unknown, so it is fixed by matching the mean, using
$\mathbb{E}[\chi^2_{\text{dof}}] = \text{dof}$:

$$k_B T = \frac{2\langle U \rangle}{\text{dof}} \tag{22}$$

Only the *mean* is used, so the **shape** of the distribution remains a free
prediction that the data can confirm or destroy. It is then compared with a
Kolmogorov–Smirnov statistic and a tail-exceedance ratio (observed frequency of
days beyond the harmonic 99th percentile, divided by the 1% that should occur).

**Why this test and not a variance-based one.** A Student-t rescaled to unit
variance has *exactly the same covariance* as a Gaussian: fat tails live in the
higher moments. So any score built from second moments is provably blind to
tails. Measured on synthetic data (`test_variance_ranking_is_blind_to_fat_tails`):
Gaussian innovations score ρ = 0.990, t(3) innovations score ρ = 0.976 — a
difference of 0.014, i.e. nothing. Meanwhile the χ² test on the same two
datasets gives KS = 0.009 / tail ratio 0.97 for the Gaussian against
KS = 0.356 / tail ratio 8.88 for t(3). The distributional test sees what the
variance test structurally cannot.

### 3.16 Spearman rank correlation

Replace each value by its rank, then take the ordinary Pearson correlation of
the ranks:

$$\rho = \text{corr}(\text{rank}(x), \text{rank}(y)) \tag{23}$$

Rank rather than level because $k_B T$ in (12) is unknown, so predictions are
right only up to one overall scale. A Pearson number would be partly reporting
that arbitrary scale. Rank correlation is also robust to the fat tails measured
in 3.15.

### 3.17 The degree control

$$\text{uplift} = \rho_{\text{model}} - \rho_{\text{degree}} \tag{24}$$

where $\rho_{\text{degree}}$ uses $-\text{degree}_i$ as the predictor. This is
the control variable, and it is mandatory: $[L^+]_{ii}$ is strongly
anti-correlated with degree, so a good $\rho_{\text{model}}$ may be nothing more
than "well-connected stocks are less volatile" restated in heavier notation. The
uplift is what the elastic machinery adds beyond counting neighbours.

If the graph is **regular** (all degrees equal), the control has no variation and
$\rho_{\text{degree}}$ is undefined — reported as `nan`, which is informative: it
means $\rho_{\text{model}}$ cannot be a degree artefact.

### 3.18 Effective modulus and the Amihud ratio

$$E_{\text{eff}} = \frac{\sigma}{\varepsilon} \tag{25}$$

with stress $\sigma$ = aggregate dollar volume and strain $\varepsilon$ = the
absolute index move. **These are definitions, not derivations** — nothing in
(1)–(24) tells us what "stress on a market" means. The reciprocal is worth
noting: $1/E_{\text{eff}} = |r|/\text{dollar volume}$ is the **Amihud (2002)
illiquidity ratio**. Arriving at a standard measure by a different route is
reassuring about the quantity, not evidence for the model.

### 3.19 Shoelace formula

For a closed polygon with vertices $(x_i, y_i)$:

$$\text{Area} = \frac{1}{2}\left|\sum_{i=1}^{n}\left(x_i y_{i+1} - x_{i+1}y_i\right)\right| \tag{26}$$

with indices wrapping around. Each term is twice the signed area of the triangle
formed by the origin and one edge; the signs cancel everywhere outside the loop.
Verified against an ellipse of known area $\pi a b$: true 1.570796, measured
1.570731, relative error $4.1\times10^{-5}$ (the residual is the polygon
approximating the curve, not the formula).

---

## 4. What each script does, and what it found

### 4.0 Step 0 — the instrument is calibrated first

Before any market data was touched, `src/synthetic.py` builds a stochastic block
model (5 blocks of 8 nodes, $p_{\text{in}}=0.7$, $p_{\text{out}}=0.05$, chained
for connectivity) and samples returns with covariance exactly $k_BT K^+$ per (5).
Sampling is done in the eigenbasis with the zero mode omitted, rather than adding
a ridge to $K$ — a ridge would tether every bead to the ground with an extra
spring, quietly changing the network under test.

**Test suite: 9/9 pass.** The load-bearing one is
`test_machinery_recovers_true_graph`.

### 4.1 `01_topology_test.py` — the headline experiment

**(A) Machinery.** Handed the true generating graph, $\text{diag}(K^+)$ ranks
the observed variances at **ρ = 0.990** ($p = 3.9\times10^{-34}$). The
arithmetic works.

**(B) Recovery.** Rediscovering that graph from returns alone, synthetic data:

| association matrix | best ρ | at cutoff |
|---|---|---|
| correlation | 0.821 | 0.40 |
| partial correlation | **0.990** | 0.05 |

The Trap-1 fix is worth 0.17 of rank correlation, and partial correlation
recovers the true graph essentially perfectly.

**Real data**, 40 names, 5427 days:

| contact map | cutoff | n_nodes | n_edges | n_comp | ρ_model | p | ρ_degree | uplift |
|---|---|---|---|---|---|---|---|---|
| correlation | 0.50 | 36 | 105 | 2 | 0.341 | 0.042 | 0.065 | 0.276 |
| correlation | 0.55 | 25 | 52 | 3 | 0.621 | 0.0009 | −0.479 | 1.100 |
| partial correlation | 0.05 | 40 | 194 | 1 | 0.623 | 1.7e−05 | 0.591 | 0.032 |
| **partial correlation** | **0.10** | **39** | **87** | **1** | **0.668** | **3.4e−06** | **0.527** | **0.141** |
| partial correlation | 0.15 | 35 | 52 | 3 | 0.656 | 1.9e−05 | 0.346 | 0.311 |
| partial correlation | 0.20 | 30 | 39 | 4 | 0.495 | 0.0055 | 0.341 | 0.154 |
| sector | — | 40 | 80 | 8 | nan | — | nan | — |

(The full sweep, all 14 cutoffs for both matrices, is in
`results/summary_results.csv`.)

**The headline: ρ = 0.668 against a degree-only control of 0.527, uplift +0.141.**

Read that honestly. The prediction is real and highly significant — network
position does rank volatility, using no volatility information in building the
graph. But roughly four fifths of it is reproduced by simply counting each
stock's neighbours. The elastic machinery adds a real but modest amount on top
of that, and the amount depends on the cutoff (+0.03 at 0.05, +0.14 at 0.10,
+0.31 at 0.15 where the graph is already fragmenting into 3 pieces).

The correlation row at cutoff 0.55 shows ρ = 0.621 with an apparently spectacular
uplift of 1.10 — but it survives on only 25 of 40 names in 3 disconnected
components, and its degree control is *negative*. It is a small, fragmented
graph, and it should not be quoted as the result.

**The sector map returns `nan`, and that is a finding rather than a failure.**
With exactly 5 names per sector the map is 8 identical 5-cliques: every node
occupies a structurally identical position, so $\text{diag}(K^+)$ is the *same
number* for all 40 names. The map cannot rank anything at all. Before this was
handled explicitly, Spearman ranked the $10^{-16}$ rounding differences between
those identical values and reported ρ = 0.09 — a small, entirely fictional
number. `test_degree_control_undefined_on_regular_graph` now pins this down.

**Per-stock (Table 2, `results/per_stock.csv`).** Mean absolute rank error 7.3
places out of 39. The model is good at the calm end (JNJ predicted 39th, observed
39th; SO 34th and 34th; PEP 36th and 36th) and mixed at the volatile end (BAC
predicted 7th, observed 1st; OXY predicted 18th, observed 2nd). Energy names in
particular are far more volatile than their network position suggests — the
network sees them as well-connected, and connectedness alone does not capture an
oil price shock.

### 4.2 `02_energy_timeline.py` — energy, turbulence, and the tail test

**External validation:** with $K = \Sigma^{-1}$, the maximum discrepancy between
$2U(t)$ and the Mahalanobis distance $d^2(t)$ across all 5427 days is
**0.000e+00** — bit-for-bit identical. The strain energy of the elastic network
*is* the Financial Turbulence Index.

**The ten highest-energy days** (`results/energy_top_days.csv`), which nobody
told the model about:

| rank | date | 2020-03 or 2008-10? |
|---|---|---|
| 1 | 2020-03-09 | Covid |
| 2 | 2020-03-18 | Covid |
| 3 | 2008-10-13 | GFC |
| 4 | 2020-03-16 | Covid |
| 5 | 2020-03-17 | Covid |
| 6 | 2020-03-24 | Covid |
| 7 | 2008-10-14 | GFC |
| 8 | 2008-10-10 | GFC |
| 9 | 2020-03-23 | Covid |
| 10 | 2020-03-19 | Covid |

Every one of the top ten falls in March 2020 or October 2008.

**Harmonicity (Table 3, `results/energy_stats.csv`):**

| contact map | dof | kT fitted | KS | KS p | tail ratio 99 | excess kurtosis | verdict |
|---|---|---|---|---|---|---|---|
| sector | 32 | 6.81e−04 | 0.476 | 0.0 | 12.75 | 341.8 | anharmonic |
| partial correlation (0.10) | 38 | 5.97e−04 | 0.472 | 0.0 | 13.08 | 480.4 | anharmonic |
| precision (K = Σ⁻¹) | 40 | 0.983 | 0.454 | 0.0 | 13.62 | 97.0 | anharmonic |

(Table 3 is the one results table with no degree-control column, and
deliberately so: the control exists to test whether a *ranking* is just
connectivity restated, and this table contains no ranking. Tables 1 and 2 both
carry it — Table 1 as `rho_degree`/`uplift`, Table 2 as the per-name `degree`.)

Synthetic control, same test: KS = 0.011–0.019, tail ratio 1.02–1.68, verdict
harmonic. So the test is not broken — real markets simply are not harmonic.
Days beyond the harmonic 1-in-100 threshold occur about **13 times** as often as
a Gaussian network allows. The Gaussian assumption behind (3)–(5) holds
tolerably in the middle of the distribution and fails badly in the tails, which
is where risk management actually lives.

### 4.3 `03_normal_modes.py` — soft modes and crises

On the real network (39 nodes, 87 edges), the softest non-trivial mode has
PR = 0.450 — it moves roughly 45% of the market. Its loadings split cleanly:
banks (AXP, GS, WFC, BAC, JPM) and large-cap tech (INTC, AAPL, CSCO, ORCL, MSFT)
on one side, industrials (GE, BA, HON) and defensives on the other. Nobody
supplied sector labels to the model; it recovered that split from the topology.

The softest 5 modes carry 6.7% of the average day's energy.

| window | days | shrinkage | n_edges | PR softest | soft-mode energy share |
|---|---|---|---|---|---|
| calm 2006-07 | 375 | 0.047 | 72 | 0.375 | 0.078 |
| crisis 2008-09 | 146 | 0.031 | 303 | 0.131 | 0.068 |
| calm 2013-14 | 504 | 0.029 | 78 | 0.271 | 0.052 |
| crisis Covid | 104 | 0.083 | 315 | 0.047 | 0.105 |
| crisis 2022 | 209 | 0.043 | 189 | 0.029 | 0.099 |
| calm 2023-24 | 399 | 0.087 | 69 | 0.296 | 0.060 |

The clearest signal is **edge count**: crisis windows produce 189–315 edges
against 69–78 in calm ones, i.e. correlations rise and the network stiffens
dramatically — the familiar "correlations go to one in a crisis", measured as a
change in network topology.

The energy share in soft modes rises in Covid (0.105) and 2022 (0.099) versus
0.052–0.078 in calm windows, but *not* in 2008 (0.068), so that result is
suggestive rather than clean.

The participation ratio moves the *opposite* way to the naive expectation: the
softest mode becomes **less** collective in crises (0.03–0.13 versus 0.27–0.38).
The reason is mechanical: when nearly everything becomes connected, the softest
remaining direction is whatever peripheral name stayed loosely attached, so the
soft mode localises onto stragglers. Worth stating plainly rather than dressing
up — and worth noting that crisis windows are short, so shrinkage is high and
these rows carry the most estimation noise.

**Honest framing:** this section overlaps heavily with PCA on the covariance
matrix, and by (5) it must. What the elastic version adds is the ordering
(soft to stiff) and the units (energies), not the decomposition.

### 4.4 `04_stress_strain.py` — exploratory

**Calibration first.** On a synthetic material whose yield point was set by hand
at 2.0, the binned-average method flags softening onset at stress **2.009** and
an unambiguous yield at 3.02. The instrument finds a yield point that is there.

**On real data it finds nothing, and the reason is interesting.** Compliance
($1/E_{\text{eff}}$, the Amihud ratio) does not rise with shock size — it
*falls*, from 4.4e−04 in the lowest volume decile to 1.2e−04 in the highest.
No yield point is flagged at any threshold.

The honest interpretation is that aggregate dollar volume is a poor proxy for
"how hard the market is being pushed". It mostly measures **depth**: the busiest
days are the days when there is the most liquidity to absorb a shock, so the
index moves *less* per dollar traded, not more. Compliance does rise modestly
across bins 3→6 before falling away, so there is a hint of non-monotonicity, but
nothing that survives being called a yield point.

### 4.5 `05_hysteresis.py` — exploratory

**Calibration:** shoelace on an ellipse of known area, relative error 4.1e−05.

| cycle | days | enclosed area | closure gap |
|---|---|---|---|
| 2008 drawdown and recovery | 821 | 0.125 | 0.733 |
| Covid crash and recovery | 253 | 0.036 | 0.469 |

Both loops enclose a non-zero area, so the market did not retrace its outbound
path — but both also have a large **closure gap**: the path ends far from where
it started, in rescaled units 0.73 and 0.47 away. That gap is the point. A path
that never returns to its origin is a *trend*, not a hysteresis loop, and the
enclosed area of an unclosed path is largely an artefact of the straight line
the shoelace formula draws to close it.

The cause is the definition: cumulative signed dollar volume drifts upward
because volume grows over time regardless of direction. Reporting the closure
gap alongside the area is what stops this being over-read, and on this evidence
neither number should be interpreted as dissipated energy.

---

## 5. Limitations, stated plainly

1. **Returns are not Gaussian.** The entire derivation in section 2 assumes they
   are. Measured: tail events occur ~13× more often than the model allows
   (KS ≈ 0.45–0.48, p = 0). The model is a description of the middle of the
   distribution.
2. **The contact map is a modelling choice, not an observable.** This is the
   sharpest difference from GNM. In a protein, physical distance between
   residues is measured independently of the fluctuations being predicted. Here,
   the graph is built from the *same return series* whose variances we then
   predict. Only the sector map avoids this, and with equal-sized sectors it
   turns out to be structurally incapable of ranking anything.
3. **The degree control absorbs most of the result.** ρ = 0.668 against a
   degree-only 0.527. The elastic machinery adds +0.141, not the whole 0.668.
   Anyone reading only the first number is being misled.
4. **The cutoff is a free parameter** and ρ varies with it (0.49–0.67 for
   partial correlation over the usable range). The sweep is reported in full
   rather than the best row alone, but there is no out-of-sample selection of
   the cutoff.
5. **Scripts 04 and 05 use defined, not derived, quantities**, and both come out
   negative or uninterpretable on real data. They are exploratory and labelled
   as such in their docstrings.
6. **Survivorship.** All 40 tickers were chosen from names that existed in 2005
   *and still trade today*. Companies that were acquired or went bankrupt are
   absent, which if anything biases the sample toward stability.
7. **No trading claim whatsoever.** Nothing here is a strategy, a signal, or a
   forecast of returns. It ranks volatility cross-sectionally, in-sample.

---

## References

- Bahar, I., Atilgan, A. R. & Erman, B. (1997). Direct evaluation of thermal
  fluctuations in proteins using a single-parameter harmonic potential.
  *Folding & Design*, 2(3), 173–181.
- Kritzman, M. & Li, Y. (2010). Skulls, financial turbulence, and risk
  management. *Financial Analysts Journal*, 66(5), 30–41.
- Ledoit, O. & Wolf, M. (2004). Honey, I shrunk the sample covariance matrix.
  *Journal of Portfolio Management*, 30(4), 110–119.
- Amihud, Y. (2002). Illiquidity and stock returns: cross-section and
  time-series effects. *Journal of Financial Markets*, 5(1), 31–56.
