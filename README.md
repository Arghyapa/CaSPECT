# CaSPECT: Causal Graph-Informed Subgroup Discovery via Directed Spectral Clustering

CaSPECT is a spectral clustering framework in which the representation of the units is derived from an **estimated causal graph over the variables** rather than from the geometry of the raw covariates. The resulting embedding is a *fixed linear map of the standardized variables whose loadings are determined by the causal topology*. CaSPECT is therefore a method for causal-graph-informed dimension reduction and subgroup discovery. It does **not** cluster unit-level counterfactual contrasts.

---

## Table of Contents

* [Overview](#-overview)
* [Method](#-method)
* [Hyperparameters](#-hyperparameters)
* [Repository Structure](#-repository-structure)
* [Installation](#️-installation)
* [Usage](#-usage)
* [Experiments](#-experiments)
---

# Overview

Given observational data on covariates, a treatment $Z$ and an outcome $Y$, CaSPECT builds a low-dimensional representation of the units whose directions are chosen by the estimated causal mechanism. Principal components choose directions by marginal variance, and kernel spectral clustering by isotropic similarity. CaSPECT then partitions the units in that representation.

1. **DAG formation.** The skeleton is recovered with a bootstrap-stabilized PC algorithm. Edge directions are set by the **Orientation Validation Score (OVS)**, which combines PC bootstrap evidence with DirectLiNGAM. Edges the OVS cannot orient go through a resolution hierarchy that ends in edge contraction.
2. **Edge weights.** Each directed edge is weighted by the magnitude of its backdoor-identified average causal effect (the *total* effect), estimated by OLS or by double machine learning (DML). The weight is then multiplied by its bootstrap inclusion frequency.
3. **Laplacian.** A PageRank-teleported transition matrix and **Chung's directed Laplacian** provide a spectral basis.
4. **Clustering.** The standardized data are projected onto the leading non-trivial eigenvectors, and $k$-means is applied.

CaSPECT should be useful when the treatment-relevant structure among the units is aligned with directions of strong causal propagation in the graph. One example is the household-structure split in the 401(k) analysis, where the covariates that separate the subgroups (marital status, two-earner status, family size) are strong causes in the graph. It should not be expected to outperform methods that cluster estimated effect functions when the heterogeneity is confined to the treatment–outcome edge and is invisible in the variable-level graph.

---

# Method

### Step 1: DAG formation

* Run PC at level $\alpha_n$ to get a CPDAG, then re-run PC on $B$ bootstrap resamples. Record the inclusion frequency $f_{uv}$ (the fraction of resamples in which $u$ and $v$ are adjacent; $f_{uv}=f_{vu}$) and the orientation frequency $f^{\to}_{uv}$ (the fraction in which $u\to v$ is returned). A resample that returns the edge undirected counts towards neither direction. Only edges with $f_{uv}\ge\theta$ enter the stable skeleton $\hat{\mathcal S}$.
* A per-variable Jarque–Bera test ($\alpha_{\mathrm{JB}}$) on OLS residuals gives $n_{\mathrm{NG}}$, the number of variables that reject Gaussianity. The LiNGAM weight is

  $$w_L = \frac{n_{\mathrm{NG}}}{q}w_{\max},\qquad w_{\mathrm{PC}} = 1-w_L .$$

* **Orientation Validation Score** (Eq. 2), for each edge in $\hat{\mathcal S}$:

  $$\mathrm{OVS}_{uv} = w_{\mathrm{PC}}\, f_{uv}\, e^{\mathrm{PC}}_{uv} + w_L\, e^{L}_{uv},\qquad
  e^{\mathrm{PC}}_{uv} = \rho_{uv}-\rho_{vu},\qquad
  e^{L}_{uv} = \mathrm{sign}\big(|\hat B^{L}_{uv}|-|\hat B^{L}_{vu}|\big),$$

  where $\rho_{uv}=f^{\to}_{uv}/f_{uv}$ and $\hat B^{L}_{uv}$ is the DirectLiNGAM coefficient of $u$ in the structural equation of $v$. The LiNGAM term compares **magnitudes**, because the coefficients are signed. Orient $u\to v$ if $\mathrm{OVS}_{uv}>\gamma$, orient $v\to u$ if $\mathrm{OVS}_{uv}<-\gamma$, and otherwise pass the edge on.
* **Resolution hierarchy** for $|\mathrm{OVS}_{uv}|\le\gamma$, with acyclicity checked after each step:
  1. *Acyclicity filter.* If exactly one orientation is cycle-free, use it.
  2. *Meek rules.* All four propagation rules, applied exhaustively.
  3. *Domain or temporal ordering* (`domain_order`).
  4. *Edge contraction.* Merge $u$ and $v$ into a node $N_S$, labelled by its members (e.g. `x11/x12` in the IHDP analysis).
* **Optional tiered background knowledge** (`tiers`, not used in the paper's analyses): ordered groups of variables, e.g. `[covariates], [treatment], [outcome]`. An edge between two tiers is oriented from the earlier tier to the later one *before* the resolution hierarchy, overriding the OVS; edges within a tier are oriented as above. This removes edges that point against the temporal order, such as edges from the outcome into a baseline covariate.

### Step 2: Causal edge weights

* For each directed edge $u\to v$, the backdoor set $\mathbf W_{uv}$ is read off $\hat G$ (the parents of $u$'s node). A RESET test at level $\alpha_{\mathrm{RESET}}$ routes the edge either to **OLS** (the coefficient on $u$ in the regression of $v$ on $u$ and $\mathbf W_{uv}$) or to **DML** with $n_{\mathrm{fold}}$-fold cross-fitting and GAM or random-forest nuisances:

  $$\hat\tau^{\mathrm{DML}}_{u\rightsquigarrow v} = \frac{\sum_i \tilde R^u_i\tilde R^v_i}{\sum_i(\tilde R^u_i)^2},\qquad \hat A_{uv} = |\hat\tau_{u\rightsquigarrow v}| .$$

* Stability weighting: $\hat A^{\mathrm{stab}}_{uv} = f_{uv}\,\hat A_{uv}$.
* **Merged nodes:** $\hat A^{\mathrm{stab}}_{N_S w} = |S|^{-1}\sum_{u\in S}\hat A^{\mathrm{stab}}_{uw}$ and $\hat A^{\mathrm{stab}}_{w N_S} = |S|^{-1}\sum_{u\in S}\hat A^{\mathrm{stab}}_{wu}$, where an absent edge counts as 0.

### Step 3: Chung Laplacian and spectral decomposition

$$\hat P = (1-\alpha_{\mathrm{PR}})\,\hat D^{-1}\hat{\mathbf A}^{\mathrm{stab}} + \frac{\alpha_{\mathrm{PR}}}{|\mathbf V^*|}\mathbf 1\mathbf 1^{\top}\quad\text{(Eq. 4, dangling rows of } \hat D^{-1}\hat{\mathbf A}^{\mathrm{stab}}\text{ replaced by the uniform row)}$$

$$\hat L = \mathbf I - \tfrac12\big(\hat\Pi^{1/2}\hat P\,\hat\Pi^{-1/2} + \hat\Pi^{-1/2}\hat P^{\top}\hat\Pi^{1/2}\big),\qquad \hat\Pi=\mathrm{diag}(\hat\pi)\quad\text{(Eq. 5)}$$

$\hat L$ is symmetric and positive semi-definite, with $\hat\lambda_1=0$ and $\hat{\boldsymbol\varphi}_1\propto\hat\pi^{1/2}$. The embedding dimension is the index of the largest *non-trivial* gap,

$$\hat K = \arg\max_{2\le j\le |\mathbf V^*|-1}(\hat\lambda_{j+1}-\hat\lambda_j),\qquad \hat{\boldsymbol\Phi}_{\hat K} = [\hat{\boldsymbol\varphi}_2,\dots,\hat{\boldsymbol\varphi}_{\hat K+1}] .$$

Indices start at 1, here and in Figures 2 and 5, where the gap $\hat\lambda_{j+1}-\hat\lambda_j$ is plotted at $j$ and the dashed line marks $j=\hat K$. The rule is a heuristic, and $\hat K$ is an embedding dimension, not a number of communities. Because the trivial eigenvector $\hat{\boldsymbol\varphi}_1$ is dropped, the last retained eigenvector $\hat{\boldsymbol\varphi}_{\hat K+1}$ lies above the selected gap, so that gap does not separate the retained eigenvectors from the discarded ones. The selected gap makes $\hat K$ consistent (Assumption 6); the stability of $\hat{\boldsymbol\Phi}_{\hat K}$ rests on the gap above it, $\lambda_{\hat K+2}-\lambda_{\hat K+1}$, which is taken as $+\infty$ when $\hat K=|\mathbf V^*|-1$ (as on 401(k)). The number of clusters $k^*$ is chosen separately, in Step 4.

### Step 4: Causal spectral embedding and clustering

$$\tilde{\mathbf X} = \mathbf X^{\mathrm{std}}\,\hat{\boldsymbol\Phi}_{\hat K}\in\mathbb R^{n\times\hat K}\quad\text{(Eq. 7)},$$

where $\mathbf X^{\mathrm{std}}$ has one standardized column per element of $\mathbf V^*$; a merged node is the element-wise average of its members' standardized columns. $k$-means is run for $k\in\{2,\dots,k_{\max}\}$. $k^*$ maximizes the Silhouette score, and the Gap statistic is reported alongside.

---

# Hyperparameters

The defaults are the configuration used throughout the paper (Table 3):

| Symbol | Argument | Meaning | Value |
|---|---|---|---|
| $M$ | `M` | Monte Carlo replications (simulation) | 100 |
| $B$ | `B` | Bootstrap resamples for PC | 100 |
| $\alpha_n$ | `alpha_ci` | PC conditional-independence level | 0.05 |
| $\theta$ | `theta` | Skeleton stability threshold | 0.55 |
| $\gamma$ | `gamma` | Edge orientation threshold | 0.15 |
| $w_{\max}$ | `w_max` | Cap on the LiNGAM weight | 0.20 |
| $w_{\mathrm{PC}}$ | — | PC weight, $1-w_L$ | 0.80 |
| $\alpha_{\mathrm{JB}}$ | `alpha_jb` | Jarque–Bera level | 0.10 |
| $\alpha_{\mathrm{RESET}}$ | `alpha_reset` | RESET test level | 0.05 |
| $\alpha_{\mathrm{PR}}$ | `alpha_pr` | PageRank teleportation | 0.15 |
| $n_{\mathrm{fold}}$ | `n_fold` | DML cross-fitting folds | 5 |
| $k_{\max}$ | `k_max` | Largest $k$ searched | 9 |
| $q$ | — | Variables in the simulation | 8 |
| $\rho$ | — | DGP edge probability | 0.35 |

---

# Repository Structure

```text
├── LICENSE
├── README.md
├── requirements.txt       
├── Images/                 the figures as they appear in the paper
│   ├── dag-ihdp.pdf        estimated DAG for IHDP (Figure 1)
│   ├── spectral-ihdp.pdf   spectrum, spectral gaps and Silhouette scores for IHDP (Figure 2)
│   ├── tsne-ihdp.pdf       t-SNE of the IHDP clusters (Figure 3)
│   ├── dag-401k.pdf        estimated DAG for 401(k) (Figure 4)
│   ├── spectral_401k.pdf   spectrum, spectral gaps and Silhouette scores for 401(k) (Figure 5)
│   └── tsne-401k.pdf       t-SNE of the 401(k) clusters (Figure 6)
├── datasets/
│   ├── ihdp.csv            IHDP NPCI replicate 1, no header line (Section 8.1)
│   └── 401(k).csv          SIPP 401(k) eligibility data (Section 8.2)
└── src/
    ├── caspect.py          the CaSPECT pipeline (Algorithm 1) and quick-look plots
    ├── simulation_full.py  simulation study and ablation (Section 6: Tables 4-7)
    ├── analysis_utils.py   shared command-line options and reporting for the case studies
    ├── paper_figures.py    Figures 1-6, drawn at their printed size
    ├── ihdp.py             Section 8.1 (Tables 9-11, Figures 1-3)
    └── 401k.py             Section 8.2 (Tables 12-14, Figures 4-6)
```

---

# Installation

```bash
git clone https://github.com/Arghyapa/CaSPECT.git
cd CaSPECT
pip install -r requirements.txt
```

`requirements.txt` pins the exact versions with which the paper's tables and figures were produced. Install them to reproduce the results exactly: with other versions the numbers should agree, but the t-SNE layouts (Figures 3 and 6) can differ, because scikit-learn's t-SNE coordinates change between releases. One exception even with the pinned versions: Figure 3 in the paper keeps the t-SNE layout of the originally submitted figure, so `ihdp.py` draws the same clusters with a different arrangement of the points. Figures 1, 2, 4, 5 and 6 are reproduced as printed.

`causal-learn` (PC), `lingam` (DirectLiNGAM) and `pygam` (GAM nuisances) are used when available. If they are missing, the pipeline falls back to a built-in PC, drops the LiNGAM term, or uses random forests, respectively. `joblib` (parallel replications, `--n-jobs`) and `tabulate` (nicer tables) are optional for the simulation study.

---

# Usage

### Python API

```python
import sys; sys.path.insert(0, "src")
from caspect import caspect, edge_summary

result = caspect(
    X,                                   # n x q array: covariates, treatment, outcome
    var_names=names,
    treat_idx="treat", outcome_idx="y",
    domain_order=None,                   # optional, earliest first
    tiers=None,                          # optional, e.g. [covariates, ["treat"], ["y"]]
    seed=11,                             # random initialization (see below)
    visualise=True, save_dir="figures",  # quick-look plots
)
result["clusters"]        # labels 0..k*-1, ordered by decreasing cluster size
result["K_hat"], result["k_star"]
result["node_names"]      # V*, merged nodes joined by '/'
edge_summary(result)      # edge list as in Tables 9 and 12
```

The `seed` argument drives the bootstrap, DirectLiNGAM, cross-fitting and $k$-means steps, and the estimated graph and partition can depend on it (see Experiments). `visualise=True` draws quick-look versions of the figures; the paper's figures are produced by `ihdp.py` and `401k.py`, which call `paper_figures.py`. Those figures are drawn at the width they occupy in the paper (column or text width), so their font sizes are the printed sizes.

Ablations: `pc_only=True` (A1, $e^L_{uv}=0$), `no_stability=True` (A2, $f_{uv}=1$), `symmetrise=True` (A3, symmetrization instead of contraction). The old entry point `CSC_PC_PIPELINE` is kept as a wrapper and accepts the old argument names (`tau`, `w_L_max`, `dml_k`).

### Simulation study

```bash
cd src
python simulation_full.py                         # Tables 4-7 with M = 100 (several hours on one core)
python simulation_full.py --part S1 --n 1000      # one setting / sample size
python simulation_full.py --part ablation         # ablation only (Table 7)
```

### Case studies

```bash
cd src
python ihdp.py                  # Section 8.1: Tables 9-11, Figures 1-3 (seed 11)
python 401k.py                  # Section 8.2: Tables 12-14, Figures 4-6 (seed 11)
python ihdp.py --no-plots       # tables only
```

# Experiments

## Simulation study (Section 6) and baselines (Section 7)

The DGP is a linear SEM on $q=8$ variables $\{X_1,\dots,X_6,Z,Y\}$ with a random topological order. Edges are included with probability $\rho=0.35$, and $\beta_{uv}\sim s_{uv}\cdot\mathrm{Unif}(0.3,0.8)$ with a Rademacher sign. Three planted clusters of about $n/3$ units each differ only in the treatment intercept, $Z_i=\eta_c+\sum_{u\in\mathrm{Pa}(Z)}\beta_{uZ}X_{iu}+\varepsilon_{iZ}$ with $\eta=(-1,0,+1)$. Because the coefficients are shared, $\tau_1=\tau_2=\tau_3$: this is a **propensity-shift benchmark**, so the ARI column tests something other than recovery of effect heterogeneity.

| Setting | Description |
|---|---|
| S1 | Linear DAG, standardized $t_5$ errors (all assumptions hold), $n\in\{500,1000,2000\}$ |
| S2 | Mixed linearity: the three largest-$\lvert\beta\rvert$ edges enter as $\beta_{uv}\sin(\pi u)$ |
| S3 | Latent confounder $H\sim\mathcal N(0,1)$ on two variables $a,b\notin\{Z,Y\}$, $\zeta_a=\zeta_b=0.4$ |
| Ablation | S1, $n=1000$: A1 PC-only orientation, A2 no stability weighting, A3 symmetrization |
| Baselines | S1, $n=1000$: $k$-means and spectral clustering on $\mathbf X$, causal $k$-means, hierarchical causal clustering, R-learner + $k$-means, causal forest + $k$-means |

The metrics are:

* ARI against the planted labels.
* $\mathrm{Acc}_{\mathrm{or}}$: the share of stable-skeleton edges whose final direction matches $G_0$.
* Cluster-level $\mathrm{Bias}_c$ and $\mathrm{RMSE}_c$ of the DML estimate. Each estimate is restricted to the estimated cluster that the Hungarian algorithm matches to planted cluster $c$.

All methods share the $k$-selection rule, the DML estimator and the matching. The baseline table (Table 8) reports $z=\Delta/\mathrm{SE}(\Delta)$ for $\Delta=\mathrm{ARI}_{\text{method}}-\mathrm{ARI}_{\text{CaSPECT}}$. `simulation_full.py` reproduces the three settings and the ablation; the baseline comparison is not included in this repository.

## IHDP (Section 8.1)

The data are NPCI replicate 1: 747 infants, 139 treated, 25 covariates. The observed outcome takes negative values, so it is shifted to be positive and Box-Cox transformed ($\hat\lambda=0.136$); the pipeline runs on $q=27$ variables. In the reported run (seed 11), contraction merges `x11/x12` and `x22/x23`, the gap rule selects $\hat K=4$ and the Silhouette score selects $k^*=2$:

| Sample | $N_1$ | $N_0$ | Naive ACE (Box-Cox) | Ground truth $\bar\tau$ (raw) |
|---|---|---|---|---|
| Global | 139 | 608 | +0.8131 | +4.0161 |
| Cluster 1 | 1 | 508 | N/A | +4.2402 |
| Cluster 2 | 138 | 100 | +0.4031 (95% CI [0.325, 0.481]) | +3.5368 |

The treated infants are concentrated in Cluster 2, whose ground-truth effect is smaller than that of the almost entirely control Cluster 1. This is evidence of structural heterogeneity, partly mechanical because the treatment column is projected, and it rests on a single replicate.

Three cautions apply. **(i)** The result is sensitive to the random initialization: across 21 seeds (0–20) this two-cluster partition appears in four; in most others the Silhouette criterion selects seven to nine clusters, and in four the outcome is merged with covariates. **(ii)** $\hat K=4$ wins over $\hat K=24$ by a gap difference of only 0.0003. **(iii)** The edge `y → x15` points from the outcome into a baseline covariate and cannot be read causally.

## 401(k) (Section 8.2)

The treatment is `e401` (3,682 of 9,915 households eligible) and the outcome is `net_tfa`, signed-log inside the pipeline only, with ten covariates. The global and cluster-level ACEs come from a standalone DML procedure on the dollar scale, outside the DAG. In the reported run (seed 11), no contraction occurs, `e401 → net_tfa` stays in the graph, the gap rule selects $\hat K=11$ (all non-trivial eigenvectors) and the Silhouette score selects $k^*=2$:

| Sample | $N$ | Eligible | DML ACE (\$), 95% CI |
|---|---|---|---|
| Global | 9,915 | 3,682 | 9,345 [8,364, 10,326] |
| Cluster 1 (married, dual-earner) | 5,262 | 2,070 | 8,485 [7,020, 9,950] |
| Cluster 2 (mostly single) | 4,653 | 1,612 | 10,063 [8,822, 11,305] |

The partition is stable: 16 of 21 seeds (0–20) return it, with cluster sizes within eight households, and 13 return the same graph. The larger estimate in Cluster 2 is an **exploratory** hypothesis: the intervals overlap, no test of equality is made, and Cluster 1's estimate varies from \$7,979 to \$10,404 across seeds. The Silhouette score at $k=2$ is only 0.153.

---
