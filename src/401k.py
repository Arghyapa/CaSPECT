"""
CaSPECT on the 401(k) data (Section 8.2 of the paper).

Data: datasets/401(k).csv, 9,915 households from the SIPP (Poterba et al.,
1995).  Treatment: e401 (401(k) eligibility, 3,682 eligible); outcome: net_tfa
(net total financial assets); ten pre-treatment covariates: age, inc, fsize,
educ, marr, twoearn, pira, db, hown, nifa.  Inside the pipeline the outcome
enters on the signed-log scale, y -> sign(y) log(1 + |y|), because of its
skewness, extreme outliers and spike at zero.  The global and cluster-level
ACEs are estimated separately, by a standalone DML procedure on the dollar
scale and outside the DAG.

Settings (the defaults of this script, as reported in the paper):
  * hyperparameters of Table 3 (B = 100, theta = 0.55, gamma = 0.15,
    w_max = 0.20, ...);
  * no background knowledge;
  * k selected by the Silhouette score;
  * random seed 11.  The seed drives the bootstrap, DirectLiNGAM,
    cross-fitting, k-means and t-SNE steps.  Across 21 random
    initializations (seeds 0-20), 16 return this two-cluster partition
    (cluster sizes within eight households of it) and 13 the same graph.

Output, matching the paper:
  * spectral choices (K_hat = 11, k* = 2) and the full edge list of G_hat,
    from which Table 12 is taken;
  * cluster sizes and the profiles of Table 13 (original scale);
  * Table 14: standalone DML ACEs in dollars with 95% intervals;
  * the income-distribution figures quoted in Section 8.2.2;
  * Figures 4-6 as PDF and PNG: dag-401k, spectral_401k, tsne-401k.

Run from the src/ folder of the repository:

    python k401.py                 # reproduces Section 8.2 (seed 11)
    python k401.py --no-plots      # tables only
    python k401.py --seed 0        # another random initialization
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_utils import (DATA_DIR, cluster_sizes, common_parser, header,  # noqa: E402
                            pipeline_kwargs, profiles, report_structure, section)
from caspect import caspect, dml_ace                                         # noqa: E402
import paper_figures                                                           # noqa: E402

SEED = 11                                   # the run reported in Section 8.2
TREATMENT, OUTCOME = "e401", "net_tfa"
COVARIATES = ["age", "inc", "fsize", "educ", "marr", "twoearn", "pira", "db", "hown", "nifa"]
TEMPORAL_TIERS = [COVARIATES, [TREATMENT], [OUTCOME]]


# ═════════════════════════════════════════════════════════════════════════════
#  Data and estimates
# ═════════════════════════════════════════════════════════════════════════════

def load(path=os.path.join(DATA_DIR, "401(k).csv")):
    """Return the pipeline data (covariates, e401, signed-log net_tfa) and the raw file."""
    raw = pd.read_csv(path)
    df = raw[COVARIATES].copy()
    df[TREATMENT] = raw[TREATMENT].values
    y = raw[OUTCOME].values
    df[OUTCOME] = np.sign(y) * np.log1p(np.abs(y))      # signed-log for the pipeline only
    return df, raw


def dml_table(raw: pd.DataFrame, clusters: np.ndarray, seed: int) -> pd.DataFrame:
    """Table 14: standalone DML ACE of e401 on net_tfa (dollars), globally and within each cluster."""
    y, t, W = raw[OUTCOME].values, raw[TREATMENT].values, raw[COVARIATES].values
    rows = []
    for name, m in [("Global", np.ones(len(y), bool))] + \
                   [(f"Cluster {c + 1}", clusters == c) for c in sorted(np.unique(clusters))]:
        n1, n0 = int(t[m].sum()), int((1 - t[m]).sum())
        if min(n1, n0) < 2:
            rows.append(dict(sample=name, N=int(m.sum()), eligible=n1, ACE_usd=np.nan,
                             se=np.nan, ci_low=np.nan, ci_high=np.nan))
            continue
        est, se = dml_ace(y[m], t[m], W[m], seed=seed, return_se=True)
        rows.append(dict(sample=name, N=int(m.sum()), eligible=n1, ACE_usd=est, se=se,
                         ci_low=est - 1.96 * se, ci_high=est + 1.96 * se))
    return pd.DataFrame(rows)


def income_summary(raw: pd.DataFrame, clusters: np.ndarray) -> pd.DataFrame:
    """Income distribution by cluster (Section 8.2.2)."""
    inc = raw["inc"].values
    q80 = np.quantile(inc, 0.8)
    rows = []
    for c in sorted(np.unique(clusters)):
        x = inc[clusters == c]
        rows.append({"cluster": c + 1, "median": np.median(x), "q25": np.quantile(x, 0.25),
                     "q75": np.quantile(x, 0.75), "max": x.max(),
                     "n_above_150k": int((x > 150_000).sum()),
                     "share_top_quintile": float((x > q80).mean())})
    return pd.DataFrame(rows)


# ═════════════════════════════════════════════════════════════════════════════
#  Checks
# ═════════════════════════════════════════════════════════════════════════════

def check_spectrum(result: dict, tol: float = 1e-8):
    """Figure 5 must show the spectrum of the Laplacian on V*: |V*| eigenvalues,
    the smallest equal to zero (Chung's Laplacian is PSD with phi_1 ~ pi^{1/2})."""
    eig = np.asarray(result["eigenvalues"])
    m = len(result["node_names"])
    if len(eig) != m:
        raise RuntimeError(f"{len(eig)} eigenvalues for |V*| = {m} nodes: the Laplacian "
                           "was not computed on the post-contraction node set.")
    if abs(eig[0]) > tol or eig.min() < -tol:
        raise RuntimeError(f"lambda_1 = {eig[0]:.3g}; Chung's Laplacian is PSD with lambda_1 = 0.")


# ═════════════════════════════════════════════════════════════════════════════
#  Figures 4-6
# ═════════════════════════════════════════════════════════════════════════════

def plot_dag(result: dict, save_dir=None, stem="dag-401k"):
    """Figure 4: estimated DAG over V* with A_stab edge weights, at column width,
    rounded-box nodes, legend at the top right."""
    paper_figures.plot_dag(result, save_dir, stem, spring_k=1.2, width_in=paper_figures.COLUMN_WIDTH_IN,
                           height_in=3.5, legend_loc="upper right", node_shape="box")


def plot_spectral(result: dict, save_dir=None, stem="spectral_401k"):
    """Figure 5: eigenvalues, spectral gaps (dashed line at j = K_hat) and Silhouette scores."""
    paper_figures.plot_spectral(result, save_dir, stem)


def plot_tsne(X: np.ndarray, clusters: np.ndarray, seed=SEED, save_dir=None, stem="tsne-401k"):
    """Figure 6: t-SNE of the standardized data coloured by CaSPECT cluster."""
    paper_figures.plot_tsne(X, clusters, seed, save_dir, stem)


# ═════════════════════════════════════════════════════════════════════════════

def main(argv=None):
    ap = common_parser(__doc__, default_fig_dir="figures/401k")
    ap.set_defaults(seed=SEED)
    ap.add_argument("--temporal-tiers", action="store_true",
                    help="tiered background knowledge: covariates < e401 < net_tfa (not used in the paper)")
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore")

    df, raw = load()
    treat = df[TREATMENT].values
    header(f"CaSPECT  -  401(k)   (n = {len(df):,}, eligible = {int(treat.sum()):,}, q = {df.shape[1]})")
    print(f"  seed  : {args.seed}" + ("   (the run reported in the paper)" if args.seed == SEED else ""))
    print("  tiers : " + ("covariates < e401 < net_tfa" if args.temporal_tiers else "none"))
    print("  k     : selected by the Silhouette score")

    kwargs = pipeline_kwargs(args)
    kwargs["visualise"] = False          # Figures 4-6 are drawn below, in the paper's style
    result = caspect(df.values, var_names=list(df.columns), treat_idx=TREATMENT,
                     outcome_idx=OUTCOME, tiers=TEMPORAL_TIERS if args.temporal_tiers else None, **kwargs)
    clusters = result["clusters"]

    report_structure(result)          # spectral choices and the full edge list (Table 12)
    if result["eigenvalues"] is not None:
        check_spectrum(result)
        g = np.diff(result["eigenvalues"])
        top = np.argsort(-g[1:])[:2] + 1
        print(f"  eigenvalues on V*         : |V*| = {len(result['node_names'])}, "
              f"lambda_1 = {result['eigenvalues'][0] + 0.0:.1e}, "
              f"edges = {result['resolution'].G_star.number_of_edges()}")
        print("  two largest non-trivial gaps: " +
              ", ".join(f"lambda_{j + 2} - lambda_{j + 1} = {g[j]:.4f}" for j in top))

    section("Cluster sizes")
    print(cluster_sizes(clusters, treat).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    section("Mean profiles by cluster (Table 13; original scale, dollars and proportions)")
    with pd.option_context("display.width", 200):
        print(profiles(raw, clusters, COVARIATES + [TREATMENT, OUTCOME]).round(3).to_string())

    section("Table 14: standalone DML ACE of e401 on net_tfa (dollars)")
    print(dml_table(raw, clusters, seed=args.seed).to_string(
        index=False, float_format=lambda v: f"{v:,.1f}"))
    print("\n  The cluster-level estimates are conditional on a partition that depends on\n"
          "  net_tfa (a projected column); no test of equality between clusters is made.")

    section("Income distribution by cluster (Section 8.2.2)")
    print(income_summary(raw, clusters).to_string(index=False, float_format=lambda v: f"{v:,.3f}"))

    if not args.no_plots and result["eigenvalues"] is not None:
        section("Figures 4-6")
        save_dir = args.fig_dir or None
        plot_dag(result, save_dir)
        plot_spectral(result, save_dir)
        plot_tsne(df.values, clusters, seed=args.seed, save_dir=save_dir)
    return result


if __name__ == "__main__":
    main()
