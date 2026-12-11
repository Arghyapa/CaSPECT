"""
CaSPECT on IHDP, NPCI replicate 1 (Section 8.1 of the paper).

Data: datasets/ihdp.csv has no header line.  Its columns are treatment,
y_factual, y_cfactual, mu0, mu1 and the 25 covariates x1..x25: 747 infants,
139 of them treated.  The observed outcome takes negative values, so it is
shifted to be positive and then Box-Cox transformed (lambda_hat = 0.136).  The
pipeline runs on x1..x25, treat and the transformed outcome y (q = 27).

Settings (the defaults of this script, as reported in the paper):
  * hyperparameters of Table 3 (B = 100, theta = 0.55, gamma = 0.15,
    w_max = 0.20, ...);
  * no background knowledge;
  * k selected by the Silhouette score;
  * random seed 11.  The seed drives the bootstrap, DirectLiNGAM,
    cross-fitting, k-means and t-SNE steps.  The IHDP graph and partition
    depend strongly on it: the two-cluster partition analysed in the paper
    is returned in four of 21 random initializations (seeds 0-20).

Output, matching the paper:
  * Spectral choices (K_hat = 4, k* = 2) and the full edge list of G_hat,
    from which Table 9 is taken;
  * cluster sizes and the profiles of Table 10;
  * Table 11: the naive within-cluster ACE on the Box-Cox scale (Welch) and
    the ground-truth cluster effects mean(mu1 - mu0) on the raw scale;
  * Figures 1-3 as PDF and PNG: dag-ihdp, spectral-ihdp, tsne-ihdp.

Run from the src/ folder of the repository:

    python ihdp.py                 # reproduces Section 8.1 (seed 11)
    python ihdp.py --no-plots      # tables only
    python ihdp.py --seed 0        # another random initialization
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_utils import (DATA_DIR, ace_table, cluster_sizes, common_parser,  # noqa: E402
                            header, pipeline_kwargs, profiles, report_structure, section)
from caspect import caspect                                                     # noqa: E402
import paper_figures                                                           # noqa: E402

SEED = 11                                   # the run reported in Section 8.1
TREATMENT, OUTCOME = "treat", "y"
COVARIATES = [f"x{i}" for i in range(1, 26)]
TEMPORAL_TIERS = [COVARIATES, [TREATMENT], [OUTCOME]]
# the six covariates with the largest standardized difference between the clusters (Table 10)
TABLE10_COLUMNS = ["x15", "x6", "x9", "x13", "x24", "x16", TREATMENT, OUTCOME]


# ═════════════════════════════════════════════════════════════════════════════
#  Data
# ═════════════════════════════════════════════════════════════════════════════

def load(path=os.path.join(DATA_DIR, "ihdp.csv")):
    """Return the pipeline data (x1..x25, treat, Box-Cox y), the raw file and lambda."""
    raw = pd.read_csv(path, header=None)              # the file has no header line
    raw.columns = ["treat", "y_factual", "y_cfactual", "mu0", "mu1"] + COVARIATES
    y = raw["y_factual"].values
    y_bc, lam = stats.boxcox(y - y.min() + 1.0)       # shift to positive, then Box-Cox
    df = raw[COVARIATES].copy()
    df[TREATMENT] = raw["treat"].values
    df[OUTCOME] = y_bc
    return df, raw, lam


# ═════════════════════════════════════════════════════════════════════════════
#  Checks
# ═════════════════════════════════════════════════════════════════════════════

def check_spectrum(result: dict, tol: float = 1e-8):
    """Figure 2 must show the spectrum of the Laplacian on V*: |V*| eigenvalues,
    the smallest equal to zero (Chung's Laplacian is PSD with phi_1 ~ pi^{1/2})."""
    eig = np.asarray(result["eigenvalues"])
    m = len(result["node_names"])
    if len(eig) != m:
        raise RuntimeError(f"{len(eig)} eigenvalues for |V*| = {m} nodes: the Laplacian "
                           "was not computed on the post-contraction node set.")
    if abs(eig[0]) > tol or eig.min() < -tol:
        raise RuntimeError(f"lambda_1 = {eig[0]:.3g}; Chung's Laplacian is PSD with lambda_1 = 0.")


# ═════════════════════════════════════════════════════════════════════════════
#  Figures 1-3
# ═════════════════════════════════════════════════════════════════════════════

def plot_dag(result: dict, save_dir=None, stem="dag-ihdp"):
    """Figure 1: estimated DAG over V* with A_stab edge weights, at text width,
    rounded-box nodes as in Figure 4, legend at the top left."""
    paper_figures.plot_dag(result, save_dir, stem, spring_k=0.9, width_in=paper_figures.TEXT_WIDTH_IN,
                           height_in=4.4, legend_loc="upper left", node_shape="box")


def plot_spectral(result: dict, save_dir=None, stem="spectral-ihdp"):
    """Figure 2: eigenvalues, spectral gaps (dashed line at j = K_hat) and Silhouette scores."""
    paper_figures.plot_spectral(result, save_dir, stem)


def plot_tsne(X: np.ndarray, clusters: np.ndarray, seed=SEED, save_dir=None, stem="tsne-ihdp"):
    """Figure 3: t-SNE of the standardized data coloured by CaSPECT cluster."""
    paper_figures.plot_tsne(X, clusters, seed, save_dir, stem)


# ═════════════════════════════════════════════════════════════════════════════

def main(argv=None):
    ap = common_parser(__doc__, default_fig_dir="figures/ihdp")
    ap.set_defaults(seed=SEED)
    ap.add_argument("--temporal-tiers", action="store_true",
                    help="tiered background knowledge: covariates < treat < y (not used in the paper)")
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore")

    df, raw, lam = load()
    treat = df[TREATMENT].values
    tau = (raw["mu1"] - raw["mu0"]).values
    header(f"CaSPECT  -  IHDP NPCI replicate 1   (n = {len(df):,}, treated = {int(treat.sum())}, "
           f"q = {df.shape[1]}, Box-Cox lambda = {lam:.3f})")
    print(f"  seed  : {args.seed}" + ("   (the run reported in the paper)" if args.seed == SEED else ""))
    print("  tiers : " + ("covariates < treat < y" if args.temporal_tiers else "none"))
    print("  k     : selected by the Silhouette score")

    kwargs = pipeline_kwargs(args)
    kwargs["visualise"] = False          # Figures 1-3 are drawn below, in the paper's style
    result = caspect(df.values, var_names=list(df.columns), treat_idx=TREATMENT,
                     outcome_idx=OUTCOME, tiers=TEMPORAL_TIERS if args.temporal_tiers else None, **kwargs)
    clusters = result["clusters"]

    report_structure(result)          # spectral choices and the full edge list (Table 9)
    if result["eigenvalues"] is not None:
        check_spectrum(result)
        g = np.diff(result["eigenvalues"])
        top = np.argsort(-g[1:])[:2] + 1
        print(f"  eigenvalues on V*         : |V*| = {len(result['node_names'])}, "
              f"lambda_1 = {result['eigenvalues'][0] + 0.0:.1e}")
        print("  two largest non-trivial gaps: " +
              ", ".join(f"lambda_{j + 2} - lambda_{j + 1} = {g[j]:.4f}" for j in top))

    section("Cluster sizes")
    print(cluster_sizes(clusters, treat).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    section("Mean profiles by cluster (Table 10; y on the Box-Cox scale)")
    print(profiles(df, clusters, TABLE10_COLUMNS).round(3).to_string())
    section("Mean profiles by cluster, all variables")
    with pd.option_context("display.width", 200, "display.max_columns", 40):
        print(profiles(df, clusters, list(df.columns)).round(3).to_string())

    section("Table 11: naive ACE (Box-Cox scale) and ground-truth effect (raw scale)")
    tbl = ace_table(treat, df[OUTCOME].values, clusters)
    truth = [tau.mean()] + [tau[clusters == c].mean() for c in sorted(np.unique(clusters))]
    tbl.insert(4, "true_tau_raw", truth)
    print(tbl.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    print("\n  ACE: difference in means with Welch's test on the Box-Cox scale.\n"
          "  true_tau_raw: mean(mu1 - mu0) within the cluster, from the simulated\n"
          "  potential outcomes, on the raw score scale.  The two scales differ.")

    if not args.no_plots and result["eigenvalues"] is not None:
        section("Figures 1-3")
        save_dir = args.fig_dir or None
        plot_dag(result, save_dir)
        plot_spectral(result, save_dir)
        plot_tsne(df.values, clusters, seed=args.seed, save_dir=save_dir)
    return result


if __name__ == "__main__":
    main()
