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

def _save(fig, save_dir, stem):
    import matplotlib.pyplot as plt
    if not save_dir:
        plt.show()
        return
    os.makedirs(save_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        path = os.path.join(save_dir, f"{stem}.{ext}")
        fig.savefig(path, dpi=200)
        print(f"  figure saved -> {path}")
    plt.close(fig)


def plot_dag(result: dict, save_dir=None, stem="dag-ihdp", figsize=(12, 9), spread=0.9,
             legend_fontsize=12, legend_anchor=("upper left", (-1.08, 1.06))):
    """Figure 1: estimated DAG over V* with A_stab edge labels.  Contracted
    nodes and their edges are drawn in tomato.  legend_anchor = (loc, (x, y))
    places the legend at (x, y) in the coordinates of the layout; the default
    puts it in the empty space at the top left of the IHDP graph."""
    import networkx as nx
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.lines import Line2D

    A, names = result["adjacency"], result["node_names"]
    merged = set(result["resolution"].merged_nodes())
    m = A.shape[0]
    G = nx.DiGraph()
    G.add_nodes_from(range(m))
    G.add_weighted_edges_from((i, j, A[i, j]) for i in range(m) for j in range(m) if A[i, j] > 0)
    isolated = [i for i in range(m) if G.degree(i) == 0]
    if not isolated:
        pos = nx.spring_layout(G, seed=42, k=spread)
    else:
        # lay out the connected part, then put isolated nodes in a row beneath it
        core = G.subgraph([i for i in range(m) if i not in isolated])
        pos = nx.spring_layout(core, seed=42, k=spread, iterations=300)
        ys = [p[1] for p in pos.values()]
        y0 = min(ys) - 0.25 * (max(ys) - min(ys) + 1e-9)
        xs = np.linspace(-0.9, 0.9, len(isolated)) if len(isolated) > 1 else [0.0]
        pos.update({i: np.array([x, y0]) for i, x in zip(isolated, xs)})

    def wrap(name, per_line=2):
        parts = name.split("/")
        return "/\n".join("/".join(parts[i:i + per_line]) for i in range(0, len(parts), per_line))

    labels = {i: wrap(nm) for i, nm in enumerate(names)}
    # node_size is the marker area in pt^2: size each node so that its label fits
    diam = [max(39.0, 5.4 * max(len(t) for t in labels[i].split("\n")) + 14,
                11.0 * (labels[i].count("\n") + 1) + 16) for i in range(m)]
    sizes = [dm ** 2 for dm in diam]
    special = [(u, v) for u, v in G.edges() if u in merged or v in merged]
    normal = [e for e in G.edges() if e not in special]

    fig, ax = plt.subplots(figsize=figsize)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=sizes,
                           node_color=["tomato" if i in merged else "steelblue" for i in range(m)])
    nx.draw_networkx_labels(G, pos, ax=ax, labels=labels, font_size=9, font_color="white")
    common = dict(ax=ax, arrows=True, arrowsize=20, width=1.5, node_size=sizes)
    nx.draw_networkx_edges(G, pos, edgelist=normal, edge_color="gray", **common)
    nx.draw_networkx_edges(G, pos, edgelist=special, edge_color="tomato", style="dashed", **common)
    nx.draw_networkx_edge_labels(G, pos, ax=ax, font_size=8,
                                 edge_labels={(u, v): f"{d['weight']:.2f}"
                                              for u, v, d in G.edges(data=True)})
    handles = [mpatches.Patch(color="steelblue", label="Normal node"),
               Line2D([0], [0], color="gray", label="Normal edge")]
    if merged:   # legend entries for contracted nodes only when there are any
        handles[1:1] = [mpatches.Patch(color="tomato", label="Contracted node (merged)")]
        handles.append(Line2D([0], [0], color="tomato", ls="--", label="Contracted-node edge"))
    if legend_anchor is None:
        ax.legend(handles=handles, loc="best", fontsize=legend_fontsize, frameon=True)
    else:
        loc, xy = legend_anchor
        ax.legend(handles=handles, loc=loc, bbox_to_anchor=xy, bbox_transform=ax.transData,
                  fontsize=legend_fontsize, frameon=True, borderaxespad=0.0)
    ax.margins(0.12)
    ax.axis("off")
    fig.tight_layout()
    _save(fig, save_dir, stem)


def plot_spectral(result: dict, save_dir=None, stem="spectral-ihdp"):
    """Figure 2: eigenvalue spectrum and spectral gaps of the Chung Laplacian
    on V*, with the largest non-trivial gap marked by K_hat, and the
    Silhouette score against k."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    eig = np.asarray(result["eigenvalues"])
    gaps = np.diff(eig)
    K_hat = result["K_hat"]
    diag = result["diagnostics"]
    sil = diag["sil_scores"]
    ks = sorted(sil)

    style = {
        "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "pdf.fonttype": 42,
        "axes.linewidth": 1.2, "xtick.major.width": 1.2, "ytick.major.width": 1.2,
        "xtick.labelsize": 15, "ytick.labelsize": 15,
        "axes.labelsize": 18, "axes.titlesize": 20, "legend.fontsize": 15,
        "grid.color": "#c8c8c8", "grid.linewidth": 0.9,
    }
    kw = dict(lw=2.4, marker="o", ms=8)
    with plt.rc_context(style):
        fig, ax = plt.subplots(1, 3, figsize=(15.55, 3.66))
        ax[0].plot(np.arange(len(eig)), eig, color="#1f77b4", **kw)
        ax[0].set(title="Eigenvalue Spectrum", xlabel="Index", ylabel="Eigenvalue")
        ax[0].yaxis.set_major_locator(MaxNLocator(4))

        ax[1].plot(np.arange(len(gaps)), gaps, color="#e8492b", **kw)
        ax[1].axvline(K_hat - 1, color="navy", ls="--", lw=2.2,
                      label=rf"$\hat{{K}} = {K_hat}$ (non-trivial)")
        ax[1].set(title="Spectral Gaps", xlabel="Index", ylabel="Gap")
        ax[1].legend(loc="upper center")

        ax[2].plot(ks, [sil[k] for k in ks], color="#1f77b4", **kw)
        ax[2].set(title="Silhouette Score", xlabel=r"$k$", ylabel="Silhouette score")

        for a in ax:
            a.grid(True)
            a.xaxis.set_major_locator(MaxNLocator(integer=True))
        fig.tight_layout()
        _save(fig, save_dir, stem)


def plot_tsne(X: np.ndarray, clusters: np.ndarray, seed=SEED, save_dir=None, stem="tsne-ihdp"):
    """Figure 3: t-SNE of the standardized data coloured by CaSPECT cluster
    (Cluster 1 dark blue, Cluster 2 cyan)."""
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    X2 = TSNE(n_components=2, perplexity=min(30, len(X) - 1),
              random_state=seed).fit_transform(StandardScaler().fit_transform(X))
    palette = ["#1f77b4", "#17becf", "#ff7f0e", "#2ca02c", "#9467bd",
               "#d62728", "#8c564b", "#e377c2", "#7f7f7f"]
    fig, ax = plt.subplots(figsize=(7, 5))
    for c in sorted(np.unique(clusters)):
        msk = clusters == c
        ax.scatter(X2[msk, 0], X2[msk, 1], s=12, alpha=0.75, color=palette[c % len(palette)],
                   label=f"Cluster {c + 1} (N = {msk.sum():,})")
    ax.set(xlabel="dim 1", ylabel="dim 2")
    if len(np.unique(clusters)) > 2:
        ax.legend(loc="best", fontsize=8, markerscale=1.5, frameon=True)
    fig.tight_layout()
    _save(fig, save_dir, stem)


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
