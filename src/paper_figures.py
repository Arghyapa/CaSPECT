"""
Figures of the paper's empirical section, drawn at their printed size.

    plot_dag       Figures 1 and 4: the estimated DAG over V*
    plot_spectral  Figures 2 and 5: eigenvalues, spectral gaps and Silhouette scores
    plot_tsne      Figures 3 and 6: t-SNE of the standardized data by cluster

Each figure is produced at the width it occupies in the paper (column width
216.24 pt or text width 455.24 pt), so the font sizes set here are the sizes
that appear in print.  ihdp.py and 401k.py call these functions with the
settings used for the paper.
"""

import os
import warnings

import numpy as np

COLUMN_WIDTH_IN = 216.24 / 72        # sn-jnl two-column layout
TEXT_WIDTH_IN = 455.24 / 72

NODE_C, EDGE_C, MERGE_C = "#3f75a8", "#7f7f7f", "#e0573f"
TSNE_PALETTE = ["#1f77b4", "#17becf", "#ff7f0e", "#2ca02c", "#9467bd",
                "#d62728", "#8c564b", "#e377c2", "#7f7f7f"]


def _save(fig, save_dir, stem, png_dpi=300, pdf_dpi=None):
    import matplotlib.pyplot as plt
    if not save_dir:
        plt.show()
        return
    os.makedirs(save_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        path = os.path.join(save_dir, f"{stem}.{ext}")
        fig.savefig(path, dpi=png_dpi if ext == "png" else pdf_dpi)
        print(f"  figure saved -> {path}")
    plt.close(fig)


# ═════════════════════════════════════════════════════════════════════════════
#  Figures 1 and 4: estimated DAG
# ═════════════════════════════════════════════════════════════════════════════

def plot_dag(result, save_dir=None, stem="dag", spring_k=1.0, width_in=COLUMN_WIDTH_IN,
             height_in=3.0, legend_loc="upper right", node_shape="box",
             node_pt=7.5, edge_pt=6.5, legend_pt=7.0):
    """Estimated DAG over V* with A_stab edge weights.

    Node positions come from networkx's spring layout (seed 42, k = spring_k).
    Nodes are circles (node_shape="circle") or rounded boxes ("box") sized to
    their labels.  Arrows end at the node outline, and an edge whose straight
    line would cross another node is drawn as a gentle arc around it.  Each
    edge weight is placed where it overlaps nodes, arrowheads and earlier
    weights the least.  Contracted nodes and their edges are drawn in tomato,
    the edges dashed.  The nodes (fill and white label) are rasterized at
    600 dpi in the PDF, so that it contains no white text."""
    import networkx as nx
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch
    from matplotlib.path import Path
    from matplotlib.transforms import Bbox

    A, names = result["adjacency"], result["node_names"]
    m = A.shape[0]
    G = nx.DiGraph()
    G.add_nodes_from(range(m))
    G.add_weighted_edges_from((i, j, A[i, j]) for i in range(m) for j in range(m) if A[i, j] > 0)
    pos = nx.spring_layout(G, seed=42, k=spring_k)
    merged = set(result["resolution"].merged_nodes())
    P = np.array([pos[i] for i in range(m)])

    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                         "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(width_in, height_in))
        fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
        pad_x, pad_y = 0.17, 0.06
        ax.set_xlim(P[:, 0].min() - pad_x, P[:, 0].max() + pad_x)
        ax.set_ylim(P[:, 1].min() - pad_y, P[:, 1].max() + pad_y + 0.10)   # room for the legend
        ax.axis("off")
        to_px, to_data = ax.transData.transform, ax.transData.inverted().transform

        # nodes
        texts = {}
        fill = {i: MERGE_C if i in merged else NODE_C for i in range(m)}
        if node_shape == "circle":
            for i in range(m):
                label = names[i].replace("/", "/\n") if i in merged else names[i]
                texts[i] = ax.text(*pos[i], label, ha="center", va="center", fontsize=node_pt,
                                   color="white", fontweight="bold", zorder=4, linespacing=1.0)
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            fs_px = node_pt * fig.dpi / 72
            half = {i: max(texts[i].get_window_extent(renderer).width,
                           texts[i].get_window_extent(renderer).height) / 2 for i in range(m)}
            # one radius that fits most labels; a longer label gets a circle just big enough
            base_r = sorted(half.values())[int(0.75 * (m - 1))] + 0.20 * fs_px
            radius_px = {i: max(base_r, half[i] + 0.38 * fs_px) for i in range(m)}
            for i in range(m):
                texts[i].set_bbox(dict(boxstyle=f"circle,pad={(radius_px[i] - half[i]) / fs_px:.4f}",
                                       fc=fill[i], ec="white", lw=0.5))
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            centre_px = {i: to_px(P[i]) for i in range(m)}

            def blocks(pt, k):                     # does pt fall on node k?
                return np.hypot(*(pt - centre_px[k])) <= radius_px[k] + 0.25 * fs_px

            def trim(pts, u, v):
                return [p for p in pts
                        if np.hypot(*(p - centre_px[u])) > radius_px[u] + 0.3
                        and np.hypot(*(p - centre_px[v])) > radius_px[v] + 1.2]
            n_curve = 120
        elif node_shape == "box":
            for i in range(m):
                texts[i] = ax.text(*pos[i], names[i], ha="center", va="center", fontsize=node_pt,
                                   color="white", fontweight="bold", zorder=4,
                                   bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.6",
                                             fc=fill[i], ec="white", lw=0.5))
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            ext = {i: texts[i].get_bbox_patch().get_window_extent(renderer) for i in range(m)}
            boxes_px = [ext[i].expanded(1.15, 1.35) for i in range(m)]

            def inside(pt, bb):
                return bb.x0 <= pt[0] <= bb.x1 and bb.y0 <= pt[1] <= bb.y1

            def blocks(pt, k):
                return inside(pt, boxes_px[k])

            def trim(pts, u, v):
                bu, bv = ext[u].expanded(1.0, 1.0), ext[v].expanded(1.04, 1.12)
                return [p for p in pts if not inside(p, bu) and not inside(p, bv)]
            n_curve = 60
        else:
            raise ValueError("node_shape must be 'circle' or 'box'")

        # edges
        def curve(u, v, rad, n):
            p1, p2 = to_px(P[u]), to_px(P[v])
            mid, d = (p1 + p2) / 2, p2 - p1
            c = mid + rad * np.array([d[1], -d[0]])          # matplotlib's arc3 control point
            t = np.linspace(0, 1, n)[:, None]
            return (1 - t) ** 2 * p1 + 2 * (1 - t) * t * c + t ** 2 * p2

        curves = {}
        for u, v in G.edges():
            best = None
            for rad in (0.0, 0.12, -0.12, 0.2, -0.2, 0.28, -0.28, 0.36, -0.36):
                pts = curve(u, v, rad, n_curve)
                hits = sum(blocks(p, k) for p in pts for k in range(m) if k not in (u, v))
                cost = 100 * hits + abs(rad)
                if best is None or cost < best[0]:
                    best = (cost, pts)
            pts = best[1]
            keep = trim(pts, u, v)
            if len(keep) < 2:
                warnings.warn(f"edge hidden by its end nodes: {names[u]} -> {names[v]}")
                keep = [pts[len(pts) // 2 - 1], pts[len(pts) // 2]]
            curves[(u, v)] = np.array(keep)
            special = u in merged or v in merged
            ax.add_patch(FancyArrowPatch(path=Path(to_data(np.array(keep))), shrinkA=0, shrinkB=0,
                                         arrowstyle="-|>,head_length=0.55,head_width=0.28",
                                         mutation_scale=7, lw=0.6, zorder=2,
                                         color=MERGE_C if special else EDGE_C,
                                         linestyle=(0, (2.5, 1.5)) if special else "-"))
        fig.canvas.draw()

        # edge weights: greedy placement, short edges first
        node_boxes = [texts[i].get_bbox_patch().get_window_extent(renderer).expanded(1.04, 1.1)
                      for i in range(m)]

        def label_box(xy, s):
            t = ax.text(*xy, s, fontsize=edge_pt, ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))
            bb = t.get_window_extent(renderer).expanded(1.12, 1.18)
            t.remove()
            return bb

        def overlap(a, b):
            w = min(a.x1, b.x1) - max(a.x0, b.x0)
            h = min(a.y1, b.y1) - max(a.y0, b.y0)
            return max(w, 0) * max(h, 0)

        placed = []
        head_px = 7 * 0.55 * fig.dpi / 72          # arrowheads are obstacles too
        for pts in curves.values():
            x, y = pts[-1]
            placed.append(Bbox.from_extents(x - head_px, y - head_px, x + head_px, y + head_px))
        for u, v, d in sorted(G.edges(data=True), key=lambda e: np.linalg.norm(P[e[0]] - P[e[1]])):
            s = f"{d['weight']:.2f}"
            pts = curves[(u, v)]
            best = None
            for t in sorted(np.arange(0.18, 0.83, 0.04), key=lambda x: abs(x - 0.5)):
                xy = to_data(pts[int(round(t * (len(pts) - 1)))])
                bb = label_box(xy, s)
                cost = (4 * sum(overlap(bb, nb) for nb in node_boxes)
                        + sum(overlap(bb, pb) for pb in placed) + 0.02 * abs(t - 0.5))
                if best is None or cost < best[0]:
                    best = (cost, xy, bb)
            placed.append(best[2])
            ax.text(*best[1], s, fontsize=edge_pt, ha="center", va="center", color="#222222",
                    zorder=3, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.95))

        handles = [mpatches.Patch(color=NODE_C, label="Node"),
                   Line2D([0], [0], color=EDGE_C, lw=1.0, label="Directed edge")]
        if merged:
            handles[1:1] = [mpatches.Patch(color=MERGE_C, label="Contracted node")]
            handles.append(Line2D([0], [0], color=MERGE_C, lw=1.0, ls=(0, (2.5, 1.5)),
                                  label="Contracted-node edge"))
        ax.legend(handles=handles, loc=legend_loc, fontsize=legend_pt, frameon=True,
                  framealpha=1.0, edgecolor="#bbbbbb", handlelength=1.6, handletextpad=0.4,
                  borderpad=0.3, labelspacing=0.25, borderaxespad=0.05)
        # The node labels are white on a coloured fill.  Kept as PDF text, they are
        # read by similarity checkers (e.g. iThenticate) as white text on a white
        # page and flagged as hidden text.  Each node, its fill and its label, is
        # therefore rasterized at 600 dpi; edges, weights and legend stay vector.
        for t in texts.values():
            t.set_rasterized(True)
        _save(fig, save_dir, stem, png_dpi=600, pdf_dpi=600)


# ═════════════════════════════════════════════════════════════════════════════
#  Figures 2 and 5: spectral diagnostics
# ═════════════════════════════════════════════════════════════════════════════

def plot_spectral(result, save_dir=None, stem="spectral"):
    """Eigenvalues of the Chung Laplacian on V*, spectral gaps and Silhouette
    scores, at text width.  Indices start at 1, as in the paper: the left panel
    plots lambda_j against j = 1..|V*|, and the centre panel plots the gap
    lambda_{j+1} - lambda_j at j = 1..|V*|-1, so the dashed line at j = K_hat
    marks the selected gap.  The trivial gap at j = 1, which the rule
    excludes, is an open circle."""
    import matplotlib.pyplot as plt

    lam = np.asarray(result["eigenvalues"], float).copy()
    lam[0] = max(lam[0], 0.0)
    K = int(result["K_hat"])
    sil = result["diagnostics"]["sil_scores"]
    n = len(lam)
    gaps = np.diff(lam)
    j_eig, j_gap = np.arange(1, n + 1), np.arange(1, n)
    ticks = list(range(1, n + 1, 2)) if n <= 13 else [1] + list(range(4, n + 1, 4))
    if K not in ticks:
        ticks = sorted(set(ticks) | {K})
    ks = sorted(sil)

    with plt.rc_context({"font.family": "serif",
                         "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 9,
                         "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, ax = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.15))
        ax[0].plot(j_eig, lam, marker="o", ms=3.5, lw=1.2, color="#1f77b4")
        ax[0].set_title("Eigenvalue Spectrum", fontsize=10)
        ax[0].set_xlabel(r"$j$", fontsize=10)
        ax[0].set_ylabel(r"Eigenvalue $\hat{\lambda}_j$", fontsize=10)

        ax[1].plot(j_gap[1:], gaps[1:], marker="o", ms=3.5, lw=1.2, color="#e8452c")
        ax[1].plot(j_gap[:2], gaps[:2], lw=0.9, color="0.55", ls=":")
        ax[1].plot(j_gap[0], gaps[0], marker="o", mfc="white", mec="0.45", ls="none", ms=4, mew=0.9)
        ax[1].axvline(K, color="navy", ls="--", lw=1.2, label=rf"$\hat{{K}}={K}$")
        ax[1].set_title("Spectral Gaps", fontsize=10)
        ax[1].set_xlabel(r"$j$", fontsize=10)
        ax[1].set_ylabel(r"$\hat{\lambda}_{j+1}-\hat{\lambda}_j$", fontsize=10)
        ax[1].legend(fontsize=9, loc="upper center", framealpha=0.95, handlelength=1.6,
                     borderpad=0.3, handletextpad=0.5)

        ax[2].plot(ks, [sil[k] for k in ks], marker="o", ms=3.5, lw=1.2, color="#1f77b4")
        ax[2].set_title("Silhouette Score", fontsize=10)
        ax[2].set_xlabel(r"$k$", fontsize=10)
        ax[2].set_ylabel("Silhouette score", fontsize=10)
        ax[2].set_xticks(ks)

        ax[0].set_xticks(ticks)
        ax[0].set_xlim(0.3, n + 0.7)
        ax[1].set_xticks([t for t in ticks if t <= n - 1])
        ax[1].set_xlim(0.3, n - 1 + 0.7)
        for a in ax:
            a.grid(True, color="0.85", lw=0.5)
            a.tick_params(labelsize=8.5, length=2.5, pad=2)
            for sp in a.spines.values():
                sp.set_linewidth(0.7)
        fig.tight_layout(w_pad=0.8, pad=0.2)
        if not save_dir:
            plt.show()
            return
        os.makedirs(save_dir, exist_ok=True)
        for ext in ("pdf", "png"):
            path = os.path.join(save_dir, f"{stem}.{ext}")
            fig.savefig(path, dpi=300 if ext == "png" else None, bbox_inches="tight", pad_inches=0.03)
            print(f"  figure saved -> {path}")
        plt.close(fig)


# ═════════════════════════════════════════════════════════════════════════════
#  Figures 3 and 6: t-SNE
# ═════════════════════════════════════════════════════════════════════════════

def plot_tsne(X, clusters, seed, save_dir=None, stem="tsne"):
    """t-SNE of the standardized data coloured by CaSPECT cluster (Cluster 1
    dark blue, Cluster 2 cyan), without a legend.  The 7 x 5 in canvas is set at
    column width (about 43 % of its size), so the axis labels are drawn at
    20 pt and the tick labels at 15 pt (about 8.6 and 6.5 pt in print)."""
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    X2 = TSNE(n_components=2, perplexity=min(30, len(X) - 1),
              random_state=seed).fit_transform(StandardScaler().fit_transform(X))
    with plt.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(7, 5))
        for c in sorted(np.unique(clusters)):
            msk = clusters == c
            ax.scatter(X2[msk, 0], X2[msk, 1], s=12, alpha=0.75,
                       color=TSNE_PALETTE[c % len(TSNE_PALETTE)])
        ax.set_xlabel("dim 1", fontsize=20, labelpad=4)
        ax.set_ylabel("dim 2", fontsize=20, labelpad=4)
        ax.tick_params(labelsize=15, width=1.0, length=4)
        fig.tight_layout(pad=0.4)
        _save(fig, save_dir, stem)
