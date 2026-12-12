# report figures, drawn from outputs/results.db
#
# Run: python run/figures.py  (also called by run/make_report.py)

import sqlite3
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# one color and marker per group, lighter tints for untrained networks
BLUE, AQUA, ORANGE = "#257de0", "#00b894", "#f47230"
BLUE_LIGHT, ORANGE_LIGHT = "#84b9f3", "#f9b48f"
INK, MUTED, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
GROUPS = {"trained MLP": (BLUE, "o"), "CNN": (AQUA, "s"), "control": (ORANGE, "^")}
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#1757ac", "#84b9f3", "#efefef", "#f2a0a0", "#c62f30"])
EXAMPLES = "sweep = '' AND grp != 'LLM'"  # the 9 example networks

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "axes.titlesize": 10, "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8.5, "legend.frameon": False, "font.size": 9, "lines.linewidth": 2, "lines.markersize": 5,
})  # fmt: skip


# -- helpers
def finish(fig, name, title, subtitle, legend=()):
    # title, subtitle and legend, then save
    height = fig.get_size_inches()[1]
    fig.text(0.01, 1 - 0.18 / height, title, ha="left", va="top", fontsize=12.5, color=INK)
    fig.text(0.01, 1 - 0.48 / height, subtitle, ha="left", va="top", fontsize=9, color=MUTED, linespacing=1.4)
    lines = subtitle.count("\n") + 1
    if legend:
        handles = [
            Line2D([], [], color=c, marker=m, lw=2 if ls else 0, ls=ls or "-", label=lab) for lab, c, m, ls in legend
        ]
        fig.legend(handles=handles, loc="upper right", ncol=len(handles), bbox_to_anchor=(0.995, 1 - 0.1 / height))
    fig.tight_layout(rect=(0, 0, 1, 1 - (0.62 + 0.2 * lines) / height))
    (OUT / "figures").mkdir(exist_ok=True)
    fig.savefig(OUT / "figures" / name, dpi=150)
    plt.close(fig)


GROUP_LEGEND = [(g, c, m, None) for g, (c, m) in GROUPS.items()]
RAW = ("raw input images", REF, None, "-")


def reference(ax, y, label, x0=0.0, x1=1.0, where="right", va="bottom"):
    # thin labeled reference line
    ax.axhline(y, x0, x1, color=REF, lw=1.2, zorder=1)
    x = x1 + 0.01 if where == "right" else x0
    ax.text(x, y, f" {label}", transform=ax.get_yaxis_transform(), color=MUTED, fontsize=7.5,
            ha="left", va=va if where != "right" else "center")  # fmt: skip


def end_label(ax, x, y, text, dy=0):
    ax.annotate(text, (x, y), xytext=(5, dy), textcoords="offset points", fontsize=7.5, color=MUTED, va="center")


def series(db, run, cols, where="sweep = ''"):
    rows = db.execute(f"SELECT {cols} FROM epoch_series WHERE {where} AND run = ? ORDER BY epoch", (run,)).fetchall()
    return [np.array(c, dtype=float) for c in zip(*rows, strict=True)]


# -- 0. what the measures mean
def fig_measures_explained(db):
    # toy examples of class crossing and an H1 loop
    from scipy.sparse.csgraph import minimum_spanning_tree
    from scipy.spatial.distance import pdist, squareform

    from tdann.filtrations import rips_persistence_diagrams

    rng = np.random.default_rng(3)
    centers = np.array([[0, 0], [4, 0.6], [1.8, 3.4]])
    labels = np.repeat([0, 1, 2], 25)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, spread, title in ((axes[0], 0.55, "classes apart"), (axes[1], 1.9, "classes mixed")):
        pts = centers[labels] + rng.normal(scale=spread, size=(len(labels), 2))
        mst = minimum_spanning_tree(squareform(pdist(pts))).tocoo()
        cross = labels[mst.row] != labels[mst.col]
        for i, j, c in zip(mst.row, mst.col, cross, strict=True):
            ax.plot(*pts[[i, j]].T, color=INK if c else "#c8c8c8", lw=1.8 if c else 0.9, zorder=1)
        for k, color in enumerate((BLUE, ORANGE, AQUA)):
            ax.scatter(*pts[labels == k].T, s=22, color=color, edgecolor="white", linewidth=0.6, zorder=2)
        ax.set_title(f"{title}: class crossing = {cross.mean():.2f}")
        ax.set_aspect("equal", "datalim")
        ax.set_xticks([]), ax.set_yticks([])
        ax.grid(False)
    angle = rng.uniform(0, 2 * np.pi, 60)
    ring = np.c_[np.cos(angle), np.sin(angle)] + rng.normal(scale=0.08, size=(60, 2))
    h1 = rips_persistence_diagrams(ring, maxdim=1)[1]
    diam = pdist(ring).max()
    ax = axes[2]
    top = h1[:, 1].max() / diam * 1.1
    ax.plot([0, top], [0, top], color=REF, lw=1)
    ax.fill_between([0, top], [0, top], [0.05, top + 0.05], color=GRID, lw=0)
    ax.scatter(h1[:, 0] / diam, h1[:, 1] / diam, s=30, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
    big = h1[np.argmax(h1[:, 1] - h1[:, 0])] / diam
    ax.annotate("the ring's hole: 1 loop", big, xytext=(10, -4), textcoords="offset points", color=INK, fontsize=8)
    ax.text(top * 0.3, top * 0.2, "near the diagonal: noise\n(within 5% of the diameter)", color=MUTED,
            fontsize=7.5, va="top")  # fmt: skip
    ax.set(xlabel="birth (fraction of the diameter)", ylabel="death (fraction of the diameter)", xlim=(0, top),
           ylim=(0, top))  # fmt: skip
    ax.set_title("H1 diagram of 60 noisy points on a circle")
    ins = ax.inset_axes([0.7, 0.03, 0.27, 0.27])
    ins.scatter(*ring.T, s=5, color=BLUE)
    ins.set_aspect("equal"), ins.set_xticks([]), ins.set_yticks([])
    finish(fig, "0_measures_explained.png", "How to read class crossing and activation loops (toy data)",
           "Left, middle: 75 points in 3 classes, joined by their minimum spanning tree (= the order Rips H0 merges "
           "clusters). Dark edges join different classes;\nclass crossing is their share. Right: a persistence "
           "diagram. A point far above the diagonal is a loop that lasts over many scales.")  # fmt: skip


# -- 1. every measure by group
def fig_measures_by_group(db):
    panels = [("test_acc", "test accuracy", None), ("np_last", "mean normalized NP (graph filtration)", None),
              ("cross_last", "class crossing (0 = classes apart)", "cross_raw"),
              ("purity_last", "Mapper node purity", "purity_raw"), ("loops", "activation loops (H1)", "loops_raw"),
              ("blobs_last", "blobs per receptive field (cubical)", None)]  # fmt: skip
    rows = db.execute(f"SELECT * FROM run_summary WHERE {EXAMPLES}").fetchall()
    order = list(GROUPS)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.4))
    for ax, (col, title, raw) in zip(axes.ravel(), panels, strict=True):
        for gx, grp in enumerate(order):
            members = sorted((r for r in rows if r["grp"] == grp and r[col] is not None), key=lambda r: r[col])
            offsets = np.linspace(-0.16, 0.16, len(members)) if len(members) > 1 else [0]
            color, marker = GROUPS[grp]
            span = max(r[col] for r in rows if r[col] is not None) - min(r[col] for r in rows if r[col] is not None)
            for k, (dx, r) in enumerate(zip(offsets, members, strict=True)):
                ax.scatter(gx + dx, r[col], s=46, color=color, marker=marker, edgecolor="white", lw=0.8, zorder=3)
                if grp == "control":  # label the two controls, nudged apart if they overlap
                    close = len(members) > 1 and abs(members[0][col] - members[1][col]) < 0.06 * span
                    ax.annotate(r["run"].replace("random_", ""), (gx + dx, r[col]), xytext=(7, (k * 2 - 1) * 5 * close),
                                textcoords="offset points", fontsize=7, color=MUTED, va="center")  # fmt: skip
            if raw and members and members[0][raw] is not None:
                ax.plot([gx - 0.3, gx + 0.3], [members[0][raw]] * 2, color=REF, lw=1.5, zorder=1)
        ax.set_xticks(range(3), order)
        ax.set_xlim(-0.8, 2.8)
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
    axes[0, 2].text(0.02, 0.98, "chance (shuffled labels) ≈ 0.90,\nfar above every network",
                    transform=axes[0, 2].transAxes, ha="left", va="top", fontsize=7.5, color=MUTED)  # fmt: skip
    finish(fig, "1_measures_by_group.png", "Last-epoch value of each measure, by network group",
           "One point per network (6 trained MLPs on digits, 1 CNN on MNIST, 2 controls: random_init = untrained, "
           "shuffled = medium's trained weights shuffled within each layer).\nGray bar: the same measure on the "
           "raw input images (digits; MNIST for the CNN), before any network.", [*GROUP_LEGEND, RAW])  # fmt: skip


# -- 2. what neural persistence follows
def fig_np_vs_spread(db):
    runs = db.execute(f"SELECT run, grp FROM run_summary WHERE {EXAMPLES} ORDER BY grp DESC, n_weights").fetchall()
    fig = plt.figure(figsize=(12, 7.6))
    grid = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(grid[:, 0])
    for run, grp in runs:
        spread, npv = series(db, run, "spread, np")
        color, marker = GROUPS[grp]
        ax.plot(spread, npv, color=color, lw=1.4, alpha=0.85)
        ax.scatter(spread[-1], npv[-1], color=color, marker=marker, s=36, edgecolor="white", lw=0.8, zorder=3)
        if run in ("very_large", "mnist_cnn"):
            end_label(ax, spread[-1], npv[-1], run)
        if run == "random_init":
            ax.annotate(run, (spread[-1], npv[-1]), xytext=(-6, 10), textcoords="offset points", ha="right",
                        fontsize=7.5, color=MUTED)  # fmt: skip
    ax.set(xlabel="weight spread (std of |w| / max |w|)", ylabel="mean normalized NP")
    ax.set_title("NP against weight spread, every epoch\n(marker = last epoch)")
    ax = fig.add_subplot(grid[:, 1])
    rows = db.execute("SELECT run, grp, corr_np_spread, corr_np_acc FROM run_summary WHERE sweep = '' "
                      "AND corr_np_spread IS NOT NULL AND corr_np_acc IS NOT NULL "
                      "ORDER BY grp = 'control', grp = 'LLM', grp = 'CNN', n_weights").fetchall()  # fmt: skip
    for i, (_, _, with_spread, with_acc) in enumerate(rows):
        ax.plot([with_spread, with_acc], [i, i], color=GRID, lw=3, zorder=1, solid_capstyle="round")
        ax.scatter(with_spread, i, s=46, color=INK, zorder=3)
        ax.scatter(with_acc, i, s=46, facecolor="white", edgecolor=INK, lw=1.5, zorder=3)
    ax.axvline(0, color=REF, lw=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(-1.08, 1.08)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("correlation over training")
    ax.set_title("correlation of NP with weight spread (●)\nand with test accuracy (○), per network")
    for k, (col, title) in enumerate((("np", "NP per epoch"), ("test_acc", "test accuracy"))):
        ax = fig.add_subplot(grid[k, 2])
        for run, color in (("medium", BLUE), ("random_shuffled", ORANGE)):
            ep, y = series(db, run, f"epoch, {col}")
            ax.plot(ep, y, color=color)
            end_label(ax, ep[-1], y[-1], "medium" if run == "medium" else "shuffled", dy=6 if run == "medium" else -6)
        ax.set_xlim(0, 36)
        ax.set_title(f"{title}: medium vs. shuffled medium")
        if k:
            ax.set_xlabel("epoch")
            ax.set_ylim(0, 1.02)
    finish(fig, "2_np_vs_weight_spread.png", "Neural persistence (NP) against weight spread and test accuracy",
           "Left: one line per network. Middle: every network including Pythia-14M; ● near -1 means NP rises "
           "exactly as the weights spread less. Right: medium and\nrandom_shuffled have the same weights (shuffled "
           "within each layer), so the same weight spread; their NP stays together while their accuracy does not.",
           GROUP_LEGEND)  # fmt: skip


# -- 3. class crossing over training
def fig_class_crossing(db):
    runs = db.execute(f"SELECT run, grp, cross_raw, cross_chance FROM run_summary WHERE {EXAMPLES} "
                      "ORDER BY grp DESC, n_weights").fetchall()  # fmt: skip
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.25, 0.8, 1.1]})
    for ax, members, title in ((axes[0], [r for r in runs if r["grp"] != "CNN"], "digits: 6 trained MLPs, 2 controls"),
                               (axes[1], [r for r in runs if r["grp"] == "CNN"], "MNIST: the CNN")):  # fmt: skip
        for r in members:
            ep, y = series(db, r["run"], "epoch, crossing")
            color, marker = GROUPS[r["grp"]]
            ax.plot(ep, y, color=color, lw=1.6, alpha=0.9)
            ax.scatter(ep[-1], y[-1], color=color, marker=marker, s=30, zorder=3, edgecolor="white", lw=0.7)
            if r["grp"] == "control":
                end_label(ax, ep[-1], y[-1], r["run"])
        ax.axhline(members[0]["cross_raw"], color=REF, lw=1.5, zorder=1)
        ax.set(xlabel="epoch", xlim=(0, 40), ylim=(0, 0.72))
        ax.set_title(title)
        ax.text(0.98, 0.97, f"chance ≈ {members[0]['cross_chance']:.2f} (off the scale)", transform=ax.transAxes,
                ha="right", va="top", fontsize=7.5, color=MUTED)  # fmt: skip
    axes[0].set_ylabel("class crossing (0 = classes apart)")
    ax = axes[2]
    for r in runs:
        acc, y = series(db, r["run"], "test_acc, crossing")
        color, marker = GROUPS[r["grp"]]
        ax.scatter(acc, y, s=14, color=color, marker=marker, alpha=0.7, lw=0)
    ax.set(xlabel="test accuracy", ylabel="class crossing", ylim=(0, 0.72))
    ax.set_title("class crossing against test accuracy, every epoch")
    finish(fig, "3_class_crossing.png", "Class crossing of the last hidden layer's activations over training",
           "Class crossing = share of Rips H0 merges (spanning-tree edges) that join two different classes, for "
           "450 digits test images (500 MNIST for the CNN).\nGray line: the same on the raw images (digits "
           "0.069, MNIST 0.198). Chance = labels shuffled.", [*GROUP_LEGEND, RAW])  # fmt: skip


# -- 4. size sweep
def fig_size_sweep(db):
    panels = [
        ("test_acc", "test accuracy", None),
        ("spread", "weight spread", None),
        ("np_last", "mean normalized NP", None),
        ("cross_last", "class crossing", "cross_raw"),
        ("purity_last", "Mapper node purity", "purity_raw"),
        ("loops", "activation loops (H1)", "loops_raw"),
    ]
    families = {"medium": BLUE, "random_shuffled": ORANGE, "mnist_cnn": AQUA}  # fmt: skip
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), sharex=True)
    for ax, (col, title, raw) in zip(axes.ravel(), panels, strict=True):
        curves = {}
        for family, color in families.items():
            pts = db.execute(f"SELECT scale, {col}, {raw or 'NULL'} FROM run_summary WHERE sweep != '' AND "
                             "family = ? ORDER BY scale", (family,)).fetchall()  # fmt: skip
            x, y = np.array([p[0] for p in pts]), np.array([p[1] for p in pts], dtype=float)
            curves[family] = (x, y)
            ax.plot(x, y, color=color, marker={"mnist_cnn": "s", "random_shuffled": "^"}.get(family, "o"))
            if raw and family == "medium":
                ax.axhline(pts[0][2], color=REF, lw=1.2, zorder=1)
        (x, a), (_, b) = curves["medium"], curves["random_shuffled"]
        ax.fill_between(x, a, b, color=GRID, alpha=0.55, lw=0, zorder=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks([0.25, 0.5, 1, 2, 4, 8], ["x0.25", "x0.5", "x1", "x2", "x4", "x8"])
        ax.minorticks_off()
        ax.set_title(title)
    for ax in axes[1]:
        ax.set_xlabel("width (multiplier of every hidden layer)")
    legend = [("medium (trained MLP)", BLUE, "o", "-"), ("random_shuffled (control)", ORANGE, "^", "-"),
              ("mnist_cnn", AQUA, "s", "-"), ("raw digits", REF, None, "-")]  # fmt: skip
    finish(fig, "4_size_sweep.png", "Last-epoch values against network width",
           "medium (64-64-32-10 at x1; 1.2k to 166k weights) and its shuffled control at 6 widths; mnist_cnn at "
           "3 widths. Gray band: the gap between trained and shuffled\nmedium at the same width. Shuffling keeps "
           "the weights, so the weight spread is identical by construction.", legend)  # fmt: skip


# -- 5. activation shapes
def fig_activation_shapes(db):
    curves = [("medium", "MAX", BLUE, "medium, epoch 30 (trained)"), ("medium", "MIN", BLUE_LIGHT, "medium, epoch 1"),
              ("random_shuffled", "MAX", ORANGE, "random_shuffled"), ("random_init", "MAX", ORANGE_LIGHT,
              "random_init")]  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for dim, ax in enumerate(axes):
        for run, agg, color, _ in curves:
            pts = db.execute(f"SELECT scale, betti FROM betti WHERE sweep = '' AND run = ? AND dim = ? AND epoch = "
                             f"(SELECT {agg}(epoch) FROM betti WHERE sweep = '' AND run = ?) ORDER BY scale",
                             (run, dim, run)).fetchall()  # fmt: skip
            ax.plot(*zip(*pts, strict=True), color=color, marker="o", ms=3)
        ax.set_xlim(0, 0.6)
        ax.set_xlabel("scale (fraction of the point cloud's diameter)")
    axes[0].set_yscale("log")
    axes[0].axhline(10, color=REF, lw=1.2, zorder=1)
    axes[0].annotate("10 classes", (0.6, 10), xytext=(-2, 4), textcoords="offset points", ha="right", fontsize=7.5,
                     color=MUTED)  # fmt: skip
    axes[0].set(ylabel="clusters (Betti 0, log scale)", title="H0: how many clusters remain at each scale")
    axes[1].set(ylabel="loops (Betti 1)", title="H1: how many loops exist at each scale")
    finish(fig, "5_activation_shapes.png", "Betti curves of the last hidden layer's activations (450 digits)",
           "Betti 0 counts the clusters left when points closer than the scale are joined; Betti 1 counts the loops. "
           "Trained activations keep loops out to\n0.2-0.3 of the diameter; the controls' loops are gone by 0.15.",
           [(lab, c, "o", "-") for *_, c, lab in curves])  # fmt: skip


# -- 6. receptive fields
def fig_receptive_fields(db, n_neurons=12):
    from tdann.network_db import read_snapshot

    rows = [("medium", 1, "medium, epoch 1"), ("medium", 30, "medium, epoch 30"),
            ("random_shuffled", 30, "random_shuffled"), ("random_init", 30, "random_init")]  # fmt: skip
    rows = [r for r in rows if (OUT / r[0] / "run.db").exists()]
    if not rows:
        return
    fig, axes = plt.subplots(len(rows), n_neurons, figsize=(12, 1.25 * len(rows) + 1.3))
    for axrow, (run, ep, label) in zip(np.atleast_2d(axes), rows, strict=True):
        run_db = sqlite3.connect(OUT / run / "run.db")
        net = run_db.execute("SELECT id FROM network").fetchone()[0]
        W = read_snapshot(run_db, net, ep)[0][0]
        run_db.close()
        blobs = db.execute("SELECT blobs FROM epoch_series WHERE sweep = '' AND run = ? AND epoch = ?",
                           (run, ep)).fetchone()[0]  # fmt: skip
        for j, ax in enumerate(axrow):
            img = W[:, j].reshape(8, 8)
            lim = np.abs(img).max()
            ax.imshow(img, cmap=DIVERGING, vmin=-lim, vmax=lim, interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            for side in ax.spines.values():
                side.set_visible(False)
        axrow[0].set_ylabel(f"{label}\n{blobs:.1f} blobs", rotation=0, ha="right", va="center", fontsize=8.5,
                            color=INK, labelpad=8)  # fmt: skip
    finish(fig, "6_receptive_fields.png", "First-layer weights of 12 hidden neurons, drawn as 8x8 images",
           "Each image is one neuron's 64 input weights in the layout of the digit pixels. Red = positive, blue = "
           "negative, each image scaled to its own largest |w|.\nblobs = significant blobs per image (cubical "
           "persistence), averaged over all 64 neurons at that epoch.")  # fmt: skip


# -- 7. Pythia
def fig_pythia(db, run="pythia_14m"):
    rows = db.execute("SELECT * FROM epoch_series WHERE sweep = '' AND run = ? ORDER BY epoch", (run,)).fetchall()
    if not rows:
        return
    summary = db.execute("SELECT * FROM run_summary WHERE run = ?", (run,)).fetchone()
    x = [r["step"] for r in rows]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.4))
    panels = [(axes[0, 0], "test_acc", "next-token accuracy"), (axes[0, 1], "np", "mean normalized NP"),
              (axes[0, 2], "spread", "weight spread"), (axes[1, 0], "crossing", "class crossing"),
              (axes[1, 1], "purity", "Mapper node purity")]  # fmt: skip
    for ax, col, title in panels:
        y = [r[col] for r in rows]
        ax.plot(x, y, color=BLUE, marker="o")
        if col == "crossing":
            ax.axhline(summary["cross_chance"], color=REF, lw=1.2, zorder=1)
            ax.annotate(
                f"chance (shuffled labels) {summary['cross_chance']:.2f}",
                (x[-1], summary["cross_chance"]),
                xytext=(0, -11),
                textcoords="offset points",
                ha="right",
                fontsize=7.5,
                color=MUTED,
            )
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xlim(-1, x[-1] * 1.6)
        ax.set_xlabel("training step (symlog)")
        ax.set_title(f"{title}: {y[0]:.3f} → {y[-1]:.3f}")
    ax = axes[1, 2]
    cells = db.execute("SELECT layer, label, epoch, np_norm FROM layer_np WHERE sweep = '' AND run = ?",
                       (run,)).fetchall()  # fmt: skip
    grid = np.full((max(c[0] for c in cells) + 1, len(rows)), np.nan)
    labels = {}
    for layer, label, ep, v in cells:
        grid[layer, int(ep) - 1], labels[layer] = v, label
    im = ax.imshow(grid, aspect="auto", cmap=LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#0e3d7e"]),
                   interpolation="nearest")  # fmt: skip
    ax.set_yticks(range(len(grid)), [labels[i] for i in range(len(grid))], fontsize=5.5)
    ax.set_xticks(range(len(rows)), [f"{s // 1000}k" if s >= 1000 else str(s) for s in x], fontsize=6.5, rotation=90)
    ax.grid(False)
    ax.set_title("normalized NP per weight matrix")
    ax.set_xlabel("training step")
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    finish(fig, "7_pythia.png", "Pythia-14M across its 12 training checkpoints",
           f"EleutherAI Pythia-14M: 6 transformer blocks, {summary['n_weights']:,} weights in {len(grid)} matrices "
           "(no embeddings). Probe: 160 words in 10 categories, one point per word\n(final hidden state, mean of 3 "
           f"sentences). Over training, corr(NP, weight spread) = {summary['corr_np_spread']:.3f}; "
           f"corr(class crossing, accuracy) = {summary['corr_cross_acc']:.3f}.")  # fmt: skip


# -- 8. null models
def fig_null_models(_db):
    path = OUT / "null_models.db"
    if not path.exists():
        return
    nm = sqlite3.connect(path)
    measures = [("accuracy", "test accuracy", 1), ("np", "NP (|w| only)", 0.2), ("functional_np", "functional NP", 0.2),
                ("blobs", "blobs per\nreceptive field", 2), ("crossing", "class crossing", 0.3),
                ("purity", "Mapper purity", 0.6), ("loops", "activation loops", 8)]  # fmt: skip
    nulls = [r[0] for r in nm.execute("SELECT DISTINCT null_model FROM null_result ORDER BY rowid")]
    nets = [r[0] for r in nm.execute("SELECT DISTINCT network FROM null_result ORDER BY rowid")]
    shades = dict(zip(nets, ["#9dc8f7", "#519ced", "#2370cd", "#0e3d7e"][-len(nets) :], strict=True))  # by size
    fig, axes = plt.subplots(1, len(measures), figsize=(12, 4.6), sharey=True)
    for ax, (col, title, lim) in zip(axes, measures, strict=True):
        for net in nets:
            base = nm.execute(f"SELECT {col} FROM null_result WHERE network = ? AND null_model = 'trained'",
                              (net,)).fetchone()[0]  # fmt: skip
            for i, kind in enumerate(nulls):
                v = nm.execute(f"SELECT AVG({col}) FROM null_result WHERE network = ? AND null_model = ?",
                               (net, kind)).fetchone()[0]  # fmt: skip
                ax.scatter(v - base, i, s=34, color=shades[net], edgecolor="white", lw=0.6, zorder=3)
        ax.axvline(0, color=REF, lw=1.2, zorder=1)
        ax.set_xlim(-lim * 1.05, lim * 1.05)  # fixed range per measure
        ax.grid(axis="y", visible=False)
        ax.set_title(title, fontsize=9)
        ax.tick_params(axis="x", labelsize=7)
    axes[0].set_yticks(range(len(nulls)), nulls)
    axes[0].invert_yaxis()
    for i in (1, 2):  # the two rows that keep the function
        for ax in axes:
            ax.axhspan(i - 0.45, i + 0.45, color="#f4f4f4", zorder=0)
    fig.supxlabel("change from the trained network (same units as the measure; 0 = not noticed)", fontsize=8.5,
                  color=INK)  # fmt: skip
    finish(fig, "8_null_models.png", "How far each measure moves when one kind of structure is destroyed",
           "Every null model keeps all weight values (mean of 5 seeds). Shaded rows keep the network's function: "
           "relabeling neurons, and scrambling pixels together with the images.\nfunctional NP = NP of |w| times "
           "the activity of the weight's input unit, each layer normalized on its own. Each axis spans about how "
           "far training moves that measure.",
           [(n, shades[n], "o", None) for n in nets])  # fmt: skip


# -- 9. language models
def fig_llms(db):
    seeds = [r[0] for r in db.execute("SELECT run FROM run_summary WHERE sweep = '' AND run LIKE 'pythia_14m%' "
                                      "ORDER BY run")]  # fmt: skip
    sizes = db.execute("SELECT * FROM run_summary WHERE sweep = '' AND run LIKE 'tinystories%' "
                       "ORDER BY n_weights").fetchall()  # fmt: skip
    rows = [r for r, ok in (("seeds", len(seeds) > 1), ("sizes", len(sizes) > 1)) if ok]
    if not rows:
        return
    fig, axes = plt.subplots(len(rows), 4, figsize=(12, 3.7 * len(rows) + 0.6), squeeze=False)
    notes = []
    if "seeds" in rows:
        axrow = axes[rows.index("seeds")]
        panels = [("test_acc", "next-token accuracy"), ("np", "mean normalized NP"), ("spread", "weight spread"),
                  ("crossing", "class crossing")]  # fmt: skip
        for run in seeds:
            original = run == "pythia_14m"
            step, *values = series(db, run, "step, " + ", ".join(c for c, _ in panels))
            for ax, y in zip(axrow, values, strict=True):
                ax.plot(step, y, color=BLUE if original else BLUE_LIGHT, lw=2.2 if original else 1.4,
                        marker="o", ms=3, zorder=3 if original else 2)  # fmt: skip
        chance = [r[0] for r in db.execute("SELECT cross_chance FROM run_summary WHERE run LIKE 'pythia_14m%' "
                                           "AND sweep = ''")]  # fmt: skip
        axrow[3].axhline(np.mean(chance), color=REF, lw=1.2, zorder=1)
        for ax, (_, title) in zip(axrow, panels, strict=True):
            ax.set_xscale("symlog", linthresh=10)
            ax.set_xlim(left=-1)
            ax.set_xlabel("training step (symlog)")
            ax.set_title(title)
        axrow[0].set_ylabel(f"Pythia-14M, {len(seeds)} seeds", fontsize=10, color=INK)
        r = db.execute("SELECT MIN(corr_np_spread), MAX(corr_np_spread), MIN(corr_cross_acc), MAX(corr_cross_acc) "
                       "FROM run_summary WHERE sweep = '' AND run LIKE 'pythia_14m%'").fetchone()  # fmt: skip
        notes.append(
            f"Top: Pythia-14M trained with {len(seeds)} random seeds (dark = seed 1234, the pythia_14m "
            "model); gray line = class crossing at chance.\nAcross the seeds, corr(NP, weight spread) = "
            f"{r[0]:.3f} to {r[1]:.3f} and corr(class crossing, accuracy) = {r[2]:.3f} to {r[3]:.3f}."
        )
    if "sizes" in rows:
        axrow = axes[rows.index("sizes")]
        panels = [("test_acc", "next-token accuracy"), ("np_last", "mean normalized NP"),
                  ("cross_last", "class crossing"), ("purity_last", "Mapper node purity")]  # fmt: skip
        x = [r["n_weights"] for r in sizes]
        for ax, (col, title) in zip(axrow, panels, strict=True):
            y = [r[col] for r in sizes]
            ax.plot(x, y, color=BLUE, marker="s")
            for xi, yi, r in zip(x, y, sizes, strict=True):
                ax.annotate(r["run"].split("_")[1].upper(), (xi, yi), xytext=(0, 7), textcoords="offset points",
                            ha="center", fontsize=7, color=MUTED)  # fmt: skip
            if col == "cross_last":
                ax.axhline(np.mean([r["cross_chance"] for r in sizes]), color=REF, lw=1.2, zorder=1)
            ax.set_xscale("log")
            ax.set_xlabel("weights in the transformer blocks (log)")
            ax.set_title(title)
        axrow[0].set_ylabel(f"TinyStories, {len(sizes)} sizes", fontsize=10, color=INK)
        notes.append(
            "Bottom: the TinyStories models (final versions only; labels = model name), trained on simple "
            "children's stories; accuracy on a story-style sample text."
        )
    finish(fig, "9_llms.png", "Small language models: one model trained with different seeds, and one family at "
           "different sizes", "\n".join(notes))  # fmt: skip


# -- 10. Mapper graphs
MAPPER_PANELS = [("medium", 1, "medium, epoch 1"), ("medium", 30, "medium, epoch 30 (trained)"),
                 ("random_shuffled", 30, "random_shuffled (control)"), ("mnist_cnn", 30, "mnist_cnn, epoch 30"),
                 ("pythia_14m", 1, "Pythia-14M, step 0"), ("pythia_14m", 12, "Pythia-14M, step 143,000")]  # fmt: skip


def mapper_of(name, epoch):
    # Mapper graph of a network at one epoch, None if not saved
    # nodes at the mean of their points on the first two principal components
    from analyze_network import DEFAULTS, Probe

    from tdann import network_topology as nt
    from tdann.weights_io import WeightSource

    if not (ROOT / "networks" / name / "meta.json").exists():
        return None
    src = WeightSource(f"networks/{name}", root=ROOT)
    Ws, bs, extras = src.snapshot(epoch)
    probe = Probe(DEFAULTS, src.meta, extras, len(Ws))
    if probe.kind == "none":
        return None
    acts = probe.activations(Ws, bs, extras)
    _, dgms, _ = nt.activation_topology(acts, probe.y)
    nodes, edges, _ = nt.mapper_graph(acts, probe.y, dgms[0])
    centered = acts - acts.mean(axis=0)
    pcs = centered @ np.linalg.svd(centered, full_matrices=False)[2][:2].T
    pos = np.array([pcs[n].mean(axis=0) for n in nodes])
    words = src.meta.get("probe", {}).get("words")
    names = [c[:3] for c in words] if words else [str(d) for d in range(10)]
    return nodes, edges, probe.y, names, pos


def fig_mapper_graphs(_db):
    sys.path.insert(0, str(ROOT / "run"))
    sys.path.insert(0, str(ROOT / "networks"))
    graphs = []
    for name, epoch, title in MAPPER_PANELS:
        try:
            graph = mapper_of(name, epoch)
        except (FileNotFoundError, OSError):  # e.g. MNIST not downloaded
            graph = None
        if graph:
            graphs.append((title, *graph))
    if not graphs:
        return
    cmap = LinearSegmentedColormap.from_list("purity", ["#e3eefc", "#84b9f3", "#257de0", "#0e3d7e"])
    cols = 3
    rows = -(-len(graphs) // cols)
    fig = plt.figure(figsize=(12, 4.1 * rows + 0.9))
    grid = fig.add_gridspec(rows, cols + 1, width_ratios=[1] * cols + [0.035])
    axes = np.array([[fig.add_subplot(grid[r, c]) for c in range(cols)] for r in range(rows)])
    for ax in axes.ravel():
        ax.set_xticks([]), ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
        ax.grid(False)
    for ax in axes.ravel()[len(graphs) :]:
        ax.axis("off")
    for ax, (title, nodes, edges, labels, names, pos) in zip(axes.ravel(), graphs, strict=False):
        drawn = {i for i, n in enumerate(nodes) if len(n) > 1}  # skip single-point nodes
        for a, b in edges:
            if a in drawn and b in drawn:
                ax.plot(*pos[[a, b]].T, color="#b8b8b8", lw=0.9, zorder=1)
        n_classes = labels.max() + 1
        total = sum(len(n) for n in nodes)
        majority = sum(np.bincount(labels[n]).max() for n in nodes)
        for i in sorted(drawn, key=lambda i: -len(nodes[i])):  # big nodes first
            votes = np.bincount(labels[nodes[i]], minlength=n_classes)
            top, purity = int(votes.argmax()), votes.max() / len(nodes[i])
            ax.scatter(*pos[i], s=8 + 3 * len(nodes[i]), color=cmap(purity), edgecolor="white", lw=0.7, zorder=2)
            if len(nodes[i]) >= 10:
                ax.text(*pos[i], names[top], ha="center", va="center", fontsize=6.5, zorder=3,
                        color="white" if purity > 0.55 else INK)  # fmt: skip
        hidden = len(nodes) - len(drawn)
        ax.set_title(f"{title}\n{len(nodes)} nodes ({hidden} single-point, not drawn), purity {majority / total:.2f}",
                     fontsize=9)  # fmt: skip
        ax.set_xlabel("principal component 1 (the Mapper lens)", fontsize=7.5, color=MUTED)
        ax.set_ylabel("principal component 2", fontsize=7.5, color=MUTED)
        ax.margins(0.08)
    bar = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1)), cax=fig.add_subplot(grid[:, cols]))
    bar.set_label("node purity (share of its inputs in its most common class)", fontsize=8, color=INK)
    bar.ax.tick_params(labelsize=7)
    finish(fig, "10_mapper_graphs.png", "Mapper graphs of the last hidden layer's activations",
           "A node is a cluster of probe inputs that sit close together within one slice of the activations' first "
           "principal component; an edge joins nodes that share inputs.\nEach node is drawn at its inputs' mean "
           "position on the first two principal components. Size = inputs in the node; color = its purity; label = "
           "its most common class (digit or word category).")  # fmt: skip


# -- main
FIGURES = [fig_measures_explained, fig_measures_by_group, fig_np_vs_spread, fig_class_crossing, fig_size_sweep,
           fig_activation_shapes, fig_receptive_fields, fig_pythia, fig_null_models, fig_llms,
           fig_mapper_graphs]  # fmt: skip


def draw_figures(db):
    # clear outputs/figures and draw every figure
    folder = OUT / "figures"
    folder.mkdir(exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    db.row_factory = sqlite3.Row
    has_sweeps = db.execute("SELECT COUNT(*) FROM run_summary WHERE sweep != ''").fetchone()[0]
    for draw in FIGURES:
        if draw is not fig_size_sweep or has_sweeps:
            draw(db)


if __name__ == "__main__":
    draw_figures(sqlite3.connect(OUT / "results.db"))
