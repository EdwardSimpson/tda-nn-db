# every analyzed network -> outputs/results.db, summary and figures
#
# Run: python run/make_report.py

import sqlite3
import sys
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
sys.path.insert(0, str(ROOT / "networks"))
from common import sweeps  # noqa: E402

CONTROLS = ("random_init", "random_shuffled")

# per-epoch measures from one run.db (columns of epoch_series)
SERIES_SQL = """
SELECT e.epoch, e.step, e.test_acc, AVG(r.np_norm) AS np, n.weight_spread AS spread,
       a.class_crossing AS crossing, a.h1_count AS loops, m.purity, m.nodes AS mapper_nodes,
       f.blobs, nr.h0_median AS neuron_nn
FROM epoch e
JOIN np_result r USING (network_id, epoch)
JOIN net_result n USING (network_id, epoch)
LEFT JOIN activation_result a USING (network_id, epoch)
LEFT JOIN mapper_result m USING (network_id, epoch)
LEFT JOIN receptive_field_result f USING (network_id, epoch)
LEFT JOIN neuron_result nr USING (network_id, epoch)
GROUP BY e.epoch ORDER BY e.epoch
"""
SERIES = ["epoch", "step", "test_acc", "np", "spread", "crossing", "loops", "purity", "mapper_nodes", "blobs",
          "neuron_nn"]  # fmt: skip


# -- collect
def group_of(family):
    if family in CONTROLS:
        return "control"
    if family.startswith(("pythia", "tinystories")):
        return "LLM"
    return "CNN" if family.startswith("mnist_cnn") else "trained MLP"


def correlation(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = ~(np.isnan(a) | np.isnan(b))
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 and a[ok].std() and b[ok].std() else None


def collect_run(db_path, sweep):
    # summary row, per-epoch rows, Betti rows and per-layer NP rows for one run.db
    db = sqlite3.connect(db_path)
    one = lambda sql, *args: db.execute(sql, args).fetchone()  # noqa: E731
    run = db_path.parent.name
    family, _, scale = run.partition("_x")
    layers, n_weights = one("SELECT layers, n_weights FROM network")
    rows = db.execute(SERIES_SQL).fetchall()
    s = {k: np.array([r[i] for r in rows], dtype=float) for i, k in enumerate(SERIES)}
    first, last, peak = int(s["epoch"][0]), int(s["epoch"][-1]), int(np.nanargmax(s["test_acc"]))
    probe = one("SELECT raw_crossing, raw_loops, raw_purity, chance_crossing FROM probe") or (None,) * 4
    summary = {
        "sweep": sweep, "run": run, "family": family, "scale": float(scale) if scale else 1.0,
        "grp": group_of(family), "layers": layers, "n_weights": n_weights,
        "hidden_neurons": one("SELECT SUM(n_out) FROM layer WHERE layer < (SELECT MAX(layer) FROM layer)")[0],
        "test_acc": s["test_acc"][-1], "np_first": s["np"][0], "np_last": s["np"][-1], "spread": s["spread"][-1],
        "corr_np_acc": correlation(s["np"], s["test_acc"]), "corr_np_spread": correlation(s["np"], s["spread"]),
        "cross_raw": probe[0], "loops_raw": probe[1], "purity_raw": probe[2], "cross_chance": probe[3],
        "cross_first": s["crossing"][0], "cross_last": s["crossing"][-1],
        "corr_cross_acc": correlation(s["crossing"], s["test_acc"]), "loops": s["loops"][-1],
        "purity_first": s["purity"][0], "purity_last": s["purity"][-1],
        "mapper_nodes": s["mapper_nodes"][-1], "blobs_first": s["blobs"][0], "blobs_last": s["blobs"][-1],
        "neuron_nn": s["neuron_nn"][-1], "vineyard": one("SELECT SUM(vineyard) FROM np_result")[0],
        "acc_peak_epoch": int(s["epoch"][peak]), "drop_after_peak": s["test_acc"][peak] - s["test_acc"][-1],
    }  # fmt: skip
    series = [(sweep, run, *r) for r in rows]
    sql = "SELECT ?, ?, epoch, dim, scale, betti FROM betti_curve WHERE epoch IN (?, ?) ORDER BY epoch, step"
    betti = db.execute(sql, (sweep, run, first, last)).fetchall()
    parts = layers.split("-")  # a transformer's layers: hidden size, then matrix names
    label = (lambda i: parts[i + 1]) if parts[0].startswith("d") else (lambda i: f"{parts[i]}->{parts[i + 1]}")
    sql = "SELECT epoch, layer, np_norm FROM np_result ORDER BY epoch, layer"
    layer_np = [(sweep, run, ep, layer, label(layer), v) for ep, layer, v in db.execute(sql)]
    db.close()
    clean = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in summary.items()}
    return clean, series, betti, layer_np


def collect():
    # every run -> outputs/results.db, returns the database
    runs = [(p, "") for p in sorted(OUT.glob("*/run.db")) if "_x" not in p.parent.name and p.parent.name[0] != "_"]
    for sweep, members in sweeps().items():  # sweep rows from the networks' runs
        runs += [(OUT / name / "run.db", sweep) for _, _, name in members if (OUT / name / "run.db").exists()]
    collected = [collect_run(p, sweep) for p, sweep in runs]
    path = OUT / "results.db"
    path.unlink(missing_ok=True)
    db = sqlite3.connect(path)
    tables = {
        "run_summary": [*collected[0][0], "PRIMARY KEY (sweep, run)"],
        "epoch_series": ["sweep", "run", *SERIES, "PRIMARY KEY (sweep, run, epoch)"],
        "betti": ["sweep", "run", "epoch", "dim", "scale", "betti"],
        "layer_np": ["sweep", "run", "epoch", "layer", "label", "np_norm"],
    }
    for name, cols in tables.items():
        db.execute(f"CREATE TABLE {name} ({', '.join(cols)})")
    for summary, *rest in collected:
        for (name, cols), rows in zip(tables.items(), [[list(summary.values())], *rest], strict=True):
            n = len(cols) - ("PRIMARY KEY" in cols[-1])
            db.executemany(f"INSERT INTO {name} VALUES ({', '.join('?' * n)})", rows)
    db.commit()
    db.row_factory = sqlite3.Row
    return db


# -- tables
def fmt(v, digits=3):
    if v is None:
        return "-"
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else f"{v:.{digits}f}"
    return str(v)


def arrow(a, b, digits=3):
    return f"{fmt(a, digits)} -> {fmt(b, digits)}"


def table(columns, rows):
    cells = [columns] + [[str(c) for c in r] for r in rows]
    widths = [max(len(c[i]) for c in cells) for i in range(len(columns))]
    lines = ["  ".join(v.ljust(w) for v, w in zip(c, widths, strict=True)).rstrip() for c in cells]
    return "\n".join([lines[0], "  ".join("-" * w for w in widths), *lines[1:]])


def short_layers(layers):
    # 64-32-32-32-10 -> 64-32x3-10
    if layers.startswith("d"):  # transformer: hidden size, then matrix labels
        return f"{layers.split('-')[0]}, {layers.count('-')} matrices"
    parts = [(k, len(list(g))) for k, g in groupby(layers.split("-"))]
    return "-".join(f"{k}x{n}" if n >= 3 else "-".join([k] * n) for k, n in parts)


# fmt: off
SWEEP_MEASURES = [("test_acc", "test acc"), ("np_last", "np"), ("spread", "spread"), ("cross_last", "crossing"),
                  ("loops", "loops"), ("purity_last", "mapper"), ("blobs_last", "blobs"),
                  ("neuron_nn", "neuron nn"), ("vineyard", "vineyard")]
# fmt: on


def summary_text(db):
    main = db.execute("SELECT * FROM run_summary WHERE sweep = '' ORDER BY grp DESC, n_weights").fetchall()
    text = ["tda-nn-db results (last epoch unless noted; first -> last = first and last epoch/checkpoint)", "",
            "1. GRAPH FILTRATION  (np = mean normalized neural persistence)"]  # fmt: skip
    cols = [
        "run",
        "group",
        "layers",
        "weights",
        "test_acc",
        "np first -> last",
        "corr(np, acc)",
        "corr(np, spread)",
    ]
    text += [table(cols, [[r["run"], r["grp"], short_layers(r["layers"]), r["n_weights"], fmt(r["test_acc"], 4),
                           arrow(r["np_first"], r["np_last"]), fmt(r["corr_np_acc"]), fmt(r["corr_np_spread"])]
                          for r in main]), ""]  # fmt: skip
    text += [
        "2. OTHER FILTRATIONS",
        "   crossing = activation Rips H0: share of merges joining different classes (0 = separated);",
        "              chance = the same with shuffled labels (no class structure)",
        "   raw      = the same measure on the probe's raw inputs (digit / MNIST pixels), before any network",
        "   loops    = activation Rips H1 loops >= 5% of the diameter;  mapper = Mapper node label purity",
        "   blobs    = cubical: significant blobs per first-layer receptive field",
        "   peak/drop = 1-D filtration of test accuracy: epoch of the global peak, drop to the last epoch",
    ]
    cols = ["run", "crossing first -> last", "raw", "chance", "corr(crossing, acc)", "loops", "raw",
            "mapper first -> last", "raw", "blobs first -> last", "peak", "drop"]  # fmt: skip
    text += [table(cols, [[r["run"], arrow(r["cross_first"], r["cross_last"]), fmt(r["cross_raw"]),
                           fmt(r["cross_chance"]), fmt(r["corr_cross_acc"]), fmt(r["loops"]), fmt(r["loops_raw"]),
                           arrow(r["purity_first"], r["purity_last"]), fmt(r["purity_raw"]),
                           arrow(r["blobs_first"], r["blobs_last"], 2), r["acc_peak_epoch"],
                           fmt(r["drop_after_peak"], 4)] for r in main]), ""]  # fmt: skip
    text += ["3. SIZE SWEEPS  (scale = width multiplier; Spearman = rank correlation with size)"]
    sql = "SELECT DISTINCT sweep, family FROM run_summary WHERE sweep != '' ORDER BY sweep DESC"
    for sweep, family in db.execute(sql).fetchall():
        rows = db.execute("SELECT * FROM run_summary WHERE sweep = ? AND family = ? ORDER BY n_weights",
                          (sweep, family)).fetchall()  # fmt: skip
        cols = ["scale", "weights", "hidden"] + [label for _, label in SWEEP_MEASURES]
        body = [[fmt(r["scale"], 2), r["n_weights"], r["hidden_neurons"]] + [fmt(r[c]) for c, _ in SWEEP_MEASURES]
                for r in rows]  # fmt: skip
        text += ["", f"{sweep}: {family}", table(cols, body)]
        if len(rows) > 2:
            size, rho = [r["n_weights"] for r in rows], []
            for c, label in SWEEP_MEASURES:
                vals = [r[c] for r in rows]
                varies = None not in vals and len(set(vals)) > 1
                rho.append(f"{label} {spearmanr(size, vals).statistic:+.2f}" if varies else f"{label} const")
            text.append("Spearman with size: " + ", ".join(rho))
    return "\n".join(text) + "\n"


# -- main
def make_report():
    db = collect()
    text = summary_text(db)
    (OUT / "summary.txt").write_text(text)
    print(text)
    try:
        from figures import draw_figures
    except ImportError:
        print("(matplotlib not installed: figures skipped)")
        return
    draw_figures(db)
    print(f"figures: {(OUT / 'figures').relative_to(ROOT)}/")


if __name__ == "__main__":
    sys.exit(make_report())
