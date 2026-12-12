# analyze one network: weights into SQLite, then every filtration
#
#   python run/analyze_network.py networks/medium    a network folder or weight files
#   python run/analyze_network.py my_params.json     settings from a file
#   python run/analyze_network.py                    settings from run/params.json
#
# one snapshot at a time -> outputs/<run_name>/run.db and report.txt
# settings and defaults: DEFAULTS

import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # run without installing tdann
sys.path.insert(0, str(ROOT / "networks"))  # probe datasets

from common import probe_inputs  # noqa: E402

from tdann import network_topology as nt  # noqa: E402
from tdann.activations import network_activations  # noqa: E402
from tdann.filtrations import (  # noqa: E402
    layer_persistence_values,
    layers_chain,
    norm_of_persistence,
    sliced_wasserstein_distance,
    whole_network_persistence,
)
from tdann.network_db import (  # noqa: E402
    create_network,
    format_query_result,
    load_named_queries,
    read_snapshot,
    store_snapshot,
)
from tdann.weights_io import DEFAULT_EXCLUDE, WeightSource  # noqa: E402

# fmt: off
DEFAULTS = {
    "network": "networks/medium", "run_name": None, "epochs": "all", "include": ".",
    "exclude": DEFAULT_EXCLUDE, "orientation": "auto", "probe": "auto", "probe_points": 500,
    "other_filtrations": True, "p": 2, "stable_tolerance": 0.01, "show_rows": 5, "output_dir": "outputs",
}
CURVES = {  # for the 1-D filtration
    "test_acc": "SELECT epoch, test_acc FROM epoch WHERE network_id = ? ORDER BY epoch",
    "train_acc": "SELECT epoch, train_acc FROM epoch WHERE network_id = ? ORDER BY epoch",
    "loss": "SELECT epoch, loss FROM epoch WHERE network_id = ? ORDER BY epoch",
    "mean_np": "SELECT epoch, AVG(np_norm) FROM np_result WHERE network_id = ? GROUP BY epoch",
}
PER_EPOCH = {  # for the correlations
    "np": "SELECT AVG(np_norm) FROM np_result WHERE network_id = ? GROUP BY epoch",
    "acc": "SELECT test_acc FROM epoch WHERE network_id = ? ORDER BY epoch",
    "spread": "SELECT weight_spread FROM net_result WHERE network_id = ? ORDER BY epoch",
    "crossing": "SELECT class_crossing FROM activation_result WHERE network_id = ? ORDER BY epoch",
}
RESULTS = [  # (title, query name, correlation or None)
    ("Mean normalized neural persistence vs. test accuracy:", "np_by_epoch", None),
    ("Per layer, first vs. last epoch:", "np_by_layer", ("mean NP vs. test accuracy", "np", "acc", None)),
    ("Whole network per epoch (graph filtration, weight spread, mean vineyard distance):",
     "net_by_epoch", None),
    ("Which layer's topology moved most during training:", "layer_movement",
     ("mean NP vs. weight spread", "np", "spread",
      "|correlation| near 1: NP mostly reflects the weight distribution (Girrbach et al. 2023)")),
    ("Activation space (Rips on the last hidden layer) per epoch:", "activation_by_epoch",
     ("class crossing vs. test accuracy", "crossing", "acc",
      "class crossing = share of H0 merges joining different classes; 0 = classes separate")),
    ("First vs. last epoch, all filtrations:", "filtrations_first_last", None),
    ("Euler characteristic curve of the activations, last epoch (betti_curve table):", "euler_curve", None),
    ("Mapper graph of the activations, first vs. last epoch:", "mapper_first_last", None),
    ("Training curves: persistent dips and peaks (persistence >= 5% of the range):", "curve_features", None),
]
GRAPH_RESULTS = 4  # first 4 from the graph filtration, the rest only with other_filtrations
# fmt: on


class Report:
    # prints lines and keeps them for report.txt

    def __init__(self, quiet=False):
        self.lines, self.quiet = [], quiet

    def line(self, text=""):
        if not self.quiet:
            print(text)
        self.lines.append(text)

    def section(self, title):
        self.line(f"\n{'=' * 72}\n{title}\n{'=' * 72}")

    def table(self, title, cursor):
        self.line(f"\n{title}\n{format_query_result(cursor)}")

    def correlation(self, label, a, b, note=None):
        if len(a) > 2 and None not in a and None not in b and np.std(a) > 0 and np.std(b) > 0:
            self.line(f"\nCorrelation ({label}): {np.corrcoef(a, b)[0, 1]:.3f}" + (f"\n({note})" if note else ""))


def load_params(argv):
    # settings from the command line, a .json file, or run/params.json
    arg = argv[1] if len(argv) > 1 else str(ROOT / "run" / "params.json")
    return check_params(json.loads(Path(arg).read_text()) if arg.endswith(".json") else {"network": arg})


def check_params(params):
    unknown = set(params) - set(DEFAULTS)
    if unknown:
        raise SystemExit(f"unknown params: {sorted(unknown)}")
    return {**DEFAULTS, **params}


# -- probe
class Probe:
    # labeled inputs for the activation filtrations
    # kind: "forward" (run the network), "saved" (activations in the file) or "none"

    def __init__(self, params, meta, first_extras, n_layers):
        self.kind, self.raw, self.repeats = "none", (None, None, None), 1
        self.layer = meta.get("activation_layer", n_layers - 2)
        n, choice = params["probe_points"], params["probe"]
        if choice == "none" or not params["other_filtrations"]:
            return
        if choice == "auto" and "acts" in first_extras:
            self.kind, self.repeats = "saved", len(meta.get("probe", {}).get("templates", [None]))
            self.y = np.asarray(first_extras["labels"])[:: self.repeats][:n]
            self.description = f"{len(self.y)} saved activations ({meta.get('dataset')})"
            return
        if choice == "auto":  # the network's own test inputs
            found = probe_inputs(meta.get("dataset"), n)
            if found is None:
                return
            X, y, self.is_cnn = found
        else:
            data = np.load(ROOT / choice)
            X, y, self.is_cnn = data["X"][:n], data["y"][:n], False
        self.kind, self.X, self.y, self.layer = "forward", X, y, n_layers - 2  # last hidden layer
        raw = X.reshape(len(X), -1)  # same measures on the raw inputs
        act, dgms, _ = nt.activation_topology(raw, y)
        self.raw = (act["class_crossing"], act["h1_count"], nt.mapper_summary(raw, y, dgms[0])["purity"])
        self.description = f"{len(y)} labelled {meta.get('dataset') or choice} inputs"

    def activations(self, Ws, bs, extras):
        if self.kind == "saved":
            A = np.asarray(extras["acts"])  # averaged in float32
            return A.reshape(-1, self.repeats, A.shape[1]).mean(axis=1)[: len(self.y)]
        if not self.is_cnn and not layers_chain(Ws):
            raise SystemExit("probe: a forward pass needs layers that chain (an MLP); use probe 'none'")
        bs = [np.zeros(W.shape[1]) if b is None else b for W, b in zip(Ws, bs, strict=True)]
        return network_activations(Ws, bs, self.X, self.is_cnn)[self.layer].reshape(len(self.X), -1)


# -- per-snapshot analysis
class GraphFiltration:
    # neural persistence, vineyard and weight spread

    def __init__(self, db, net, p, whole):
        self.db, self.net, self.p, self.whole, self.previous = db, net, p, whole, {}

    def __call__(self, ep, Ws):
        w_max = max(np.abs(W).max() for W in Ws)
        for layer, W in enumerate(Ws):
            pers = layer_persistence_values(W, w_max)
            diagram = np.c_[np.zeros_like(pers), pers]  # (0, persistence) points for the vineyard
            prev = self.previous.get(layer)
            moved = None if prev is None else sliced_wasserstein_distance(prev, diagram)
            self.previous[layer] = diagram
            row = (self.net, ep, layer, *W.shape, *norm_of_persistence(pers, sum(W.shape), self.p), moved)
            self.db.execute("INSERT INTO np_result VALUES (?, ?, ?, ?, ?, ?, ?, ?)", row)
        spread = float(np.concatenate([(np.abs(W) / w_max).ravel() for W in Ws]).std())
        whole = whole_network_persistence(Ws, self.p) if self.whole else (None, None)
        self.db.execute("INSERT INTO net_result VALUES (?, ?, ?, ?, ?)", (self.net, ep, *whole, spread))


class OtherFiltrations:
    # Rips, Betti curves and Mapper on activations; Rips on neurons; cubical on receptive fields

    def __init__(self, db, net, probe, shapes):
        self.db, self.net, self.probe = db, net, probe
        self.neuron_layer = int(np.argmax([n_out for _, n_out in shapes[:-1]] or [shapes[0][1]]))
        self.fields = self.last_acts = None

    def insert(self, table, *values):
        marks = ", ".join("?" * (len(values) + 1))
        self.db.execute(f"INSERT INTO {table} VALUES ({marks})", (self.net, *values))

    def __call__(self, ep, Ws, bs, extras):
        if self.probe.kind != "none":
            acts = self.last_acts = self.probe.activations(Ws, bs, extras)
            act, dgms, diam = nt.activation_topology(acts, self.probe.y)
            self.insert("activation_result", ep, self.probe.layer, *act.values())
            for row in nt.betti_curve_rows(dgms, diam):
                self.insert("betti_curve", ep, *row)
            self.insert("mapper_result", ep, *nt.mapper_summary(acts, self.probe.y, dgms[0]).values())
        neurons = nt.neuron_topology(Ws[self.neuron_layer])
        self.insert("neuron_result", ep, self.neuron_layer, *neurons.values())
        self.fields = nt.receptive_field_topology(Ws[0])
        if self.fields:
            self.insert("receptive_field_result", ep, *self.fields.values())

    def finish(self):
        # 1-D filtration of the training curves, plus the probe row
        for name, sql in CURVES.items():
            rows = self.db.execute(sql, (self.net,)).fetchall()
            if len(rows) > 2 and None not in (v for _, v in rows):
                for feature in nt.curve_features(*zip(*rows, strict=True)):
                    self.insert("curve_feature", name, *feature)
        if self.probe.kind != "none":
            y, rng = self.probe.y, np.random.default_rng(0)
            shuffles = [nt.class_crossing_fraction(self.last_acts, rng.permutation(y)) for _ in range(20)]
            self.chance = float(np.mean(shuffles))
            n_classes = len(set(y.tolist()))
            self.insert("probe", self.probe.description, len(y), n_classes, *self.probe.raw, self.chance)


# -- report
def describe_input(rep, src, meta):
    rep.section("1. INPUT")
    first = src.files[src.epochs[0]]
    rep.line(f"network : {meta['name']}  ({meta['n_weights']:,} weights in {len(src.matrices)} matrices)")
    more = f"  (+ {len(src.epochs) - 1} more files)" if len(src.epochs) > 1 else ""
    rep.line(f"source  : {first.parent} (network folder)" if src.repo_format else f"source  : {first}{more}")
    if "snapshots" in meta:
        rep.line(f"note    : each 'epoch' is a snapshot of {meta['snapshots']}")
    rep.line(f"epochs  : {len(src.epochs)} ({src.epochs[0]}..{src.epochs[-1]}), analyzed one at a time")
    names = src.matrices if len(src.matrices) <= 6 else [*src.matrices[:3], "...", *src.matrices[-2:]]
    rep.line(f"matrices: {', '.join(names)}")


def show_database(rep, db, db_path, net, queries, rows):
    rep.section("3. DATABASE")
    for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"):
        rep.line(f"{name:<22} {db.execute(f'SELECT COUNT(*) FROM {name}').fetchone()[0]:>12,} rows")
    rep.line(f"{'file size':<22} {db_path.stat().st_size / 1e6:>12.2f} MB")
    rep.table("network:", db.execute("SELECT * FROM network"))
    for name, order in (("layer", "layer"), ("epoch", "epoch"), ("weight", "epoch")):
        rep.table(f"{name} (first {rows}):", db.execute(f"SELECT * FROM {name} ORDER BY {order} LIMIT ?", (rows,)))
    rep.table("weights per layer, last epoch:", db.execute(queries["weights_summary"], {"net": net}))


def summarize_filtrations(rep, src, graph, other, probe, timing):
    n, n_layers = len(src.epochs), len(src.matrices)
    rep.section("4. TDA: GRAPH FILTRATION")
    whole = f" + {n} whole-network diagrams" if graph.whole else " (layers do not chain: no whole network)"
    rep.line(f"graph filtration : {n * n_layers} layer diagrams{whole}")
    rep.line(f"vineyard         : {(n - 1) * n_layers} epoch-to-epoch distances;  p = {graph.p}")
    rep.line(f"computed in {timing['graph']:.2f} s")
    rep.section("5. TDA: OTHER FILTRATIONS")
    if probe.kind == "none":
        rep.line("activation Rips  : skipped (no probe set; set the probe param to an .npz with X and y)")
    else:
        rep.line(f"probe set        : {probe.description} in {len(set(probe.y.tolist()))} classes")
        if probe.repeats > 1:
            rep.line(f"                   (one point per word, averaged over its {probe.repeats} prompts)")
        if probe.raw[0] is not None:
            crossing, loops, purity = probe.raw
            raw = f"class crossing {crossing:.3f}, {loops} loops, Mapper purity {purity:.3f}"
            rep.line(f"                   raw inputs: {raw}")
        rep.line(f"                   class crossing at chance (shuffled labels, last epoch): {other.chance:.3f}")
        rep.line(f"activation Rips  : {n} H0/H1 diagrams of layer {probe.layer} outputs, Betti curves, Mapper")
    rep.line(f"neuron Rips      : {n} diagrams of the widest hidden layer's neurons (layer {other.neuron_layer})")
    if other.fields:
        size, k = f"{other.fields['side']}x{other.fields['side']}", other.fields["n_fields"]
        rep.line(f"receptive fields : {n} x {k} cubical diagrams of {size} weight images")
    else:
        rep.line("receptive fields : skipped (first-layer inputs are not a square image)")
    rep.line(f"training curves  : 1-D sublevel filtration of {', '.join(CURVES)} (where recorded)")
    rep.line(f"computed in {timing['other']:.2f} s")


def results(rep, db, net, queries, epochs, tol, other):
    rep.section("6. RESULTS")
    series = {k: [r[0] for r in db.execute(sql, (net,))] for k, sql in PER_EPOCH.items()}
    for i, (title, name, corr) in enumerate(RESULTS if other else RESULTS[:GRAPH_RESULTS]):
        if i == GRAPH_RESULTS:
            rep.line("\n--- other filtrations ---")
        rep.table(title, db.execute(queries[name], {"net": net}))
        if name == "np_by_layer":
            last_big = db.execute(queries["last_big_change"], {"net": net, "tol": tol}).fetchone()[0]
            stable = epochs[0] + 1 if last_big is None else last_big + 1
            rep.line(f"\nNP not yet stable (still changing >= {tol:.0%} per epoch)" if stable > epochs[-1]
                     else f"\nNP stable (change < {tol:.0%} per epoch) from epoch: {stable}")  # fmt: skip
        if corr:
            label, a, b, note = corr
            rep.correlation(label, series[a], series[b], note)


def timing_line(label, n_weights, t):
    times = "   ".join(f"{t[k]:>{w}.2f}" for k, w in (("store", 7), ("read", 6), ("graph", 7), ("other", 7)))
    return f"{label:>5}   {n_weights:>14,}   {times}"


# -- main
def analyze_network(params, quiet=False):
    # analyze one network, returns its output folder
    params = check_params(params)
    keys = ("include", "exclude", "orientation", "epochs")
    src = WeightSource(params["network"], root=ROOT, name=params["run_name"], **{k: params[k] for k in keys})
    meta, run_name = src.meta, params["run_name"] or src.meta["name"]
    out = ROOT / params["output_dir"] / run_name
    out.mkdir(parents=True, exist_ok=True)
    db_path = out / "run.db"
    db_path.unlink(missing_ok=True)
    db = sqlite3.connect(db_path)
    db.execute("PRAGMA journal_mode = MEMORY")  # faster bulk insert
    db.execute("PRAGMA synchronous = OFF")
    queries, rep = load_named_queries(), Report(quiet)
    rep.line(f"tda-nn-db analysis   run: {run_name}\nparams: {json.dumps(params)}")
    describe_input(rep, src, meta)

    rep.section("2. STORE AND ANALYZE, ONE SNAPSHOT AT A TIME")
    rep.line("epoch   weights stored   store s   read s   graph s   other s")
    history = {h["epoch"]: h for h in meta.get("history", [])}
    total = dict.fromkeys(("store", "read", "graph", "other"), 0.0)
    net = None
    for ep in src.epochs:
        t = [time.time()]
        Ws, bs, extras = src.snapshot(ep)  # from the file
        if net is None:
            shapes = [W.shape for W in Ws]
            net = create_network(db, meta, src.matrices, shapes, [b is not None for b in bs])
            probe = Probe(params, meta, extras, len(Ws))
            graph = GraphFiltration(db, net, params["p"], layers_chain(Ws))
            other = OtherFiltrations(db, net, probe, shapes)
        store_snapshot(db, net, ep, Ws, bs, history.get(ep))
        t.append(time.time())
        Ws, bs = read_snapshot(db, net, ep)  # back from the database
        t.append(time.time())
        graph(ep, Ws)
        t.append(time.time())
        if params["other_filtrations"]:
            other(ep, Ws, bs, extras)
        db.commit()
        t.append(time.time())
        step = dict(zip(total, np.diff(t), strict=True))
        total = {k: total[k] + step[k] for k in total}
        rep.line(timing_line(ep, sum(W.size for W in Ws), step))
        del Ws, bs, extras  # one snapshot in memory at a time
    if params["other_filtrations"]:
        other.finish()
        db.commit()
    rep.line(timing_line("total", meta["n_weights"] * len(src.epochs), total))

    show_database(rep, db, db_path, net, queries, params["show_rows"])
    summarize_filtrations(rep, src, graph, other, probe, total)
    results(rep, db, net, queries, src.epochs, params["stable_tolerance"], params["other_filtrations"])
    report = out / "report.txt"
    rep.line(f"\nreport: {report.relative_to(ROOT) if report.is_relative_to(ROOT) else report}")
    (out / "report.txt").write_text("\n".join(rep.lines) + "\n")
    db.close()
    return out


def main():
    analyze_network(load_params(sys.argv))


if __name__ == "__main__":
    main()
