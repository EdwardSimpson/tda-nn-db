# store network weights in SQLite and read them back

import re
from itertools import repeat
from pathlib import Path

import numpy as np

SQL_DIR = Path(__file__).resolve().parent / "sql"


def create_network(db, meta, layer_names, shapes, has_bias):
    # create the tables, insert the network and its layers
    db.executescript((SQL_DIR / "network_schema.sql").read_text())
    net = db.execute(
        "INSERT INTO network(name, layers, n_weights, dataset) VALUES (?, ?, ?, ?)",
        (meta["name"], "-".join(map(str, meta["layers"])), meta["n_weights"], meta.get("dataset")),
    ).lastrowid
    db.executemany(
        "INSERT INTO layer VALUES (?, ?, ?, ?, ?, ?)",
        [(net, i, n, *s, int(h)) for i, (n, s, h) in enumerate(zip(layer_names, shapes, has_bias, strict=True))],
    )
    return net


def store_snapshot(db, net, ep, Ws, bs, history=None):
    # insert one snapshot: epoch row, weights and biases (rows in key order)
    h = history or {}
    row = (net, ep, h.get("step"), h.get("train_acc"), h.get("test_acc"), h.get("loss"))
    db.execute("INSERT INTO epoch VALUES (?, ?, ?, ?, ?, ?)", row)
    for layer, W in enumerate(Ws):
        n_in, n_out = W.shape
        src = np.repeat(np.arange(n_in), n_out).tolist()
        dst = np.tile(np.arange(n_out), n_in).tolist()
        rows = zip(repeat(net), repeat(ep), repeat(layer), src, dst, W.ravel().tolist())
        db.executemany("INSERT INTO weight VALUES (?, ?, ?, ?, ?, ?)", rows)
    for layer, b in enumerate(bs or []):
        if b is not None:
            rows = zip(repeat(net), repeat(ep), repeat(layer), range(len(b)), np.asarray(b).tolist())
            db.executemany("INSERT INTO bias VALUES (?, ?, ?, ?, ?)", rows)
    db.commit()


def read_snapshot(db, net, ep):
    # rebuild one snapshot's weight matrices and biases from the database
    shapes = db.execute(
        "SELECT n_in, n_out, has_bias FROM layer WHERE network_id = ? ORDER BY layer", (net,)
    ).fetchall()
    sizes = [n_in * n_out for n_in, n_out, _ in shapes]
    cur = db.execute("SELECT value FROM weight WHERE network_id = ? AND epoch = ? ORDER BY layer, src, dst", (net, ep))
    flat = np.fromiter((r[0] for r in cur), dtype=np.float64, count=sum(sizes))
    parts = np.split(flat, np.cumsum(sizes)[:-1])
    Ws = [p.reshape(n_in, n_out) for p, (n_in, n_out, _) in zip(parts, shapes, strict=True)]
    rows = db.execute("SELECT layer, value FROM bias WHERE network_id = ? AND epoch = ? ORDER BY layer, dst", (net, ep))
    by_layer = {}
    for layer, v in rows:
        by_layer.setdefault(layer, []).append(v)
    bs = [np.array(by_layer[i]) if i in by_layer else None for i in range(len(shapes))]
    return Ws, bs


def load_named_queries(path=SQL_DIR / "network_queries.sql"):
    # {name: sql} from a file where each query starts with '-- @name'
    parts = re.split(r"^-- @(\w+).*\n", Path(path).read_text(), flags=re.M)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


def format_query_result(cur):
    # query result as a text table
    cols = [d[0] for d in cur.description]
    rows = [["NULL" if v is None else str(v) for v in r] for r in cur.fetchall()]
    widths = [max([len(c)] + [len(r[i]) for r in rows]) for i, c in enumerate(cols)]
    lines = [cols, ["-" * w for w in widths], *rows]
    return "\n".join("  ".join(v.ljust(w) for v, w in zip(line, widths, strict=True)).rstrip() for line in lines)
