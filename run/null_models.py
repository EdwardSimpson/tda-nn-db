# null models: same weight values, one kind of structure destroyed
#
# Run: python run/null_models.py [network ...]   (default: small medium large very_large)
#
# relabel neurons, scramble pixels   same function (sanity checks)
# flip signs                         random signs
# shuffle inputs / outputs           each neuron's incoming / outgoing weights shuffled
# shuffle layer                      all weights of a layer shuffled
# output: outputs/null_models.txt and outputs/null_models.db

import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "networks"))

from common import load_digits_split  # noqa: E402

from tdann import network_topology as nt  # noqa: E402
from tdann.activations import mlp_activations  # noqa: E402
from tdann.filtrations import layer_persistence_values, norm_of_persistence  # noqa: E402

NULLS = ["trained", "relabel neurons", "scramble pixels", "flip signs", "shuffle inputs", "shuffle outputs",
         "shuffle layer"]  # fmt: skip
MEASURES = ["accuracy", "np", "functional_np", "blobs", "crossing", "purity", "loops"]
SEEDS = 5
NETWORKS = ["small", "medium", "large", "very_large"]


def load(name, epoch=30):
    d = np.load(ROOT / "networks" / name / f"epoch_{epoch:02d}.npz")
    n = sum(k.startswith("W") for k in d.files)
    return [d[f"W{i}"].astype(float) for i in range(n)], [d[f"b{i}"].astype(float) for i in range(n)]


def null_model(kind, Ws, bs, X, rng):
    # (Ws, bs, X) with one kind of structure destroyed
    Ws, bs = [W.copy() for W in Ws], [b.copy() for b in bs]
    if kind == "relabel neurons":
        for k in range(len(Ws) - 1):
            p = rng.permutation(Ws[k].shape[1])
            Ws[k], bs[k], Ws[k + 1] = Ws[k][:, p], bs[k][p], Ws[k + 1][p, :]
    elif kind == "scramble pixels":
        q = rng.permutation(Ws[0].shape[0])
        Ws[0], X = Ws[0][q, :], X[:, q]
    elif kind == "flip signs":
        Ws = [W * rng.choice([-1.0, 1.0], size=W.shape) for W in Ws]
    elif kind == "shuffle inputs":  # shuffle each neuron's incoming weights
        Ws = [rng.permuted(W, axis=0) for W in Ws]
    elif kind == "shuffle outputs":  # shuffle each unit's outgoing weights
        Ws = [rng.permuted(W, axis=1) for W in Ws]
    elif kind == "shuffle layer":
        Ws = [rng.permutation(W.ravel()).reshape(W.shape) for W in Ws]
    return Ws, bs, X


def mean_np(Ws, scale=None):
    # mean NP over layers, each layer normalized on its own
    # with `scale`: each |w_ij| times the activity of input i first
    graphs = [np.abs(W) * (scale[k][:, None] if scale else 1.0) for k, W in enumerate(Ws)]
    return float(np.mean([norm_of_persistence(layer_persistence_values(G, G.max()), sum(G.shape))[1] for G in graphs]))


def measure(Ws, bs, X, y):
    acts = mlp_activations(Ws, bs, X)  # every layer's outputs, last = logits
    inputs = [X, *acts[:-1]]
    hidden = acts[-2]
    act, dgms, _ = nt.activation_topology(hidden, y)
    return {
        "accuracy": float((acts[-1].argmax(1) == y).mean()),
        "np": mean_np(Ws),
        "functional_np": mean_np(Ws, [a.std(axis=0) for a in inputs]),
        "blobs": nt.receptive_field_topology(Ws[0])["blobs"],
        "crossing": act["class_crossing"],
        "purity": nt.mapper_summary(hidden, y, dgms[0])["purity"],
        "loops": act["h1_count"],
    }


def main(names=None, quiet=False):
    names = names or sys.argv[1:] or NETWORKS
    _, X, _, y = load_digits_split()
    db_path = ROOT / "outputs" / "null_models.db"
    db_path.unlink(missing_ok=True)
    db = sqlite3.connect(db_path)
    db.execute(f"CREATE TABLE null_result (network TEXT, null_model TEXT, seed INTEGER, {', '.join(MEASURES)})")
    for name in names:
        t = time.time()
        Ws, bs = load(name)
        for kind in NULLS:
            for seed in range(1 if kind == "trained" else SEEDS):
                m = measure(*null_model(kind, Ws, bs, X, np.random.default_rng(seed)), y)
                db.execute(f"INSERT INTO null_result VALUES (?, ?, ?, {', '.join('?' * len(MEASURES))})",
                           (name, kind, seed, *m.values()))  # fmt: skip
        db.commit()
        if not quiet:
            print(f"{name:<12} {time.time() - t:6.1f} s")
    raw, dgms, _ = nt.activation_topology(X, y)
    db.execute("CREATE TABLE raw_inputs (crossing, purity, loops)")
    db.execute("INSERT INTO raw_inputs VALUES (?, ?, ?)",
               (raw["class_crossing"], nt.mapper_summary(X, y, dgms[0])["purity"], raw["h1_count"]))  # fmt: skip
    db.commit()
    lines = ["Null models: mean over seeds (5 per null model) at the last epoch; one block per network", ""]
    for name in names:
        lines.append(f"{name}\n{'null model':<17}" + "".join(f"{m:>15}" for m in MEASURES))
        for kind in NULLS:
            avg = db.execute(f"SELECT {', '.join(f'AVG({m})' for m in MEASURES)} FROM null_result "
                             "WHERE network = ? AND null_model = ?", (name, kind)).fetchone()  # fmt: skip
            lines.append(f"{kind:<17}" + "".join(f"{v:>15.3f}" for v in avg))
        lines.append("")
    lines.append("raw input images: crossing {:.3f}, purity {:.3f}, loops {}".format(*db.execute(
        "SELECT * FROM raw_inputs").fetchone()))  # fmt: skip
    (ROOT / "outputs" / "null_models.txt").write_text("\n".join(lines) + "\n")
    if not quiet:
        print("\n".join(lines))


if __name__ == "__main__":
    main()
