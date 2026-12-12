# filtrations applied to a network beyond its weight graph
#
# activations       Rips on the last hidden layer (class separation)
# neurons           Rips on the hidden neurons' weight vectors
# receptive fields  cubical filtration on first-layer weights as images
# training curves   dips and peaks of a curve over epochs
# summaries         Betti curves, landscapes, Mapper
# persistence divided by the diameter (or value range) to compare networks

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform

from .filtrations import cubical_persistence_diagrams, rips_persistence_diagrams, signal_persistence_diagram
from .topology import (
    FLOOR,
    betti_curve,
    build_mapper_graph,
    count_graph_components_and_loops,
    count_shapes,
    feature_lifetimes,
    persistence_landscape,
)

BETTI_STEPS = 20  # Betti curve sample points from 0 to the diameter
BLOB_THRESHOLD = 0.25  # min blob / ring lifetime, as a fraction of the value range
NEURON_H1_POINTS = 200  # subsample size for H1 on neurons


def finite_lifetimes(dgm):
    life = feature_lifetimes(dgm)
    return life[np.isfinite(life)]


def class_crossing_fraction(points, labels):
    # share of H0 merges (minimum spanning tree edges) joining different classes
    mst = minimum_spanning_tree(squareform(pdist(points))).tocoo()
    return float((labels[mst.row] != labels[mst.col]).mean())


def activation_topology(acts, labels):
    # Rips H0/H1 of the activations -> (measures, diagrams, diameter)
    dgms = rips_persistence_diagrams(acts, maxdim=1)
    diam = float(pdist(acts).max())
    l0, l1 = finite_lifetimes(dgms[0]) / diam, finite_lifetimes(dgms[1]) / diam
    scales = np.linspace(0, diam, 50)
    measures = {
        "n_points": len(acts),
        "h0_total": float(l0.sum()),
        "h1_count": int((l1 >= FLOOR).sum()),
        "h1_max": float(l1.max(initial=0)),
        "class_crossing": class_crossing_fraction(acts, labels),
        "landscape_h0": _landscape_norm(dgms[0], scales, diam),
        "landscape_h1": _landscape_norm(dgms[1], scales, diam),
    }
    return measures, dgms, diam


def _landscape_norm(dgm, scales, diam):
    # L2 norm of the first landscape, in units of the diameter
    lam = persistence_landscape(dgm, scales, k=1)[0] / diam
    return float(np.sqrt(np.sum(lam**2) * (scales[1] - scales[0]) / diam))


def betti_curve_rows(dgms, diam, steps=BETTI_STEPS):
    # (dim, step, scale, betti) for H0 and H1 at evenly spaced scales
    rel = np.linspace(0, 1, steps + 1)
    return [
        (dim, i, float(r), int(b))
        for dim, dgm in enumerate(dgms[:2])
        for i, (r, b) in enumerate(zip(rel, betti_curve(dgm, rel * diam), strict=True))
    ]


def neuron_topology(W, h1_points=NEURON_H1_POINTS):
    # Rips on hidden neurons (incoming weights scaled to length 1), H1 on a subsample for wide layers
    P = W.T / np.maximum(np.linalg.norm(W.T, axis=1, keepdims=True), 1e-12)
    dgms = rips_persistence_diagrams(P, maxdim=1, n_perm=h1_points if len(P) > h1_points else None)
    diam = float(pdist(P).max())
    shapes = count_shapes(dgms, diam)
    return {
        "n_neurons": len(P),
        "groups": shapes["clusters"],
        "loops": shapes["loops"],
        "h0_median": float(np.median(finite_lifetimes(dgms[0]) / diam)),
        "h1_max": float(finite_lifetimes(dgms[1]).max(initial=0) / diam),
    }


def receptive_field_topology(W0, threshold=BLOB_THRESHOLD):
    # blobs and rings of each first-layer neuron's weights as an image, averaged
    side = int(round(np.sqrt(W0.shape[0])))
    if side * side != W0.shape[0]:
        return None
    blobs, rings = [], []
    for col in W0.T:
        img, span = col.reshape(side, side), np.ptp(col) or 1.0
        b = r = 0
        for grid in (img, -img):
            dgms = cubical_persistence_diagrams(grid)
            b += int((finite_lifetimes(dgms[0]) >= threshold * span).sum()) + 1  # +1: the essential blob
            if len(dgms) > 1:
                r += int((finite_lifetimes(dgms[1]) >= threshold * span).sum())
        blobs.append(b)
        rings.append(r)
    has_h1 = len(cubical_persistence_diagrams(np.zeros((2, 2)))) > 1
    return {
        "n_fields": W0.shape[1],
        "side": side,
        "blobs": float(np.mean(blobs)),
        "rings": float(np.mean(rings)) if has_h1 else None,
    }


def curve_features(epochs, values):
    # persistent dips and peaks of a curve: (kind, epoch, value, persistence)
    # persistence relative to the curve's range, None for the global min / max
    x = np.asarray(values, dtype=float)
    span = np.ptp(x) or 1.0
    rows = []
    for kind, sign in (("dip", 1), ("peak", -1)):
        for birth, death in signal_persistence_diagram(sign * x):
            epoch = int(epochs[int(np.flatnonzero(sign * x == birth)[0])])
            pers = None if np.isinf(death) else float((death - birth) / span)
            rows.append((kind, epoch, float(sign * birth), pers))
    return rows


def mapper_graph(acts, labels, h0_dgm, n_intervals=10, overlap=0.3):
    # Mapper graph of the activations (lens: first principal component)
    # single-linkage clusters at the scale where H0 has one component per class
    # returns (nodes, edges, lens)
    n_classes = len(np.unique(labels))
    deaths = np.sort(finite_lifetimes(h0_dgm))[::-1]  # H0 birth 0, lifetime = death
    scale = float(deaths[min(n_classes, len(deaths)) - 1])
    centered = acts - acts.mean(axis=0)
    lens = centered @ np.linalg.svd(centered, full_matrices=False)[2][0]
    nodes, edges = build_mapper_graph(acts, lens=lens, n_intervals=n_intervals, overlap=overlap, cluster_scale=scale)
    return nodes, edges, lens


def mapper_summary(acts, labels, h0_dgm, n_intervals=10, overlap=0.3):
    # Mapper graph shape plus purity (share of points in their node's majority class)
    nodes, edges, _ = mapper_graph(acts, labels, h0_dgm, n_intervals, overlap)
    comps, loops = count_graph_components_and_loops(nodes, edges)
    majority = sum(np.bincount(labels[n]).max() for n in nodes)
    return {
        "nodes": len(nodes),
        "edges": len(edges),
        "components": comps,
        "loops": loops,
        "purity": float(majority / sum(len(n) for n in nodes)),
    }
