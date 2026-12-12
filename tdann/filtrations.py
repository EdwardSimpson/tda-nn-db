# filtrations that turn data into persistence diagrams ((n, 2) arrays of birth, death)
#
# graph     neural_persistence, whole_network_persistence
# Rips      rips_persistence_diagrams
# sublevel  cubical_persistence_diagrams, signal_persistence_diagram
# time      vineyard_distances, sliced_wasserstein_distance

import warnings

import numpy as np
from ripser import lower_star_img, ripser


class UnionFind:
    # disjoint sets, union returns False if already joined

    def __init__(self, n=0):
        self.parent = list(range(n))

    def find(self, a):
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return False
        self.parent[a] = b
        return True


# -- 1. graph
def _max_spanning_tree_persistence(n_vertices, edges, values):
    # H0 persistence of a graph filtered from the largest edge down (maximum spanning tree)
    uf, pers = UnionFind(n_vertices), []
    for k in np.argsort(-values, kind="stable"):
        if uf.union(*edges[k]):
            pers.append(1.0 - values[k])
            if len(pers) == n_vertices - 1:
                break
    return np.array(pers)


def layer_persistence_values(W, w_max):
    # persistences of one layer as a bipartite graph, edge values |W| / w_max
    n_in, n_out = W.shape
    i, j = np.indices(W.shape)
    edges = np.c_[i.ravel(), n_in + j.ravel()]
    return _max_spanning_tree_persistence(n_in + n_out, edges, (np.abs(W) / w_max).ravel())


def norm_of_persistence(pers, n_vertices, p=2):
    # (p-norm of persistences, normalized by its upper bound)
    value = float(np.linalg.norm(pers, ord=p))
    return value, value / (n_vertices - 1) ** (1 / p)


def neural_persistence(W, w_max, p=2):
    # neural persistence of one layer (Rieck et al. 2019): (value, normalized)
    return norm_of_persistence(layer_persistence_values(W, w_max), sum(W.shape), p)


def layers_chain(Ws):
    # True if each layer's outputs are the next layer's inputs (plain MLP)
    return all(a.shape[1] == b.shape[0] for a, b in zip(Ws, Ws[1:]))


def whole_network_persistence(Ws, p=2):
    # neural persistence of all layers as one graph: (value, normalized), layers must chain
    if not layers_chain(Ws):
        raise ValueError("layer shapes do not chain: " + ", ".join(f"{a}x{b}" for a, b in map(np.shape, Ws)))
    sizes = [Ws[0].shape[0]] + [W.shape[1] for W in Ws]
    offsets = np.cumsum([0] + sizes)
    w_max = max(np.abs(W).max() for W in Ws)
    edges, values = [], []
    for k, W in enumerate(Ws):
        i, j = np.indices(W.shape)
        edges.append(np.c_[offsets[k] + i.ravel(), offsets[k + 1] + j.ravel()])
        values.append((np.abs(W) / w_max).ravel())
    pers = _max_spanning_tree_persistence(int(offsets[-1]), np.vstack(edges), np.concatenate(values))
    return norm_of_persistence(pers, int(offsets[-1]), p)


# -- 2. distance
def rips_persistence_diagrams(points, maxdim=2, n_perm=None):
    # Rips persistence of a point cloud: [H0, H1, ...]
    # n_perm: H1 and up on a subsample, H0 on every point
    X = np.asarray(points, dtype=float)
    with warnings.catch_warnings():  # silence ripser's warning on square or wide inputs
        warnings.filterwarnings("ignore", message="The input (matrix is square|point cloud has more columns)")
        dgms = ripser(X, maxdim=maxdim, n_perm=n_perm)["dgms"]
        if n_perm is not None and n_perm < len(X):
            dgms[0] = ripser(X, maxdim=0)["dgms"][0]
    return dgms


# -- 3. sublevel
def cubical_persistence_diagrams(grid):
    # sublevel persistence of a 2-D grid: H0, plus H1 with gudhi
    grid = np.asarray(grid, dtype=float)
    try:
        import gudhi
    except ImportError:
        return [lower_star_img(grid)]
    cc = gudhi.CubicalComplex(top_dimensional_cells=grid)
    cc.compute_persistence()
    return [np.array(cc.persistence_intervals_in_dimension(d)).reshape(-1, 2) for d in range(grid.ndim)]


def signal_persistence_diagram(x):
    # H0 sublevel persistence of a 1-D signal (local minima and where they merge)
    x = np.asarray(x, dtype=float)
    uf, seen, pairs = UnionFind(len(x)), np.zeros(len(x), bool), []
    birth = x.copy()  # each component's birth value, kept at its root
    for i in np.argsort(x, kind="stable"):
        seen[i] = True
        for j in (i - 1, i + 1):
            if 0 <= j < len(x) and seen[j]:
                a, b = uf.find(i), uf.find(j)
                if a != b:
                    young, old = (a, b) if birth[a] > birth[b] else (b, a)
                    if birth[young] < x[i]:
                        pairs.append((birth[young], x[i]))
                    uf.parent[young] = old
    pairs.append((x.min(), np.inf))
    return np.array(pairs)


# -- 4. time
def sliced_wasserstein_distance(d1, d2, n_dirs=50):
    # sliced Wasserstein distance between two diagrams
    d1, d2 = (d[np.isfinite(d[:, 1])] for d in (d1, d2))
    diag = lambda d: np.repeat(d.mean(axis=1, keepdims=True), 2, axis=1)  # noqa: E731
    a, b = np.vstack([d1, diag(d2)]), np.vstack([d2, diag(d1)])
    if len(a) == 0:
        return 0.0
    angles = np.linspace(-np.pi / 2, np.pi / 2, n_dirs, endpoint=False)
    dirs = np.c_[np.cos(angles), np.sin(angles)]
    pa, pb = np.sort(a @ dirs.T, axis=0), np.sort(b @ dirs.T, axis=0)
    return float(np.abs(pa - pb).sum(axis=0).mean())  # (1/pi) * integral over directions


def vineyard_distances(diagrams):
    # sliced Wasserstein distance from each diagram to the next
    return [sliced_wasserstein_distance(a, b) for a, b in zip(diagrams[:-1], diagrams[1:], strict=True)]
