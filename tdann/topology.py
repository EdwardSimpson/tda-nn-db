# shapes and summaries from persistence diagrams
#
# H0 = clusters, H1 = loops, H2 = voids; diagram = (n, 2) array of (birth, death)

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from .filtrations import UnionFind, rips_persistence_diagrams

NAMES = {0: "clusters", 1: "loops", 2: "voids"}
MIN_GAP = 1.5  # min ratio between a real feature and the next one
FLOOR = 0.05  # min feature size, as a fraction of the diameter


# -- counting
def feature_lifetimes(dgm):
    # death - birth for every feature
    return dgm[:, 1] - dgm[:, 0]


def point_cloud_diameter(points):
    # largest distance between two points
    from scipy.spatial.distance import pdist

    return float(pdist(np.asarray(points, dtype=float)).max())


def count_shapes(dgms, scale, min_gap=MIN_GAP, floor=FLOOR):
    # number of significant clusters, loops and voids
    # counted if at least floor * scale and min_gap times the next one
    counts = {}
    for dim, dgm in enumerate(dgms):
        p = feature_lifetimes(dgm)
        n_inf = int(np.sum(~np.isfinite(p)))
        p = np.sort(p[np.isfinite(p)])[::-1]
        below = np.append(p[1:], floor * scale)  # next feature down
        ok = p >= floor * scale
        ratios = np.where(ok, p / np.maximum(below, 1e-12), 0.0)
        n = int(np.argmax(ratios)) + 1 if len(p) and ratios.max() >= min_gap else 0
        counts[NAMES.get(dim, f"H{dim}")] = n_inf + n
    return counts


def find_shapes_in_points(points, maxdim=2, n_perm=None, **kw):
    # diagrams and shape counts of a point cloud
    dgms = rips_persistence_diagrams(points, maxdim=maxdim, n_perm=n_perm)
    return dgms, count_shapes(dgms, point_cloud_diameter(points), **kw)


# -- summaries
def betti_curve(dgm, scales):
    # number of features alive (birth <= s < death) at each scale s
    s = np.asarray(scales)[:, None]
    return ((dgm[:, 0] <= s) & (s < dgm[:, 1])).sum(axis=1)


def euler_characteristic_curve(dgms, scales):
    # Euler characteristic at each scale: clusters - loops + voids
    return sum((-1) ** d * betti_curve(dgm, scales) for d, dgm in enumerate(dgms))


def persistence_landscape(dgm, scales, k=3):
    # first k landscape functions (finite features only)
    dgm = dgm[np.isfinite(dgm[:, 1])]
    s = np.asarray(scales)[None, :]
    tents = np.maximum(0, np.minimum(s - dgm[:, :1], dgm[:, 1:] - s))  # one tent per feature
    tents = -np.sort(-tents, axis=0)
    out = np.zeros((k, s.shape[1]))
    out[: min(k, len(tents))] = tents[:k]
    return out


def persistence_image(dgm, size=20, sigma=None, span=None):
    # persistence image: Gaussians at (birth, persistence), weighted by persistence
    dgm = dgm[np.isfinite(dgm[:, 1])]
    if len(dgm) == 0:
        return np.zeros((size, size))
    b, p = dgm[:, 0], dgm[:, 1] - dgm[:, 0]
    lo, hi = span if span else (0.0, max(b.max(), p.max()) or 1.0)
    sigma = sigma or (hi - lo) / size
    g = np.linspace(lo, hi, size)
    gb = np.exp(-((g[:, None] - b[None]) ** 2) / (2 * sigma**2))  # (size, n)
    gp = np.exp(-((g[:, None] - p[None]) ** 2) / (2 * sigma**2))
    return (gp * p) @ gb.T  # rows = persistence, columns = birth


# -- mapper
def build_mapper_graph(points, lens=None, n_intervals=10, overlap=0.3, cluster_scale=None):
    # Mapper graph: clusters in overlapping lens intervals, joined when they share points
    # returns (nodes, edges)
    X = np.asarray(points, dtype=float)
    if lens is None:
        Xc = X - X.mean(axis=0)
        lens = Xc @ np.linalg.svd(Xc, full_matrices=False)[2][0]
    lens = np.asarray(lens)
    if cluster_scale is None:
        cluster_scale = 0.1 * point_cloud_diameter(X)
    lo, hi = lens.min(), lens.max()
    width = (hi - lo) / (n_intervals - (n_intervals - 1) * overlap)
    nodes = []
    for i in range(n_intervals):
        start = lo + i * width * (1 - overlap)
        idx = np.where((lens >= start) & (lens <= start + width))[0]
        if len(idx) == 1:
            nodes.append(idx)
        elif len(idx) > 1:
            labels = fcluster(linkage(X[idx], "single"), cluster_scale, criterion="distance")
            nodes += [idx[labels == c] for c in np.unique(labels)]
    members = [set(n.tolist()) for n in nodes]
    edges = [(i, j) for i in range(len(nodes)) for j in range(i + 1, len(nodes)) if members[i] & members[j]]
    return nodes, edges


def count_graph_components_and_loops(nodes, edges):
    # (components, loops) of a graph, loops = E - V + components
    uf = UnionFind(len(nodes))
    for i, j in edges:
        uf.union(i, j)
    components = len({uf.find(i) for i in range(len(nodes))})
    return components, len(edges) - len(nodes) + components
