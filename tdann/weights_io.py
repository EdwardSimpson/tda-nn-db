# read network weights one snapshot at a time
#
# sources: a network folder (meta.json + epoch_XX.npz), weight file, folder, glob or list
# formats: .npz, .pt/.pth/.bin (needs torch), .safetensors
# every tensor with 2+ dimensions matching `include`, not `exclude` -> (inputs x outputs) matrix

import glob
import json
import re
from pathlib import Path

import numpy as np

FORMATS = (".npz", ".pt", ".pth", ".bin", ".safetensors")
DEFAULT_EXCLUDE = r"embed|wte|wpe|lm_head|norm"


def natural_key(path):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(path))]


def find_files(spec, root=Path(".")):
    # snapshot files for a path, folder, glob or list
    if isinstance(spec, (list, tuple)):
        return [f for s in spec for f in find_files(s, root)]
    path = Path(spec) if Path(spec).is_absolute() else Path(root) / spec
    if any(c in str(spec) for c in "*?["):
        files = [Path(f) for f in glob.glob(str(path))]
    elif path.is_dir():
        files = [f for f in path.iterdir() if f.suffix in FORMATS]
    else:
        files = [path]
    files = sorted((f for f in files if f.suffix in FORMATS), key=natural_key)
    if not files:
        raise FileNotFoundError(f"no weight files ({', '.join(FORMATS)}) found for {spec!r}")
    return files


def read_tensors(path):
    # {name: array} for every tensor in a weight file
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path) as data:
            return {k: data[k] for k in data.files}
    if path.suffix == ".safetensors":
        from safetensors.numpy import load_file

        return load_file(path)
    import torch  # .pt / .pth / .bin

    obj = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        obj = obj["state_dict"]
    return {k: v.detach().float().numpy() for k, v in obj.items() if hasattr(v, "detach")}


def as_matrix(t, orientation):
    # weight tensor as an (inputs x outputs) matrix
    if orientation == "out_in":
        return t.reshape(t.shape[0], -1).T
    return t if t.ndim == 2 else t.reshape(-1, t.shape[-1])


def bias_name(name):
    if re.fullmatch(r"W\d+", name):
        return "b" + name[1:]
    return re.sub(r"weight(?!.*weight)", "bias", name) if "weight" in name else None


class WeightSource:
    # snapshots of one network, read one at a time
    # snapshot(epoch) -> (weights, biases, extras)

    def __init__(
        self,
        spec,
        root=Path("."),
        include=".",
        exclude=DEFAULT_EXCLUDE,
        orientation="auto",
        epochs="all",
        name=None,
    ):
        folder = Path(spec) if isinstance(spec, str) and Path(spec).is_absolute() else Path(root) / str(spec)
        self.repo_format = isinstance(spec, str) and (folder / "meta.json").exists()
        if self.repo_format:  # this repo's network folders
            self.meta = json.loads((folder / "meta.json").read_text())
            files = {int(f.stem.split("_")[1]): f for f in sorted(folder.glob("epoch_*.npz"))}
            self.include, self.exclude, self.orientation = r"W\d+$", None, "in_out"
        else:
            files = dict(enumerate(find_files(spec, root), start=1))
            self.include, self.exclude = include, exclude
            self.orientation = orientation
        self.files = {ep: f for ep, f in files.items() if epochs == "all" or ep in epochs}
        if not self.files:
            raise ValueError(f"no snapshots selected from {spec!r} (epochs={epochs})")
        self.epochs = sorted(self.files)
        first = read_tensors(self.files[self.epochs[0]])
        self.matrices = self._select(first)
        if not self.matrices:
            raise ValueError(f"no tensors with 2+ dimensions match include={include!r} exclude={exclude!r}")
        if not self.repo_format:
            self.meta = self._build_meta(first, name or Path(str(spec).split("*")[0]).stem or "weights")

    def _orientation(self, path):
        if self.orientation != "auto":
            return self.orientation
        return "in_out" if Path(path).suffix == ".npz" else "out_in"

    def _select(self, tensors):
        names = [k for k, t in tensors.items() if np.ndim(t) >= 2 and re.search(self.include, k)]
        if self.exclude:
            names = [k for k in names if not re.search(self.exclude, k)]
        return sorted(names, key=natural_key) if self.repo_format else names

    def _build_meta(self, tensors, name):
        orient = self._orientation(self.files[self.epochs[0]])
        Ws = [as_matrix(tensors[k], orient) for k in self.matrices]
        chain = all(a.shape[1] == b.shape[0] for a, b in zip(Ws, Ws[1:]))
        layers = [Ws[0].shape[0], *(W.shape[1] for W in Ws)] if chain else [f"d{Ws[0].shape[0]}", *self.matrices]
        meta = {
            "name": name,
            "layers": layers,
            "n_weights": int(sum(W.size for W in Ws)),
            "dataset": None,
            "source": [str(f) for f in self.files.values()],
        }
        if "acts" in tensors and "labels" in tensors:
            meta |= {"dataset": "precomputed probe", "precomputed_activations": True}
        return meta

    def snapshot(self, epoch):
        path = self.files[epoch]
        tensors = read_tensors(path)
        missing = [k for k in self.matrices if k not in tensors]
        if missing:
            raise KeyError(f"{path.name} is missing tensors {missing[:3]}")
        orient = self._orientation(path)
        Ws = [np.ascontiguousarray(as_matrix(tensors[k], orient), dtype=np.float64) for k in self.matrices]
        bs = []
        for k, W in zip(self.matrices, Ws, strict=True):
            b = tensors.get(bias_name(k))
            bs.append(np.asarray(b, dtype=np.float64).ravel() if b is not None and b.size == W.shape[1] else None)
        extras = {k: tensors[k] for k in ("acts", "labels") if k in tensors}
        return Ws, bs, extras
