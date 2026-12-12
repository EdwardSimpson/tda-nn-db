# analyze every saved network, then build the report
#
# Run: python run/analyze_all.py [--no-sweeps] [names...]

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_network import analyze_network  # noqa: E402
from make_report import make_report  # noqa: E402
from null_models import NETWORKS  # noqa: E402
from null_models import main as null_models  # noqa: E402


def saved_networks(include_sweeps=True):
    names = sorted(p.parent.name for p in (ROOT / "networks").glob("*/meta.json"))
    return [n for n in names if not n.startswith("_") and (include_sweeps or "_x" not in n)]


def main():
    args = sys.argv[1:]
    names = [a for a in args if not a.startswith("--")] or saved_networks("--no-sweeps" not in args)
    if not names:
        raise SystemExit("no saved networks: build them with  python networks/train_networks.py")
    start = time.time()
    for name in names:
        t = time.time()
        analyze_network({"network": f"networks/{name}"}, quiet=True)
        print(f"analyzed   {name:<24} {time.time() - t:6.1f} s")
    if all((ROOT / "networks" / n / "meta.json").exists() for n in NETWORKS):
        t = time.time()
        null_models(NETWORKS, quiet=True)
        print(f"null models {', '.join(NETWORKS)}  {time.time() - t:6.1f} s")
    make_report()
    print(f"done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
