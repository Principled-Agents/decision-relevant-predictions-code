#!/usr/bin/env python
"""Download the pre-generated HumanEval+ code samples from the EvalPlus GitHub
release into artifacts/evalplus/humaneval, and the
HumanEval+ release file into data/ if it is missing.

    python scripts/download_evalplus_samples.py                 # greedy runs of every model (~3 MB)
    python scripts/download_evalplus_samples.py --temps 0.8 --models chatgpt code-llama-7b code-llama-13b \
        code-llama-34b codegen-16b codet5p-16b mistral-7b phind-code-llama-34b-v2 starcoder

(the runs scripts/score_evalplus.py scored). Assets are named
`<model>_temp_<temperature>.zip` (greedy runs appear as both `_temp_0.zip`
and `_temp_0.0.zip`); non-greedy runs hold 200 samples per task and are
about 18 MB each. `HumanEvalPlusGT.zip` (the re-implemented ground truths)
is skipped: the canonical solutions come from the dataset. Existing files
are not re-downloaded. Prints the files it fetched or found.
"""

import argparse
import fnmatch
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import resolve_path  # noqa: E402
from src.evalplus import DEFAULT_SAMPLES_DIR, parse_asset_name  # noqa: E402

RELEASE_API = "https://api.github.com/repos/evalplus/evalplus/releases/tags/v0.1.0"
# the dataset itself: tasks, canonical solutions, base and plus test inputs (what evalplus.data
# downloads); its version is part of the file name, and data.evalplus_dataset points at it
DATASET_VERSION = "v0.1.10"
DATASET_PATH = f"data/HumanEvalPlus-{DATASET_VERSION}.jsonl.gz"
DATASET_URL = f"https://github.com/evalplus/humanevalplus_release/releases/download/{DATASET_VERSION}/HumanEvalPlus.jsonl.gz"


def list_assets() -> list:
    with urllib.request.urlopen(RELEASE_API, timeout=60) as r:
        release = json.load(r)
    return release["assets"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", default=DEFAULT_SAMPLES_DIR, help="project-relative or absolute")
    ap.add_argument("--temps", type=float, nargs="+", default=[0.0], help="sampling temperatures to fetch")
    ap.add_argument("--models", nargs="+", default=["*"], help="glob patterns on the model name")
    args = ap.parse_args()

    args.out_dir = resolve_path(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dataset = resolve_path(DATASET_PATH)
    if dataset.exists():
        print(f"have {dataset}", flush=True)
    else:
        print(f"fetching {dataset.name} from {DATASET_URL}", flush=True)
        urllib.request.urlretrieve(DATASET_URL, dataset)
    wanted = []
    for asset in list_assets():
        parsed = parse_asset_name(asset["name"])
        if parsed is None:
            continue
        model, temp = parsed
        if temp in args.temps and any(fnmatch.fnmatch(model, p) for p in args.models):
            wanted.append(asset)
    total_mb = sum(a["size"] for a in wanted) / 1e6
    print(f"{len(wanted)} assets, {total_mb:.1f} MB -> {args.out_dir}", flush=True)
    for asset in sorted(wanted, key=lambda a: a["name"]):
        dest = args.out_dir / asset["name"]
        if dest.exists() and dest.stat().st_size == asset["size"]:
            print(f"  have {asset['name']}", flush=True)
            continue
        print(f"  fetching {asset['name']} ({asset['size'] / 1e6:.1f} MB)", flush=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(asset["browser_download_url"], tmp)
        tmp.rename(dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
