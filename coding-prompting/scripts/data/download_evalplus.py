"""Step 1 of the dataset: download the HumanEval+ release file and EvalPlus's pre-generated
code samples.

    python scripts/data/download_evalplus.py [--dry-run]

The release file goes to data/evalplus/ (it is in the repository, so only the
samples are fetched when it is there). The samples are the assets of the EvalPlus GitHub
release v0.1.0, one zip per model and sampling temperature (`<model>_temp_<t>.zip`, each
holding `HumanEval_<n>/<k>.py`: the HumanEval prompt followed by the model's
completion; greedy runs hold one sample per task, the runs at temperature 0.8 200). The
ones fetched are the runs whose samples were scored (SCORED_RUNS, about 200 MB): every
program they hold counts when the tests are grouped (dedupe_tests.py), and the dataset's
solutions are drawn from four of them (select_samples.py). They go to
data/evalplus/samples/, which is not part of the repository.
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drp_coding.evalplus import RELEASE, SAMPLES, parse_asset_name  # noqa: E402

RELEASE_URL = "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz"
SAMPLES_API = "https://api.github.com/repos/evalplus/evalplus/releases/tags/v0.1.0"

GREEDY = ("chatgpt", "code-llama-13b", "code-llama-34b", "code-llama-7b", "codegen-16b", "codegen-2b", "codegen-6b",
          "codegen2-16b", "codegen2-1b", "codegen2-3b", "codegen2-7b", "codet5p-16b", "codet5p-2b", "codet5p-6b",
          "gpt-4", "gpt-4-1106-preview", "gpt-j", "gptneo-2b", "incoder-1b", "incoder-6b", "mistral-7b",
          "phind-code-llama-34b-v2", "polycoder", "santacoder", "stablelm-7b", "starcoder", "starcoderbase-1b",
          "starcoderbase-3b", "starcoderbase-7b", "vicuna-13b", "vicuna-7b")
SAMPLED = ("chatgpt", "code-llama-13b", "code-llama-34b", "code-llama-7b", "codegen-16b", "codet5p-16b", "mistral-7b",
           "phind-code-llama-34b-v2", "starcoder")
SCORED_RUNS = {(m, 0.0) for m in GREEDY} | {(m, 0.8) for m in SAMPLED}  # (model, temperature)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="list what would be fetched")
    args = ap.parse_args()
    if RELEASE.exists():
        print(f"have {RELEASE}")
    elif not args.dry_run:
        print(f"fetching {RELEASE.name}")
        RELEASE.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(RELEASE_URL, RELEASE)
    with urllib.request.urlopen(SAMPLES_API, timeout=60) as r:
        assets = [a for a in json.load(r)["assets"] if parse_asset_name(a["name"]) in SCORED_RUNS]
    print(f"{len(assets)} sample zips, {sum(a['size'] for a in assets) / 1e6:.0f} MB -> {SAMPLES}")
    SAMPLES.mkdir(parents=True, exist_ok=True)
    for asset in sorted(assets, key=lambda a: a["name"]):
        dest = SAMPLES / asset["name"]
        if dest.exists() and dest.stat().st_size == asset["size"]:
            continue
        print(f"  {'would fetch' if args.dry_run else 'fetching'} {asset['name']} ({asset['size'] / 1e6:.1f} MB)")
        if not args.dry_run:
            part = dest.with_suffix(".zip.part")
            urllib.request.urlretrieve(asset["browser_download_url"], part)
            part.rename(dest)


if __name__ == "__main__":
    main()
