"""Print results/results.csv as an aligned plain-text table.

  python3 -m bench.results_table [--model interfuser] [--official-only] [--csv path]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .recorder import DEFAULT_RESULTS

SHOW = ["run_id", "official", "manifest_version", "model", "pipeline", "n_measured",
        "e2e_p50_ms", "e2e_p99_ms", "fps", "power_active_w", "energy_per_frame_mj", "stage_p50_ms"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DEFAULT_RESULTS / "results.csv"))
    ap.add_argument("--model")
    ap.add_argument("--official-only", action="store_true")
    a = ap.parse_args(argv)
    p = Path(a.csv)
    if not p.exists():
        print(f"no results yet ({p})")
        return
    rows = list(csv.DictReader(open(p, newline="")))
    rows = [r for r in rows if (not a.model or r["model"] == a.model)
            and (not a.official_only or r["official"] == "1")]
    w = {c: max([len(c)] + [len(r[c]) for r in rows]) for c in SHOW}
    print("  ".join(c.ljust(w[c]) for c in SHOW))
    print("  ".join("-" * w[c] for c in SHOW))
    for r in rows:
        print("  ".join(r[c].ljust(w[c]) for c in SHOW))


if __name__ == "__main__":
    main()
