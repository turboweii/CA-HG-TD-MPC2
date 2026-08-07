"""Collapse scan for the d24hi ladder: which seeds exhibit the Independent-
SAC-style learning collapse (reward cliff, queue explosion, voltage blowup)?

Collapse signatures (calibrated on ind_d24hi_s7):
  CLIFF : eval_reward drops > 15k $/day from its peak to the final value
  QBOOM : peak queue > 200 vehicles
  VVOL  : peak vviol > 60
Any run with CLIFF or (QBOOM and VVOL together) is flagged as COLLAPSED.
Usage: python check_collapse.py [--pattern ind_/pip_/ctde_]
"""
import argparse
import glob
import json
import os

import numpy as np


def load(path):
    rows = []
    for line in open(path):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="", help="run-name prefix filter")
    args = ap.parse_args()

    print(f"{'run':<24}{'ep':>4}{'final':>10}{'drop':>8}{'qmax':>7}"
          f"{'vmax':>7}  verdict")
    print("-" * 78)
    collapsed = []
    for path in sorted(glob.glob("results/*/log.jsonl")):
        name = os.path.basename(os.path.dirname(path))
        if args.pattern and not name.startswith(args.pattern):
            continue
        rows = load(path)
        if not rows:
            continue
        ev = [r.get("eval_reward") for r in rows if "eval_reward" in r]
        if not ev:
            continue
        qu = [r.get("eval_queue", 0) for r in rows]
        vv = [r.get("eval_vviol", 0) for r in rows]
        final = ev[-1]
        drop = max(ev) - final
        qmax, vmax = max(qu), max(vv)
        flags = []
        if drop > 15000:
            flags.append("CLIFF %.0fk" % (drop / 1000))
        if qmax > 200:
            flags.append("QBOOM")
        if vmax > 60:
            flags.append("VVOL")
        bad = "CLIFF" in flags[0] if flags else False
        bad = bad or ("QBOOM" in flags and "VVOL" in flags)
        verdict = "COLLAPSED!" if bad else ("ok" if not flags else ",".join(flags))
        if bad:
            collapsed.append(name)
        print(f"{name:<24}{len(ev):>4}{final:>10.0f}{drop:>8.0f}"
              f"{qmax:>7.0f}{vmax:>7.0f}  {verdict}")
    print("-" * 78)
    print(f"collapsed runs: {collapsed if collapsed else 'none'}")


if __name__ == "__main__":
    main()
