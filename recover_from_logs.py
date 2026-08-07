"""Recover run results from the stdout .log files after the run directories
were deleted (models + log.jsonl lost; the printed eval lines survive).

Each trainer prints lines of the form:
  ep  400 | train R=... | eval R=... pdn=... tn=... | vviol=... served=.../... queue=... | α ...

Usage: python recover_from_logs.py --dir results --out results/recovered.json
"""
import argparse
import glob
import json
import os
import re

PAT = re.compile(
    r"ep\s+(\d+)\s+\|\s+train R=\s*([-\d.]+).*?"
    r"eval R=\s*([-\d.]+)\s+pdn=\s*([-\d.]+)\s+tn=\s*([-\d.]+).*?"
    r"vviol=\s*([\d.]+)\s+served=\s*(\d+)/\s*(\d+)\s+queue=\s*([\d.]+)"
    r"(\s+\|\s+α\s+([\d.]+)/([\d.]+))?")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results")
    ap.add_argument("--out", default="results/recovered.json")
    args = ap.parse_args()

    out = {}
    for log in sorted(glob.glob(os.path.join(args.dir, "*.log"))):
        name = os.path.basename(log)[:-4]
        rows = []
        with open(log) as f:
            for line in f:
                m = PAT.search(line)
                if m:
                    rows.append({
                        "episode": int(m.group(1)),
                        "train_reward": float(m.group(2)),
                        "eval_reward": float(m.group(3)),
                        "eval_r_pdn": float(m.group(4)),
                        "eval_r_tn": float(m.group(5)),
                        "eval_vviol": float(m.group(6)),
                        "eval_served": float(m.group(7)),
                        "eval_required": float(m.group(8)),
                        "eval_queue": float(m.group(9)),
                    })
        if rows:
            out[name] = rows
            last = rows[-1]
            print(f"{name:<16} ep {last['episode']:4d} | "
                  f"eval R {last['eval_reward']:10.1f} | "
                  f"pdn {last['eval_r_pdn']:8.1f} | "
                  f"tn {last['eval_r_tn']:9.1f} | "
                  f"vviol {last['eval_vviol']:5.1f} | "
                  f"served {last['eval_served']:.0f}/{last['eval_required']:.0f} | "
                  f"queue {last['eval_queue']:5.1f}")
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nrecovered {len(out)} runs -> {args.out}")


if __name__ == "__main__":
    main()
