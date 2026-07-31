import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.federated.he_benchmark import (
    run_he_benchmark,
    estimate_total_he_overhead_ms,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Paillier HE micro-benchmark")
    parser.add_argument("--ranks", nargs="+", type=int, default=[2, 4, 8, 16])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--key-bits", type=int, default=1024)
    parser.add_argument("--samples-per-sync", type=int, default=1)
    parser.add_argument("--total-updates", type=int, default=480000)
    parser.add_argument("--sync-interval", type=int, default=20)
    parser.add_argument(
        "--output",
        type=str,
        default="results/he_benchmark_results.json",
    )
    args = parser.parse_args()

    rows = run_he_benchmark(
        ranks=args.ranks,
        repeats=args.repeats,
        key_n_length=args.key_bits,
        samples_per_sync=args.samples_per_sync,
    )

    for row in rows:
        row["estimated_total_overhead_ms"] = estimate_total_he_overhead_ms(
            total_gradient_updates=args.total_updates,
            sync_interval=args.sync_interval,
            per_sync_ms=row["total_ms"],
        )

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    print("HE benchmark results:")
    for row in rows:
        print(
            f"rank={row['rank']:>2} | total={row['total_ms']:.3f} ms | "
            f"est_total={row['estimated_total_overhead_ms'] / 1000.0:.2f} s"
        )
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
