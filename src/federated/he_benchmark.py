"""
Paillier HE micro-benchmark for periodic synchronization.

This module does not alter training dynamics. It only measures cryptographic
overhead of one synchronization round and estimates total training overhead.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

try:
    from phe import paillier
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "python-paillier is required. Install with: pip install phe"
    ) from exc


@dataclass
class HEBenchmarkResult:
    rank: int
    encrypt_ms: float
    compute_ms: float
    decrypt_ms: float
    total_ms: float


def _one_sync_round(
    public_key,
    private_key,
    rank: int,
    samples: int = 1
) -> HEBenchmarkResult:
    # (R+1) scalars from each party: q term + R interaction terms
    pdn_scalars = np.random.randn(samples, rank + 1).astype(float)
    tn_scalars = np.random.randn(samples, rank + 1).astype(float)

    t0 = time.perf_counter()
    enc_pdn = [[public_key.encrypt(float(x)) for x in row] for row in pdn_scalars]
    enc_tn = [[public_key.encrypt(float(x)) for x in row] for row in tn_scalars]
    t1 = time.perf_counter()

    encrypted_totals = []
    for b in range(samples):
        # Additive terms: q_alpha + q_beta
        total = enc_pdn[b][0] + enc_tn[b][0]
        # Bilinear factors approximated as secure scalar products on encrypted scalars
        for r in range(rank):
            total = total + (enc_pdn[b][r + 1] * int(round(tn_scalars[b][r + 1] * 1000)))
        encrypted_totals.append(total)
    t2 = time.perf_counter()

    _ = [private_key.decrypt(x) for x in encrypted_totals]
    t3 = time.perf_counter()

    encrypt_ms = (t1 - t0) * 1000.0
    compute_ms = (t2 - t1) * 1000.0
    decrypt_ms = (t3 - t2) * 1000.0
    total_ms = (t3 - t0) * 1000.0

    return HEBenchmarkResult(
        rank=rank,
        encrypt_ms=encrypt_ms,
        compute_ms=compute_ms,
        decrypt_ms=decrypt_ms,
        total_ms=total_ms,
    )


def run_he_benchmark(
    ranks: List[int],
    repeats: int = 5,
    key_n_length: int = 1024,
    samples_per_sync: int = 1
) -> List[Dict[str, float]]:
    """
    Benchmark one synchronization round under different bilinear ranks.
    """
    public_key, private_key = paillier.generate_paillier_keypair(n_length=key_n_length)
    results: List[Dict[str, float]] = []

    for rank in ranks:
        rounds = [
            _one_sync_round(
                public_key=public_key,
                private_key=private_key,
                rank=rank,
                samples=samples_per_sync,
            )
            for _ in range(repeats)
        ]

        results.append(
            {
                "rank": rank,
                "encrypt_ms": float(np.mean([r.encrypt_ms for r in rounds])),
                "compute_ms": float(np.mean([r.compute_ms for r in rounds])),
                "decrypt_ms": float(np.mean([r.decrypt_ms for r in rounds])),
                "total_ms": float(np.mean([r.total_ms for r in rounds])),
                "std_total_ms": float(np.std([r.total_ms for r in rounds])),
            }
        )
    return results


def estimate_total_he_overhead_ms(
    total_gradient_updates: int,
    sync_interval: int,
    per_sync_ms: float
) -> float:
    """
    Estimate total HE overhead in milliseconds:
    T_HE = (T / K) * t_sync
    """
    sync_count = int(np.ceil(total_gradient_updates / max(1, sync_interval)))
    return float(sync_count * per_sync_ms)
