"""One-command evaluation pipeline, invariant verification, and throughput benchmarking."""

from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path

import numpy as np

from .batch_engine import compile_batch, price_batch_from_yields, solve_batch_ytm
from .elasticity import analyze_price_elasticity
from .models import BondSpec, DemandSpec, MarketCurve
from .pricer import price_bond


def _default_portfolio_path() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "sample_portfolio.json"


def run_evaluation(portfolio_path: Path, batch_size: int = 5000) -> dict[str, object]:
    payload = json.loads(portfolio_path.read_text(encoding="utf-8"))
    settlement_date = date.fromisoformat(payload["settlement_date"])
    curve = MarketCurve.model_validate(payload["benchmark_curve"])

    bonds: list[BondSpec] = []
    decimal_results = []
    eval_yields: list[float] = []

    print("=== 1. High-Precision Deterministic Decimal Valuation ===")
    for entry in payload["bonds"]:
        bond = BondSpec.model_validate(entry["bond"])
        bonds.append(bond)
        res = price_bond(
            bond=bond,
            settlement_date=settlement_date,
            ytm=entry.get("ytm"),
            clean_price_pct=entry.get("clean_price_pct"),
            curve=curve,
        )
        decimal_results.append(res)
        eval_yields.append(float(res.ytm))
        ytw_str = f"{res.ytw:.6f}" if res.ytw is not None else "N/A"
        print(
            f"  {res.bond_id:<24} | Clean%={res.clean_price_pct:>10.6f} | "
            f"Dirty={res.dirty_price:>11.6f} | YTM={res.ytm:.6f} | YTW={ytw_str} | "
            f"ModDur={res.modified_duration:.4f} | Z-spd={res.z_spread_bps} bps"
        )

    print("\n=== 2. Decimal vs. Vectorized NumPy Parity Verification ===")
    compiled_small = compile_batch(bonds, settlement_date)
    vec_small = price_batch_from_yields(compiled_small, eval_yields)
    max_rel_err = 0.0
    for i, dec_res in enumerate(decimal_results):
        rel_err = abs(float(dec_res.dirty_price) - float(vec_small.dirty_prices[i])) / float(dec_res.dirty_price)
        max_rel_err = max(max_rel_err, rel_err)
    print(f"  Max relative dirty-price discrepancy (Decimal50 vs float64 SIMD): {max_rel_err:.3e}")
    assert max_rel_err < 1e-8, f"Parity check failed: {max_rel_err}"

    print("\n=== 3. Price Elasticity of Demand & Clearing Analysis ===")
    bond_map = {b.bond_id: b for b in bonds}
    for sc in payload.get("elasticity_scenarios", []):
        b = bond_map[sc["bond_id"]]
        d_spec = DemandSpec.model_validate(sc["demand_spec"])
        el = analyze_price_elasticity(
            bond=b,
            settlement_date=settlement_date,
            demand_spec=d_spec,
            eval_ytm=sc.get("eval_ytm"),
        )
        print(
            f"  {el.bond_id:<24} | E_P={el.price_elasticity:>8.4f} ({el.regime}) | "
            f"E_y={el.yield_elasticity:>7.4f} | ClearPx%={el.clearing_clean_price:>8.4f} "
            f"(YTM={el.clearing_ytm:.6f}) | Bid/Cover={el.bid_to_cover:.2f}x"
        )

    print(f"\n=== 4. High-Throughput Batch Benchmark (N={batch_size} heterogeneous bonds) ===")
    repeats = (batch_size + len(bonds) - 1) // len(bonds)
    large_bonds: list[BondSpec] = []
    large_yields = np.empty(batch_size, dtype=np.float64)
    for idx in range(batch_size):
        src_idx = idx % len(bonds)
        base = bonds[src_idx]
        large_bonds.append(base.model_copy(update={"bond_id": f"{base.bond_id}-{idx}"}))
        large_yields[idx] = eval_yields[src_idx] + ((idx % 17) - 8) * 0.0005

    t0 = time.perf_counter()
    compiled_large = compile_batch(large_bonds, settlement_date)
    t_compile = time.perf_counter() - t0

    # Warm run + timed latency distribution across 20 shock ticks
    _ = price_batch_from_yields(compiled_large, large_yields)
    tick_latencies_ms: list[float] = []
    for k in range(20):
        shifted = large_yields + (k - 10) * 0.0001
        ts = time.perf_counter()
        priced = price_batch_from_yields(compiled_large, shifted)
        tick_latencies_ms.append((time.perf_counter() - ts) * 1000.0)

    t_ytm0 = time.perf_counter()
    solved = solve_batch_ytm(compiled_large, dirty_prices=priced.dirty_prices)
    t_ytm_ms = (time.perf_counter() - t_ytm0) * 1000.0
    max_ytm_roundtrip_err = float(np.max(np.abs(solved.ytms - (large_yields + 9 * 0.0001))))

    p50 = float(np.percentile(tick_latencies_ms, 50))
    p95 = float(np.percentile(tick_latencies_ms, 95))
    p99 = float(np.percentile(tick_latencies_ms, 99))
    throughput_price = batch_size / (p50 / 1000.0)
    throughput_ytm = batch_size / (t_ytm_ms / 1000.0)

    print(f"  Schedule compilation ({batch_size} bonds): {t_compile * 1000:.2f} ms")
    print(f"  Vectorized price+risk p50 / p95 / p99: {p50:.2f} ms / {p95:.2f} ms / {p99:.2f} ms")
    print(f"  Vectorized pricing throughput: {throughput_price:,.0f} bonds/sec")
    print(f"  Vectorized YTM solve ({batch_size} bonds): {t_ytm_ms:.2f} ms ({throughput_ytm:,.0f} solves/sec)")
    print(f"  Batch YTM round-trip max error: {max_ytm_roundtrip_err:.3e}")

    assert max_ytm_roundtrip_err < 1e-9, f"Batch YTM round-trip error exceeded tolerance: {max_ytm_roundtrip_err}"

    return {
        "max_decimal_simd_rel_err": max_rel_err,
        "compile_ms": t_compile * 1000.0,
        "price_p50_ms": p50,
        "price_p95_ms": p95,
        "price_p99_ms": p99,
        "throughput_bonds_per_sec": throughput_price,
        "ytm_solve_ms": t_ytm_ms,
        "ytm_throughput_per_sec": throughput_ytm,
        "max_ytm_roundtrip_err": max_ytm_roundtrip_err,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Yubi Bond Pricing Engine end-to-end evaluation.")
    parser.add_argument("--portfolio", type=Path, default=_default_portfolio_path())
    parser.add_argument("--batch-size", type=int, default=5000)
    args = parser.parse_args()
    run_evaluation(args.portfolio, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
