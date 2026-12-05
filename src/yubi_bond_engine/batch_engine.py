"""High-throughput vectorized NumPy batch bond pricing and YTM solver."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional, Sequence

import numpy as np

from .conventions import Compounding
from .models import BondSpec
from .pricer import (
    _cashflow_times_years,
    _effective_compounding_freq,
    compute_accrued_interest,
)
from .schedule import generate_cash_flows


@dataclass(frozen=True)
class CompiledBondBatch:
    """Contiguous C-ordered matrices for vectorized SIMD bond pricing and risk."""

    bond_ids: tuple[str, ...]
    settlement_date: date
    face_values: np.ndarray        # (N,)
    accrued: np.ndarray            # (N,)
    freqs: np.ndarray              # (N,) 0.0 => continuous, else m
    coupon_rates: np.ndarray       # (N,)
    amounts: np.ndarray            # (N, M)
    times: np.ndarray              # (N, M)
    mask: np.ndarray               # (N, M) 1.0 active, 0.0 padded
    flow_counts: np.ndarray        # (N,)

    @property
    def size(self) -> int:
        return len(self.bond_ids)


@dataclass(frozen=True)
class BatchValuationResult:
    bond_ids: tuple[str, ...]
    clean_prices: np.ndarray
    dirty_prices: np.ndarray
    accrued_interests: np.ndarray
    ytms: np.ndarray
    macaulay_durations: np.ndarray
    modified_durations: np.ndarray
    dv01s: np.ndarray
    convexities: np.ndarray


def compile_batch(
    bonds: Sequence[BondSpec],
    settlement_date: date,
    compounding: Compounding = Compounding.PERIODIC,
) -> CompiledBondBatch:
    """Compile heterogeneous BondSpecs into padded contiguous float64 matrices."""
    n = len(bonds)
    if n == 0:
        raise ValueError("Cannot compile an empty bond batch")

    per_bond_items: list[list[tuple[float, float]]] = []
    accrued_list = np.empty(n, dtype=np.float64)
    face_list = np.empty(n, dtype=np.float64)
    freq_list = np.empty(n, dtype=np.float64)
    coupon_list = np.empty(n, dtype=np.float64)
    flow_counts = np.empty(n, dtype=np.int64)
    ids: list[str] = []

    max_m = 1
    for i, bond in enumerate(bonds):
        if settlement_date >= bond.maturity_date:
            raise ValueError(f"Bond {bond.bond_id}: settlement_date >= maturity_date")
        flows = generate_cash_flows(bond, settlement_date=settlement_date)
        acc = compute_accrued_interest(bond, settlement_date, flows=flows)
        time_map = _cashflow_times_years(bond, settlement_date, flows)
        items: list[tuple[float, float]] = []
        for cf in flows:
            if cf.payment_date <= settlement_date:
                continue
            amt = float(cf.principal_amount + (0 if cf.is_ex_dividend else cf.coupon_amount))
            t = float(time_map[cf.period_index])
            items.append((t, amt))
        per_bond_items.append(items)
        max_m = max(max_m, len(items))
        ids.append(bond.bond_id)
        accrued_list[i] = float(acc)
        face_list[i] = float(bond.face_value)
        eff_freq = _effective_compounding_freq(bond, compounding)
        freq_list[i] = 0.0 if eff_freq is None else float(eff_freq)
        coupon_list[i] = float(bond.coupon_rate)
        flow_counts[i] = len(items)

    amounts = np.zeros((n, max_m), dtype=np.float64, order="C")
    times = np.zeros((n, max_m), dtype=np.float64, order="C")
    mask = np.zeros((n, max_m), dtype=np.float64, order="C")

    for i, items in enumerate(per_bond_items):
        for j, (t, amt) in enumerate(items):
            times[i, j] = t
            amounts[i, j] = amt
            mask[i, j] = 1.0

    return CompiledBondBatch(
        bond_ids=tuple(ids),
        settlement_date=settlement_date,
        face_values=face_list,
        accrued=accrued_list,
        freqs=freq_list,
        coupon_rates=coupon_list,
        amounts=amounts,
        times=times,
        mask=mask,
        flow_counts=flow_counts,
    )


def _vectorized_pv_and_derivs(
    batch: CompiledBondBatch,
    yields: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (dirty, dP/dy, d2P/dy2, weighted_t) vectorized over (N, M)."""
    y = yields[:, None]                  # (N, 1)
    m = batch.freqs[:, None]             # (N, 1)
    t = batch.times                      # (N, M)
    amt = batch.amounts                  # (N, M)
    mask = batch.mask                    # (N, M)

    is_cont = m == 0.0
    safe_m = np.where(is_cont, 1.0, m)
    base = np.where(is_cont, 1.0, 1.0 + y / safe_m)

    # Compute discount factors cleanly for both continuous and periodic rows
    df_disc = np.power(np.maximum(base, 1e-12), -safe_m * t)
    df_cont = np.exp(-y * t)
    df = np.where(is_cont, df_cont, df_disc) * mask

    d1_disc = -t * df / np.maximum(base, 1e-12)
    d1_cont = -t * df
    d1 = np.where(is_cont, d1_cont, d1_disc)

    d2_disc = t * (t + 1.0 / safe_m) * df / np.maximum(base * base, 1e-18)
    d2_cont = (t * t) * df
    d2 = np.where(is_cont, d2_cont, d2_disc)

    pv = amt * df
    dirty = np.sum(pv, axis=1)
    dp = np.sum(amt * d1, axis=1)
    d2p = np.sum(amt * d2, axis=1)
    weighted_t = np.sum(t * pv, axis=1)
    return dirty, dp, d2p, weighted_t


def price_batch_from_yields(
    batch: CompiledBondBatch,
    yields: np.ndarray | Sequence[float],
) -> BatchValuationResult:
    """Vectorized bond pricing and analytical risk metrics for N bonds given yields."""
    y_arr = np.asarray(yields, dtype=np.float64)
    if y_arr.shape != (batch.size,):
        raise ValueError(f"Expected yields shape ({batch.size},), got {y_arr.shape}")

    dirty, dp, d2p, weighted_t = _vectorized_pv_and_derivs(batch, y_arr)
    clean = dirty - batch.accrued
    mac_dur = np.where(dirty > 0.0, weighted_t / dirty, 0.0)
    is_cont = batch.freqs == 0.0
    mod_dur = np.where(is_cont, mac_dur, mac_dur / (1.0 + y_arr / np.where(is_cont, 1.0, batch.freqs)))
    dv01 = -dp * 1e-4
    convexity = np.where(dirty > 0.0, d2p / dirty, 0.0)

    return BatchValuationResult(
        bond_ids=batch.bond_ids,
        clean_prices=clean,
        dirty_prices=dirty,
        accrued_interests=batch.accrued.copy(),
        ytms=y_arr.copy(),
        macaulay_durations=mac_dur,
        modified_durations=mod_dur,
        dv01s=dv01,
        convexities=convexity,
    )


def solve_batch_ytm(
    batch: CompiledBondBatch,
    clean_prices_pct: Optional[np.ndarray | Sequence[float]] = None,
    dirty_prices: Optional[np.ndarray | Sequence[float]] = None,
    tol: float = 1e-12,
    max_iter: int = 50,
) -> BatchValuationResult:
    """Vectorized safeguarded Newton-Raphson + masked bisection YTM solver."""
    if clean_prices_pct is not None:
        clean_arr = (np.asarray(clean_prices_pct, dtype=np.float64) / 100.0) * batch.face_values
        target_dirty = clean_arr + batch.accrued
    elif dirty_prices is not None:
        target_dirty = np.asarray(dirty_prices, dtype=np.float64)
    else:
        raise ValueError("Provide either clean_prices_pct or dirty_prices")

    if target_dirty.shape != (batch.size,):
        raise ValueError(f"Expected prices shape ({batch.size},), got {target_dirty.shape}")
    if np.any(target_dirty <= 0.0):
        raise ValueError("All target dirty prices must be strictly positive")

    is_cont = batch.freqs == 0.0
    lo = np.where(is_cont, -0.95, -batch.freqs + 1e-3)
    hi = np.full(batch.size, 5.0, dtype=np.float64)
    y = np.clip(np.where(batch.coupon_rates > 0.0, batch.coupon_rates, 0.06), lo + 1e-4, hi - 1e-4)

    for _ in range(max_iter):
        dirty, dp, _, _ = _vectorized_pv_and_derivs(batch, y)
        diff = dirty - target_dirty
        if np.max(np.abs(diff)) <= tol:
            break

        lo = np.where(diff > 0.0, np.maximum(lo, y), lo)
        hi = np.where(diff < 0.0, np.minimum(hi, y), hi)

        newton = np.where(np.abs(dp) > 1e-18, y - diff / dp, 0.5 * (lo + hi))
        in_bracket = (newton > lo) & (newton < hi)
        y = np.where(in_bracket, newton, 0.5 * (lo + hi))

    return price_batch_from_yields(batch, y)
