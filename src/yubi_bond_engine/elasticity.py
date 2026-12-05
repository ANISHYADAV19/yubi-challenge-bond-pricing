"""Price elasticity of demand, yield sensitivity, and institutional bookbuilding clearing."""

from __future__ import annotations

import math
from datetime import date
from typing import Optional

import numpy as np

from .conventions import Compounding
from .models import (
    BondSpec,
    DemandModelType,
    DemandSpec,
    ElasticityResult,
)
from .pricer import price_bond


def _classify_regime(elasticity: float, demand: float) -> str:
    if demand <= 1e-12:
        return "ZERO_DEMAND"
    abs_e = abs(elasticity)
    if abs(abs_e - 1.0) <= 1e-3:
        return "UNIT_ELASTIC"
    if abs_e > 1.0:
        return "ELASTIC"
    return "INELASTIC"


class DemandCurveEvaluator:
    """Unified demand evaluator Q(P) and derivative dQ/dP across parametric and order-book models."""

    def __init__(
        self,
        spec: DemandSpec,
        bond: Optional[BondSpec] = None,
        settlement_date: Optional[date] = None,
        compounding: Compounding = Compounding.PERIODIC,
    ) -> None:
        self.spec = spec
        self._book_prices: Optional[np.ndarray] = None
        self._book_cum_qty: Optional[np.ndarray] = None

        if spec.model_type == DemandModelType.EMPIRICAL_BOOK:
            if not spec.bids:
                raise ValueError("EMPIRICAL_BOOK requires at least one bid")
            pairs: list[tuple[float, float]] = []
            for bid in spec.bids:
                if bid.limit_price is not None:
                    p = float(bid.limit_price)
                else:
                    if bond is None or settlement_date is None:
                        raise ValueError("bond and settlement_date required to convert limit_yield bids to price")
                    val = price_bond(
                        bond,
                        settlement_date,
                        ytm=bid.limit_yield,
                        compounding=compounding,
                    )
                    p = float(val.clean_price_pct)
                pairs.append((p, float(bid.quantity)))

            # Aggregate identical price ticks and sort descending by limit price
            by_price: dict[float, float] = {}
            for p, q in pairs:
                key = round(p, 8)
                by_price[key] = by_price.get(key, 0.0) + q

            sorted_desc = sorted(by_price.items(), key=lambda kv: kv[0], reverse=True)
            prices_asc: list[float] = []
            cum_qty_at_price: list[float] = []
            running = 0.0
            for p, q in sorted_desc:
                running += q
                prices_asc.append(p)
                cum_qty_at_price.append(running)

            # Reverse to ascending price order (cumulative demand is non-increasing in price)
            prices_asc.reverse()
            cum_qty_at_price.reverse()
            self._book_prices = np.array(prices_asc, dtype=np.float64)
            self._book_cum_qty = np.array(cum_qty_at_price, dtype=np.float64)

    def demand(self, price_pct: float) -> float:
        p = max(price_pct, 1e-9)
        m = self.spec.model_type

        if m == DemandModelType.ISOELASTIC:
            scale = self.spec.scale if self.spec.scale is not None else 1e6
            eps = self.spec.elasticity if self.spec.elasticity is not None else -1.5
            return float(scale * (p ** eps))

        if m == DemandModelType.LINEAR:
            a = self.spec.intercept if self.spec.intercept is not None else 1000.0
            b = self.spec.slope if self.spec.slope is not None else 5.0
            return max(0.0, a - b * p)

        if m == DemandModelType.LOGISTIC:
            qmax = self.spec.max_demand if self.spec.max_demand is not None else 1000.0
            beta = self.spec.beta if self.spec.beta is not None else 0.5
            exponent = self.spec.alpha + beta * (p - self.spec.reference_price)
            exponent = max(-60.0, min(60.0, exponent))
            return qmax / (1.0 + math.exp(exponent))

        if m == DemandModelType.EMPIRICAL_BOOK:
            assert self._book_prices is not None and self._book_cum_qty is not None
            if p > self._book_prices[-1]:
                return 0.0
            if p <= self._book_prices[0]:
                return float(self._book_cum_qty[0])
            return float(np.interp(p, self._book_prices, self._book_cum_qty))

        raise ValueError(f"Unsupported DemandModelType: {m}")

    def dQ_dP(self, price_pct: float) -> float:
        p = max(price_pct, 1e-9)
        m = self.spec.model_type

        if m == DemandModelType.ISOELASTIC:
            scale = self.spec.scale if self.spec.scale is not None else 1e6
            eps = self.spec.elasticity if self.spec.elasticity is not None else -1.5
            return float(scale * eps * (p ** (eps - 1.0)))

        if m == DemandModelType.LINEAR:
            a = self.spec.intercept if self.spec.intercept is not None else 1000.0
            b = self.spec.slope if self.spec.slope is not None else 5.0
            return -b if (a - b * p) > 0.0 else 0.0

        if m == DemandModelType.LOGISTIC:
            qmax = self.spec.max_demand if self.spec.max_demand is not None else 1000.0
            beta = self.spec.beta if self.spec.beta is not None else 0.5
            q = self.demand(p)
            return -beta * q * (1.0 - q / qmax)

        if m == DemandModelType.EMPIRICAL_BOOK:
            assert self._book_prices is not None and self._book_cum_qty is not None
            if len(self._book_prices) < 2 or p > self._book_prices[-1] or p < self._book_prices[0]:
                return 0.0
            idx = int(np.searchsorted(self._book_prices, p, side="right") - 1)
            idx = max(0, min(idx, len(self._book_prices) - 2))
            dp = self._book_prices[idx + 1] - self._book_prices[idx]
            dq = self._book_cum_qty[idx + 1] - self._book_cum_qty[idx]
            return float(dq / dp) if dp > 1e-12 else 0.0

        raise ValueError(f"Unsupported DemandModelType: {m}")

    def price_elasticity(self, price_pct: float) -> float:
        q = self.demand(price_pct)
        if q <= 1e-12:
            return 0.0
        return (self.dQ_dP(price_pct) * price_pct) / q

    def find_clearing_price(self, target_supply: float, p_lo: float = 1.0, p_hi: float = 200.0) -> float:
        """Find highest clean price (%) where cumulative demand Q(P) >= target_supply."""
        if self.spec.model_type == DemandModelType.EMPIRICAL_BOOK:
            assert self._book_prices is not None and self._book_cum_qty is not None
            if self._book_cum_qty[0] < target_supply:
                return float(self._book_prices[0])
            if self._book_cum_qty[-1] >= target_supply:
                return float(self._book_prices[-1])
            # Interpolate along non-increasing curve
            for i in range(len(self._book_prices) - 1):
                q_hi = self._book_cum_qty[i]
                q_lo = self._book_cum_qty[i + 1]
                if q_hi >= target_supply >= q_lo:
                    if abs(q_hi - q_lo) <= 1e-12:
                        return float(self._book_prices[i])
                    frac = (q_hi - target_supply) / (q_hi - q_lo)
                    return float(self._book_prices[i] + frac * (self._book_prices[i + 1] - self._book_prices[i]))
            return float(self._book_prices[0])

        if self.demand(p_lo) < target_supply:
            return p_lo
        if self.demand(p_hi) >= target_supply:
            return p_hi

        lo, hi = p_lo, p_hi
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if self.demand(mid) >= target_supply:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)


def analyze_price_elasticity(
    bond: BondSpec,
    settlement_date: date,
    demand_spec: DemandSpec,
    eval_ytm: Optional[float] = None,
    eval_clean_price_pct: Optional[float] = None,
    compounding: Compounding = Compounding.PERIODIC,
) -> ElasticityResult:
    """Jointly evaluate bond pricing, microeconomic elasticity, and optimal clearing."""
    if eval_ytm is None and eval_clean_price_pct is None:
        eval_clean_price_pct = demand_spec.reference_price

    val = price_bond(
        bond,
        settlement_date,
        ytm=eval_ytm,
        clean_price_pct=eval_clean_price_pct if eval_ytm is None else None,
        compounding=compounding,
    )
    p_eval = float(val.clean_price_pct)
    dirty_eval = float(val.dirty_price)
    y_eval = float(val.ytm)
    mod_dur = float(val.modified_duration)

    evaluator = DemandCurveEvaluator(
        demand_spec,
        bond=bond,
        settlement_date=settlement_date,
        compounding=compounding,
    )
    q_eval = evaluator.demand(p_eval)
    dq_dp = evaluator.dQ_dP(p_eval)
    p_elast = evaluator.price_elasticity(p_eval)

    # Analytical coupling: E_y = (dQ/dy)*(y/Q) = -E_P * y * D_mod * (P_dirty / P_clean)
    dirty_to_clean = (float(val.dirty_price_pct) / p_eval) if p_eval > 1e-12 else 1.0
    y_elast = -p_elast * y_eval * mod_dur * dirty_to_clean

    # Demand change per +1 bp yield shift: dQ/dy * 1e-4 = dQ/dP * (dP_pct/dy) * 1e-4
    # Since dP_dirty/dy = -D_mod * P_dirty, scaling by 100/face gives clean_price_pct shift
    dP_pct_dy = -mod_dur * float(val.dirty_price_pct)
    demand_dv01 = dq_dp * dP_pct_dy * 1e-4

    # Clearing price for target supply
    if evaluator._book_prices is not None:
        p_grid_lo = float(evaluator._book_prices[0])
        p_grid_hi = float(evaluator._book_prices[-1])
    else:
        p_grid_lo = max(10.0, 0.5 * p_eval)
        p_grid_hi = min(200.0, 1.5 * p_eval)

    clearing_p = evaluator.find_clearing_price(demand_spec.target_supply, p_lo=p_grid_lo, p_hi=p_grid_hi)
    clearing_q = evaluator.demand(clearing_p)
    allocated = min(clearing_q, demand_spec.target_supply)
    clearing_val = price_bond(bond, settlement_date, clean_price_pct=clearing_p, compounding=compounding)

    # Proceeds-maximizing price under supply cap: max_P (P / 100 * face) * min(Q(P), target_supply)
    grid = np.linspace(p_grid_lo, p_grid_hi, 500, dtype=np.float64)
    face = float(bond.face_value)
    best_p = clearing_p
    best_proceeds = -1.0
    for pg in grid:
        qg = min(evaluator.demand(float(pg)), demand_spec.target_supply)
        proceeds = (float(pg) / 100.0) * face * qg
        if proceeds > best_proceeds:
            best_proceeds = proceeds
            best_p = float(pg)

    opt_val = price_bond(bond, settlement_date, clean_price_pct=best_p, compounding=compounding)

    return ElasticityResult(
        bond_id=bond.bond_id,
        eval_clean_price=round(p_eval, 6),
        eval_dirty_price=round(dirty_eval, 6),
        eval_ytm=round(y_eval, 8),
        modified_duration=round(mod_dur, 6),
        demand_at_eval=round(q_eval, 4),
        price_elasticity=round(p_elast, 6),
        yield_elasticity=round(y_elast, 6),
        demand_dv01=round(demand_dv01, 6),
        clearing_clean_price=round(clearing_p, 6),
        clearing_ytm=round(float(clearing_val.ytm), 8),
        clearing_demand=round(clearing_q, 4),
        allocated_quantity=round(allocated, 4),
        bid_to_cover=round(q_eval / demand_spec.target_supply, 6),
        proceeds_optimal_price=round(best_p, 6),
        proceeds_optimal_ytm=round(float(opt_val.ytm), 8),
        max_issuer_proceeds=round(best_proceeds, 4),
        regime=_classify_regime(p_elast, q_eval),  # type: ignore[arg-type]
    )
