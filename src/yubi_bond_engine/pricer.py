"""High-precision deterministic Decimal bond pricing, risk metrics, YTM/YTW, and spread solvers."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Optional

from .conventions import Compounding, DayCountConvention, Frequency, year_fraction
from .decimal_math import (
    BASIS_POINT,
    HUNDRED,
    ONE,
    TWO,
    ZERO,
    d_exp,
    d_pow,
    high_precision,
    round_money,
    to_decimal,
)
from .market_data import YieldCurveEvaluator
from .models import BondSpec, CashFlow, MarketCurve, ValuationResult
from .schedule import generate_cash_flows


def _effective_compounding_freq(bond: BondSpec, compounding: Compounding) -> Optional[int]:
    if compounding == Compounding.CONTINUOUS:
        return None
    if compounding == Compounding.PERIODIC:
        return bond.frequency.periods_per_year or 2
    return {
        Compounding.ANNUAL: 1,
        Compounding.SEMI_ANNUAL: 2,
        Compounding.QUARTERLY: 4,
        Compounding.MONTHLY: 12,
    }[compounding]


def _discount_factor_and_derivs(
    y: Decimal,
    t: Decimal,
    freq: Optional[int],
) -> tuple[Decimal, Decimal, Decimal]:
    """Return (DF, dDF/dy, d2DF/dy2) in 50-digit Decimal arithmetic."""
    with high_precision():
        if t <= ZERO:
            return ONE, ZERO, ZERO
        if freq is None:
            df = d_exp(-y * t)
            d1 = -t * df
            d2 = (t * t) * df
            return df, d1, d2

        m = Decimal(freq)
        base = ONE + y / m
        if base <= ZERO:
            raise ValueError(f"Invalid yield {y} for compounding frequency {freq}: 1 + y/m <= 0")
        mt = m * t
        df = d_pow(base, -mt)
        d1 = -t * df / base
        d2 = t * (t + ONE / m) * df / (base * base)
        return df, d1, d2


def compute_accrued_interest(
    bond: BondSpec,
    settlement_date: date,
    flows: Optional[list[CashFlow]] = None,
) -> Decimal:
    """Compute exact accrued interest (supporting cum-dividend and ex-dividend conventions)."""
    if bond.frequency == Frequency.ZERO:
        return ZERO

    all_flows = flows if flows is not None else generate_cash_flows(bond, settlement_date=settlement_date)
    with high_precision():
        for cf in all_flows:
            if cf.accrual_start <= settlement_date < cf.payment_date:
                # If settlement lies between accrual_end and payment_date (due to holiday roll),
                # cap accrual at accrual_end.
                eff_settle = min(settlement_date, cf.accrual_end)
                if cf.is_ex_dividend:
                    rem_alpha = year_fraction(
                        eff_settle,
                        cf.accrual_end,
                        bond.day_count,
                        frequency=bond.frequency,
                        ref_start=cf.accrual_start,
                        ref_end=cf.accrual_end,
                        maturity_date=bond.maturity_date,
                        is_front_stub=(cf.period_index == 1 and cf.is_stub),
                        preserve_eom=bond.end_of_month,
                    )
                    return -(cf.notional_start * cf.coupon_rate * rem_alpha)

                accrued_alpha = year_fraction(
                    cf.accrual_start,
                    eff_settle,
                    bond.day_count,
                    frequency=bond.frequency,
                    ref_start=cf.accrual_start,
                    ref_end=cf.accrual_end,
                    maturity_date=bond.maturity_date,
                    is_front_stub=(cf.period_index == 1 and cf.is_stub),
                    preserve_eom=bond.end_of_month,
                )
                return cf.notional_start * cf.coupon_rate * accrued_alpha
    return ZERO


def _cashflow_times_years(
    bond: BondSpec,
    settlement_date: date,
    all_flows: list[CashFlow],
) -> dict[int, Decimal]:
    """Deterministic time-to-cashflow (years) from settlement_date per period_index.

    For ACT/ACT_ICMA and 30/360 conventions, accumulates schedule-consistent period
    fractions so par bonds on coupon dates price at exact par (100.000000).
    """
    times: dict[int, Decimal] = {}
    with high_precision():
        if bond.day_count in (
            DayCountConvention.ACT_ACT_ICMA,
            DayCountConvention.THIRTY_360_US,
            DayCountConvention.THIRTY_E_360,
            DayCountConvention.THIRTY_E_360_ISDA,
        ) and bond.frequency != Frequency.ZERO:
            cum_t = ZERO
            first_seen = False
            for cf in all_flows:
                if cf.payment_date <= settlement_date:
                    continue
                if not first_seen:
                    first_seen = True
                    eff_settle = min(settlement_date, cf.accrual_end)
                    if eff_settle <= cf.accrual_start:
                        # Settlement before this period started: full period plus gap from settlement
                        gap = year_fraction(
                            settlement_date,
                            cf.accrual_start,
                            bond.day_count,
                            frequency=bond.frequency,
                            ref_start=cf.accrual_start,
                            ref_end=cf.accrual_end,
                            maturity_date=bond.maturity_date,
                            preserve_eom=bond.end_of_month,
                        )
                        cum_t += gap + cf.year_fraction
                    else:
                        rem = year_fraction(
                            eff_settle,
                            cf.accrual_end,
                            bond.day_count,
                            frequency=bond.frequency,
                            ref_start=cf.accrual_start,
                            ref_end=cf.accrual_end,
                            maturity_date=bond.maturity_date,
                            is_front_stub=(cf.period_index == 1 and cf.is_stub),
                            preserve_eom=bond.end_of_month,
                        )
                        cum_t += rem
                else:
                    cum_t += cf.year_fraction
                times[cf.period_index] = cum_t
            return times

        for cf in all_flows:
            if cf.payment_date <= settlement_date:
                continue
            times[cf.period_index] = year_fraction(
                settlement_date,
                cf.payment_date,
                bond.day_count,
                frequency=bond.frequency,
                ref_start=cf.accrual_start,
                ref_end=cf.accrual_end,
                maturity_date=bond.maturity_date,
                preserve_eom=bond.end_of_month,
            )
    return times


def _remaining_flows_with_times(
    bond: BondSpec,
    settlement_date: date,
    all_flows: list[CashFlow],
    cutoff_date: Optional[date] = None,
    redemption_override_pct: Optional[Decimal] = None,
) -> list[tuple[Decimal, Decimal]]:
    """Return [(t_years, amount)] for remaining cash flows after settlement_date."""
    items: list[tuple[Decimal, Decimal]] = []
    time_map = _cashflow_times_years(bond, settlement_date, all_flows)
    with high_precision():
        for cf in all_flows:
            if cf.payment_date <= settlement_date:
                continue
            if cutoff_date is not None and cf.payment_date > cutoff_date:
                break

            amt = ZERO
            if not cf.is_ex_dividend:
                amt += cf.coupon_amount

            if cutoff_date is not None and cf.payment_date == cutoff_date and redemption_override_pct is not None:
                amt += cf.notional_start * (redemption_override_pct / HUNDRED)
            else:
                amt += cf.principal_amount

            items.append((time_map[cf.period_index], amt))

        if cutoff_date is not None and redemption_override_pct is not None:
            # Handle exercise date falling between scheduled coupon dates
            has_exact = any(cf.payment_date == cutoff_date for cf in all_flows if cf.payment_date > settlement_date)
            if not has_exact and cutoff_date > settlement_date:
                # Find active notional at cutoff_date
                active_notional = bond.face_value
                for cf in all_flows:
                    if cf.accrual_start <= cutoff_date <= cf.payment_date:
                        active_notional = cf.notional_start
                        break
                t_call = year_fraction(settlement_date, cutoff_date, DayCountConvention.ACT_ACT_ISDA)
                call_accrued = compute_accrued_interest(bond, cutoff_date, flows=all_flows)
                items.append((t_call, active_notional * (redemption_override_pct / HUNDRED) + call_accrued))
    return items


def _price_and_risk_from_items(
    items: list[tuple[Decimal, Decimal]],
    y: Decimal,
    freq: Optional[int],
) -> tuple[Decimal, Decimal, Decimal, Decimal, Decimal]:
    """Return (dirty_price, dP/dy, d2P/dy2, macaulay_dur, modified_dur)."""
    with high_precision():
        dirty = ZERO
        d1_sum = ZERO
        d2_sum = ZERO
        weighted_t = ZERO

        for t, amt in items:
            df, d1, d2 = _discount_factor_and_derivs(y, t, freq)
            pv = amt * df
            dirty += pv
            weighted_t += t * pv
            d1_sum += amt * d1
            d2_sum += amt * d2

        if dirty == ZERO:
            return ZERO, ZERO, ZERO, ZERO, ZERO

        mac_dur = weighted_t / dirty
        if freq is None:
            mod_dur = mac_dur
        else:
            mod_dur = mac_dur / (ONE + y / Decimal(freq))
        return dirty, d1_sum, d2_sum, mac_dur, mod_dur


def solve_ytm_from_items(
    items: list[tuple[Decimal, Decimal]],
    target_dirty_price: Decimal,
    freq: Optional[int],
    initial_guess: Decimal = Decimal("0.06"),
    tol: Decimal = Decimal("1e-14"),
    max_iter: int = 80,
) -> Decimal:
    """Safeguarded Newton-Raphson + bisection solver guaranteed to converge in bracket."""
    if not items:
        raise ValueError("Cannot solve YTM without remaining cash flows")
    if target_dirty_price <= ZERO:
        raise ValueError("target_dirty_price must be strictly positive")

    with high_precision():
        lo = Decimal("-0.95") if freq is None else (Decimal(-freq) + Decimal("0.001"))
        hi = Decimal("5.00")

        def f(rate: Decimal) -> tuple[Decimal, Decimal]:
            p, dp, _, _, _ = _price_and_risk_from_items(items, rate, freq)
            return p - target_dirty_price, dp

        f_lo, _ = f(lo)
        f_hi, _ = f(hi)
        # Expand upper bracket if yields are extraordinarily high
        while f_hi > ZERO and hi < Decimal("100"):
            hi *= TWO
            f_hi, _ = f(hi)

        if f_lo * f_hi > ZERO:
            raise ValueError(f"Yield root not bracketed for target dirty price {target_dirty_price}")

        y = min(max(initial_guess, lo + Decimal("1e-6")), hi - Decimal("1e-6"))
        for _ in range(max_iter):
            val, deriv = f(y)
            if abs(val) <= tol:
                return y

            if val > ZERO:
                lo = max(lo, y)
            else:
                hi = min(hi, y)

            candidate = y - val / deriv if deriv != ZERO else (lo + hi) / TWO
            if not (lo < candidate < hi):
                candidate = (lo + hi) / TWO

            if abs(candidate - y) <= tol:
                return candidate
            y = candidate

        return (lo + hi) / TWO


def solve_z_spread(
    items: list[tuple[Decimal, Decimal]],
    target_dirty_price: Decimal,
    curve: YieldCurveEvaluator,
    tol: Decimal = Decimal("1e-13"),
) -> Decimal:
    """Solve constant continuous Z-spread (decimal) over curve zero rates."""
    with high_precision():
        lo = Decimal("-0.50")
        hi = Decimal("2.00")

        def pv_and_deriv(z: Decimal) -> tuple[Decimal, Decimal]:
            pv = ZERO
            dpv = ZERO
            for t, amt in items:
                df = curve.discount_factor_decimal(t, spread=z)
                contrib = amt * df
                pv += contrib
                dpv -= t * contrib
            return pv - target_dirty_price, dpv

        z = ZERO
        for _ in range(80):
            val, deriv = pv_and_deriv(z)
            if abs(val) <= tol:
                return z
            if val > ZERO:
                lo = max(lo, z)
            else:
                hi = min(hi, z)
            cand = z - val / deriv if deriv != ZERO else (lo + hi) / TWO
            if not (lo < cand < hi):
                cand = (lo + hi) / TWO
            if abs(cand - z) <= tol:
                return cand
            z = cand
        return (lo + hi) / TWO


def price_bond(
    bond: BondSpec,
    settlement_date: date,
    ytm: Optional[Decimal | float | str] = None,
    clean_price_pct: Optional[Decimal | float | str] = None,
    dirty_price: Optional[Decimal | float | str] = None,
    curve: Optional[MarketCurve] = None,
    z_spread_bps: Decimal | float | str = ZERO,
    compounding: Compounding = Compounding.PERIODIC,
    round_output: int = 8,
) -> ValuationResult:
    """Price a bond deterministically from YTM, Clean/Dirty price, or a MarketCurve + Z-spread."""
    if settlement_date >= bond.maturity_date:
        raise ValueError("settlement_date must be strictly before maturity_date")

    all_flows = generate_cash_flows(bond, settlement_date=settlement_date)
    items = _remaining_flows_with_times(bond, settlement_date, all_flows)
    accrued = compute_accrued_interest(bond, settlement_date, flows=all_flows)
    freq = _effective_compounding_freq(bond, compounding)
    curve_eval = YieldCurveEvaluator(curve) if curve is not None else None

    with high_precision():
        solved_z_spread_bps: Optional[Decimal] = None

        if ytm is not None:
            y_dec = to_decimal(ytm)
            dirty, d1, d2, mac_dur, mod_dur = _price_and_risk_from_items(items, y_dec, freq)
            clean = dirty - accrued
            if curve_eval is not None:
                z_dec = solve_z_spread(items, dirty, curve_eval)
                solved_z_spread_bps = z_dec * Decimal("10000")
        elif clean_price_pct is not None:
            clean = (to_decimal(clean_price_pct) / HUNDRED) * bond.face_value
            dirty = clean + accrued
            y_dec = solve_ytm_from_items(items, dirty, freq, initial_guess=bond.coupon_rate or Decimal("0.06"))
            _, d1, d2, mac_dur, mod_dur = _price_and_risk_from_items(items, y_dec, freq)
            if curve_eval is not None:
                z_dec = solve_z_spread(items, dirty, curve_eval)
                solved_z_spread_bps = z_dec * Decimal("10000")
        elif dirty_price is not None:
            dirty = to_decimal(dirty_price)
            clean = dirty - accrued
            y_dec = solve_ytm_from_items(items, dirty, freq, initial_guess=bond.coupon_rate or Decimal("0.06"))
            _, d1, d2, mac_dur, mod_dur = _price_and_risk_from_items(items, y_dec, freq)
            if curve_eval is not None:
                z_dec = solve_z_spread(items, dirty, curve_eval)
                solved_z_spread_bps = z_dec * Decimal("10000")
        elif curve_eval is not None:
            z_dec = to_decimal(z_spread_bps) * BASIS_POINT
            dirty = ZERO
            for t, amt in items:
                dirty += amt * curve_eval.discount_factor_decimal(t, spread=z_dec)
            clean = dirty - accrued
            y_dec = solve_ytm_from_items(items, dirty, freq, initial_guess=bond.coupon_rate or Decimal("0.06"))
            _, d1, d2, mac_dur, mod_dur = _price_and_risk_from_items(items, y_dec, freq)
            solved_z_spread_bps = to_decimal(z_spread_bps)
        else:
            raise ValueError("Provide one of: ytm, clean_price_pct, dirty_price, or curve")

        dv01 = -d1 * BASIS_POINT
        convexity = (d2 / dirty) if dirty != ZERO else ZERO
        clean_pct = (clean / bond.face_value) * HUNDRED
        dirty_pct = (dirty / bond.face_value) * HUNDRED

        # Call / Put / Worst yields
        future_calls = [c for c in bond.call_schedule if c.exercise_date > settlement_date]
        future_puts = [p for p in bond.put_schedule if p.exercise_date > settlement_date]
        ytc: Optional[Decimal] = None
        ytp: Optional[Decimal] = None
        ytw: Optional[Decimal] = y_dec

        if future_calls:
            call_yields = []
            for c_ev in future_calls:
                c_items = _remaining_flows_with_times(
                    bond,
                    settlement_date,
                    all_flows,
                    cutoff_date=c_ev.exercise_date,
                    redemption_override_pct=c_ev.price_pct,
                )
                call_yields.append(solve_ytm_from_items(c_items, dirty, freq, initial_guess=y_dec))
            ytc = min(call_yields)
            ytw = min(y_dec, ytc)

        if future_puts:
            put_yields = []
            for p_ev in future_puts:
                p_items = _remaining_flows_with_times(
                    bond,
                    settlement_date,
                    all_flows,
                    cutoff_date=p_ev.exercise_date,
                    redemption_override_pct=p_ev.price_pct,
                )
                put_yields.append(solve_ytm_from_items(p_items, dirty, freq, initial_guess=y_dec))
            ytp = max(put_yields)
            if not future_calls:
                ytw = max(y_dec, ytp)

        g_spread_bps: Optional[Decimal] = None
        if curve_eval is not None:
            mat_t = year_fraction(settlement_date, bond.maturity_date, DayCountConvention.ACT_ACT_ISDA)
            bench_r = to_decimal(curve_eval.zero_rate(float(mat_t)))
            g_spread_bps = (y_dec - bench_r) * Decimal("10000")

        return ValuationResult(
            bond_id=bond.bond_id,
            settlement_date=settlement_date,
            clean_price=round_money(clean, round_output),
            dirty_price=round_money(dirty, round_output),
            accrued_interest=round_money(accrued, round_output),
            clean_price_pct=round_money(clean_pct, round_output),
            dirty_price_pct=round_money(dirty_pct, round_output),
            ytm=round_money(y_dec, 10),
            ytc=round_money(ytc, 10) if ytc is not None else None,
            ytp=round_money(ytp, 10) if ytp is not None else None,
            ytw=round_money(ytw, 10) if ytw is not None else None,
            macaulay_duration=round_money(mac_dur, round_output),
            modified_duration=round_money(mod_dur, round_output),
            dv01=round_money(dv01, round_output),
            convexity=round_money(convexity, round_output),
            z_spread_bps=round_money(solved_z_spread_bps, 6) if solved_z_spread_bps is not None else None,
            g_spread_bps=round_money(g_spread_bps, 6) if g_spread_bps is not None else None,
            remaining_cash_flows=len(items),
        )
