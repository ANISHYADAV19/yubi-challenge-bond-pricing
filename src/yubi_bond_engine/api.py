"""FastAPI service and embedded interactive Pricing & Elasticity Workbench UI."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .batch_engine import compile_batch, price_batch_from_yields, solve_batch_ytm
from .conventions import Compounding
from .elasticity import analyze_price_elasticity
from .market_data import bootstrap_zero_curve
from .models import (
    BondSpec,
    CashFlow,
    CurvePoint,
    DemandSpec,
    ElasticityResult,
    MarketCurve,
    ValuationResult,
)
from .pricer import price_bond
from .schedule import generate_cash_flows

app = FastAPI(
    title="Yubi High-Precision Bond Pricing & Elasticity Engine",
    version="1.0.0",
    description="Deterministic 50-digit Decimal bond pricer, vectorized NumPy batch engine, and price elasticity analyzer.",
)


class ScheduleRequest(BaseModel):
    bond: BondSpec
    settlement_date: Optional[date] = None


class PriceRequest(BaseModel):
    bond: BondSpec
    settlement_date: date
    ytm: Optional[Decimal] = None
    clean_price_pct: Optional[Decimal] = None
    dirty_price: Optional[Decimal] = None
    curve: Optional[MarketCurve] = None
    z_spread_bps: Decimal = Decimal("0")
    compounding: Compounding = Compounding.PERIODIC


class BatchItemRequest(BaseModel):
    bond: BondSpec
    ytm: Optional[float] = None
    clean_price_pct: Optional[float] = None


class BatchPriceRequest(BaseModel):
    settlement_date: date
    compounding: Compounding = Compounding.PERIODIC
    items: list[BatchItemRequest] = Field(..., min_length=1)


class BatchItemResponse(BaseModel):
    bond_id: str
    clean_price: float
    dirty_price: float
    accrued_interest: float
    ytm: float
    macaulay_duration: float
    modified_duration: float
    dv01: float
    convexity: float


class ElasticityRequest(BaseModel):
    bond: BondSpec
    settlement_date: date
    demand_spec: DemandSpec
    eval_ytm: Optional[float] = None
    eval_clean_price_pct: Optional[float] = None
    compounding: Compounding = Compounding.PERIODIC


class BootstrapRequest(BaseModel):
    par_points: list[CurvePoint] = Field(..., min_length=2)
    frequency_per_year: int = Field(default=2, ge=1, le=12)
    curve_id: str = "BOOTSTRAPPED_ZERO"


_WORKBENCH_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Yubi Bond Pricing & Elasticity Workbench</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; margin: 2rem auto; max-width: 1080px; background: #0f172a; color: #e2e8f0; }
    h1 { color: #38bdf8; margin-bottom: 0.25rem; }
    .sub { color: #94a3b8; margin-bottom: 1.5rem; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1.25rem; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 1.25rem; }
    label { display: block; font-size: 0.85rem; color: #cbd5e1; margin-top: 0.65rem; }
    input, select { width: 100%; padding: 0.5rem; margin-top: 0.25rem; border-radius: 6px; border: 1px solid #475569; background: #0f172a; color: #f8fafc; box-sizing: border-box; }
    button { margin-top: 1rem; background: #0284c7; color: white; border: none; padding: 0.65rem 1.1rem; border-radius: 6px; cursor: pointer; font-weight: 600; }
    button:hover { background: #0369a1; }
    pre { background: #020617; padding: 1rem; border-radius: 8px; overflow-x: auto; font-size: 0.85rem; border: 1px solid #1e293b; }
  </style>
</head>
<body>
  <h1>Yubi High-Precision Bond Pricing & Elasticity Workbench</h1>
  <p class="sub">Deterministic 50-digit Decimal Pricer &bull; Institutional Conventions &bull; Demand Clearing</p>
  <div class="grid">
    <div class="card">
      <h3>Bond Term Sheet & Market Input</h3>
      <label>Coupon Rate (decimal) <input id="coupon" type="number" step="0.0001" value="0.0750" /></label>
      <label>Yield to Maturity (decimal) <input id="ytm" type="number" step="0.0001" value="0.0715" /></label>
      <label>Day-Count Convention
        <select id="daycount">
          <option value="ACT/ACT_ICMA">ACT/ACT_ICMA</option>
          <option value="ACT/ACT_ISDA">ACT/ACT_ISDA</option>
          <option value="ACT/365F">ACT/365F</option>
          <option value="ACT/360">ACT/360</option>
          <option value="30/360_US">30/360_US</option>
          <option value="30E/360">30E/360</option>
        </select>
      </label>
      <label>Frequency
        <select id="freq">
          <option value="SEMI_ANNUAL">SEMI_ANNUAL</option>
          <option value="ANNUAL">ANNUAL</option>
          <option value="QUARTERLY">QUARTERLY</option>
          <option value="ZERO">ZERO</option>
        </select>
      </label>
      <label>Target Issue Supply (Cr / Units) <input id="supply" type="number" step="10" value="500" /></label>
      <button onclick="runAnalysis()">Price & Analyze Elasticity</button>
    </div>
    <div class="card">
      <h3>Valuation & Clearing Output</h3>
      <pre id="output">Click "Price & Analyze Elasticity" to run live calculation...</pre>
    </div>
  </div>
  <script>
    async function runAnalysis() {
      const coupon = document.getElementById('coupon').value;
      const ytm = parseFloat(document.getElementById('ytm').value);
      const day_count = document.getElementById('daycount').value;
      const frequency = document.getElementById('freq').value;
      const target_supply = parseFloat(document.getElementById('supply').value);
      const bond = {
        bond_id: "WORKBENCH-BOND-01",
        face_value: "100",
        coupon_rate: coupon,
        issue_date: "2024-01-15",
        maturity_date: "2032-01-15",
        frequency,
        day_count,
        business_day_convention: "MODIFIED_FOLLOWING"
      };
      const [priceRes, elastRes] = await Promise.all([
        fetch('/v1/price', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({ bond, settlement_date: "2026-07-15", ytm })
        }).then(r => r.json()),
        fetch('/v1/elasticity/analyze', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            bond,
            settlement_date: "2026-07-15",
            eval_ytm: ytm,
            demand_spec: {
              model_type: "LOGISTIC",
              reference_price: 100.0,
              target_supply,
              max_demand: 1200.0,
              alpha: -0.15,
              beta: 0.75
            }
          })
        }).then(r => r.json())
      ]);
      document.getElementById('output').textContent = JSON.stringify({ valuation: priceRes, elasticity: elastRes }, null, 2);
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def workbench() -> str:
    return _WORKBENCH_HTML


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "engine": "yubi-bond-engine", "precision": "decimal50+float64-simd"}


@app.post("/v1/schedule", response_model=list[CashFlow])
def schedule_endpoint(req: ScheduleRequest) -> list[CashFlow]:
    try:
        return generate_cash_flows(req.bond, settlement_date=req.settlement_date)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/v1/price", response_model=ValuationResult)
def price_endpoint(req: PriceRequest) -> ValuationResult:
    try:
        return price_bond(
            bond=req.bond,
            settlement_date=req.settlement_date,
            ytm=req.ytm,
            clean_price_pct=req.clean_price_pct,
            dirty_price=req.dirty_price,
            curve=req.curve,
            z_spread_bps=req.z_spread_bps,
            compounding=req.compounding,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/v1/price/batch", response_model=list[BatchItemResponse])
def batch_price_endpoint(req: BatchPriceRequest) -> list[BatchItemResponse]:
    try:
        bonds = [item.bond for item in req.items]
        batch = compile_batch(bonds, req.settlement_date, compounding=req.compounding)
        has_ytm = all(item.ytm is not None for item in req.items)
        has_clean = all(item.clean_price_pct is not None for item in req.items)
        if has_ytm:
            res = price_batch_from_yields(batch, [float(item.ytm) for item in req.items])  # type: ignore[arg-type]
        elif has_clean:
            res = solve_batch_ytm(batch, clean_prices_pct=[float(item.clean_price_pct) for item in req.items])  # type: ignore[arg-type]
        else:
            raise ValueError("All batch items must uniformly provide either ytm or clean_price_pct")

        return [
            BatchItemResponse(
                bond_id=res.bond_ids[i],
                clean_price=round(float(res.clean_prices[i]), 8),
                dirty_price=round(float(res.dirty_prices[i]), 8),
                accrued_interest=round(float(res.accrued_interests[i]), 8),
                ytm=round(float(res.ytms[i]), 10),
                macaulay_duration=round(float(res.macaulay_durations[i]), 8),
                modified_duration=round(float(res.modified_durations[i]), 8),
                dv01=round(float(res.dv01s[i]), 8),
                convexity=round(float(res.convexities[i]), 8),
            )
            for i in range(batch.size)
        ]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/v1/elasticity/analyze", response_model=ElasticityResult)
def elasticity_endpoint(req: ElasticityRequest) -> ElasticityResult:
    try:
        return analyze_price_elasticity(
            bond=req.bond,
            settlement_date=req.settlement_date,
            demand_spec=req.demand_spec,
            eval_ytm=req.eval_ytm,
            eval_clean_price_pct=req.eval_clean_price_pct,
            compounding=req.compounding,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/v1/curve/bootstrap", response_model=MarketCurve)
def bootstrap_endpoint(req: BootstrapRequest) -> MarketCurve:
    try:
        return bootstrap_zero_curve(
            par_points=req.par_points,
            frequency_per_year=req.frequency_per_year,
            curve_id=req.curve_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
