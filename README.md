# Yubi Engineering Campus Challenge — Problem 1: High-Precision Bond Pricing Engine

A deterministic, high-throughput fixed-income pricing, cash-flow scheduling, yield-curve, and price-elasticity-of-demand engine built for institutional bond workflows.

## Architecture & Execution Flow

```
BondSpec + MarketCurve + DemandSpec (Pydantic v2)
        │
        ├──► schedule.py        (Stubs, EOM, Holidays, Step-Up, FRN Cap/Floor, Amortization, Ex-Div)
        │         │
        │         ├──► pricer.py         (50-digit Decimal engine: Clean/Dirty, YTM, YTC/YTP/YTW, DV01, Z/G-Spread)
        │         └──► batch_engine.py   (Contiguous float64 SIMD matrices: vectorized Newton+Bisection)
        │
        ├──► market_data.py     (Log-Linear DF, Linear Zero, Natural Cubic Spline, Nelson-Siegel, Par Bootstrap)
        ├──► elasticity.py      (Isoelastic, Linear, Logistic, Empirical Bid-Book Clearing & Proceeds Opt)
        └──► api.py / cli.py    (FastAPI + HTML Workbench UI / One-Command Evaluation & Benchmark)
```

## One-Command End-to-End Execution

### Option A: Docker (Recommended for Reproducible Container Evaluation)
```bash
docker build -t yubi-bond-engine:latest . && docker run --rm yubi-bond-engine:latest
```
To run both the test suite and the evaluation pipeline inside the container:
```bash
docker run --rm yubi-bond-engine:latest sh -c "pytest && python -m yubi_bond_engine.cli --portfolio data/sample_portfolio.json --batch-size 10000"
```

### Option B: Makefile (`make run`)
```bash
make run
```

### Option C: Direct Python (Linux/macOS/Windows)
```bash
pip install -r requirements.txt
PYTHONPATH=src python -m pytest && PYTHONPATH=src python -m yubi_bond_engine.cli --portfolio data/sample_portfolio.json --batch-size 10000
```

### Interactive UI & API Server
```bash
PYTHONPATH=src python -m uvicorn yubi_bond_engine.api:app --host 0.0.0.0 --port 8000
```
Open `http://localhost:8000/` for the interactive Pricing & Elasticity Workbench UI, or `http://localhost:8000/docs` for OpenAPI Swagger docs.

## Repository Layout

- `src/yubi_bond_engine/` — Modular engine (`conventions.py`, `decimal_math.py`, `models.py`, `schedule.py`, `market_data.py`, `pricer.py`, `batch_engine.py`, `elasticity.py`, `api.py`, `cli.py`)
- `tests/` — Unit, edge-case, API, and invariant verification suites (`test_conventions.py`, `test_schedule.py`, `test_pricer.py`, `test_elasticity.py`, `test_invariants.py`, `test_api.py`)
- `data/sample_portfolio.json` — Sample heterogeneous institutional portfolio, sovereign curve, and demand schedules
- `Dockerfile`, `pyproject.toml`, `requirements.txt`, `Makefile` — Reproducible build with strict `==` dependency pinning
- `SUBMISSION.md` — Technical engineering write-up (<= 800 words)
