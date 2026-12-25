"""
TCM Cold-Rolling Fault Diagnosis - FastAPI JSON Backend
=======================================================
Serves the final product-conditioned model (7_models/model.joblib) as a pure JSON API.

Endpoints
---------
GET  /           -> the HTML/CSS/JS dashboard (served from 8_app/frontend)
GET  /api        -> API info
GET  /health     -> server + model status
GET  /metadata   -> feature names, units, training ranges, labels, thresholds
GET  /samples    -> the 6 real demo coils from samples.json
POST /predict    -> 51 inputs  ->  16 fault probabilities + final decision
GET  /docs       -> interactive Swagger UI

Run (from the repository root) - ONE command serves both the API and the dashboard:
    uvicorn main:app --app-dir 8_app/backend --host 127.0.0.1 --port 8000
    -> open http://127.0.0.1:8000
"""
import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from schemas import (
    CoilInput,
    FaultProbability,
    HealthResponse,
    PredictionResponse,
    RangeWarning,
    SamplesResponse,
)

# ---------------------------------------------------------------------------
# Paths: <repo>/8_app/backend/main.py  ->  parents[2] = <repo>
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = (ROOT / "7_models") if (ROOT / "7_models").exists() else (ROOT / "models")
FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"
if str(MODELS_DIR) not in sys.path:
    # joblib needs pipeline_components.py importable to rebuild the custom classes
    sys.path.insert(0, str(MODELS_DIR))

# Physical units shown in /metadata (used by the frontend labels)
UNITS = {
    "thickness": "mm", "width": "mm", "ys": "MPa", "work_roll_diam": "mm",
    "work_roll_mileage": "km", "reduction": "ratio", "tension": "N",
    "roll_speed": "m/s", "force": "N", "torque": "N·m", "gap": "mm", "motor_power": "kW",
}


def unit_for(feature: str) -> str:
    for prefix, unit in UNITS.items():
        if feature.startswith(prefix):
            return unit
    return ""


def parse_label(label: str):
    """'Anomaly_Bearing_2' -> ('Bearing', 2) ; 'Anomaly_Reduction' -> ('Reduction', None)"""
    parts = label.replace("Anomaly_", "").split("_")
    return parts[0], (int(parts[1]) if len(parts) > 1 else None)


# ---------------------------------------------------------------------------
# Lifespan: load the model ONCE at startup
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.perf_counter()
    app.state.started_at = time.time()
    app.state.model = joblib.load(MODELS_DIR / "model.joblib")
    app.state.meta = json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))
    app.state.samples = json.loads((MODELS_DIR / "samples.json").read_text(encoding="utf-8"))
    print(f"[startup] model loaded from {MODELS_DIR} in {time.perf_counter() - t0:.2f}s")
    yield
    app.state.model = None


app = FastAPI(
    title="TCM Cold-Rolling Fault Diagnosis JSON API",
    description=(
        "Product-Conditioned Fault-Signature Learning for Cross-Regime Cold-Rolling Diagnosis. "
        "Send the 51 readings of one coil to **POST /predict** and receive the 16 multilabel "
        "fault probabilities, the detected faults and the affected stands."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Clean, readable 422 errors
# ---------------------------------------------------------------------------
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    errors = []
    for err in exc.errors():
        loc = [str(p) for p in err.get("loc", []) if p != "body"]
        field = loc[-1] if loc else "body"
        msg = err.get("msg", "Invalid value").replace("Value error, ", "")
        if err.get("type") == "json_invalid":
            field, msg = "body", "Request body is not valid JSON"
        elif err.get("type") == "missing":
            msg = "Field is required"
        elif err.get("type") == "extra_forbidden":
            msg = "Unknown field - not one of the 51 model inputs"
        errors.append({
            "field": field,
            "message": msg,
            "type": err.get("type"),
            "input": err.get("input") if err.get("type") != "missing" else None,
        })
    return JSONResponse(
        status_code=422,
        content=jsonable_encoder({
            "detail": "Input validation failed",
            "error_count": len(errors),
            "errors": errors,
        }),
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/api", tags=["Info"])
def api_info():
    return {
        "name": app.title,
        "version": app.version,
        "dashboard": "/",
        "endpoints": ["/health", "/metadata", "/samples", "/predict", "/docs"],
    }


@app.get("/health", response_model=HealthResponse, tags=["Info"])
def health(request: Request):
    meta = getattr(request.app.state, "meta", None)
    loaded = getattr(request.app.state, "model", None) is not None
    return HealthResponse(
        status="ok" if loaded else "model_not_loaded",
        model_loaded=loaded,
        model_name=meta.get("model_name") if meta else None,
        model_version=meta.get("model_version") if meta else None,
        n_features=meta.get("n_features") if meta else None,
        n_labels=meta.get("n_labels") if meta else None,
        uptime_seconds=round(time.time() - request.app.state.started_at, 1),
    )


@app.get("/metadata", tags=["Info"])
def metadata(request: Request):
    meta = request.app.state.meta
    return {
        "project_title": meta["project_title"],
        "model_name": meta["model_name"],
        "model_version": meta["model_version"],
        "features": [
            {"name": f, "unit": unit_for(f), **meta["feature_ranges"].get(f, {})}
            for f in meta["feature_names"]
        ],
        "labels": [
            {"label": l, "fault_type": parse_label(l)[0], "stand": parse_label(l)[1],
             "threshold": meta["thresholds"][l]}
            for l in meta["label_names"]
        ],
        "single_coil_latency_ms": meta.get("single_coil_latency_ms"),
    }


@app.get("/samples", response_model=SamplesResponse, tags=["Demo"])
def samples(request: Request):
    items = [
        {
            "id": key,
            "title": s["title"],
            "description": s["description"],
            "true_labels": s["true_labels"],
            "expected_is_faulty": s["expected_is_faulty"],
            "features": s["features"],
        }
        for key, s in request.app.state.samples.items()
    ]
    return {"count": len(items), "samples": items}


@app.post("/predict", response_model=PredictionResponse, tags=["Diagnosis"])
def predict(coil: CoilInput, request: Request):
    model = request.app.state.model
    meta = request.app.state.meta
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    t0 = time.perf_counter()
    # Raw values in the exact training column order - the Pipeline does all preprocessing itself
    X_df = pd.DataFrame([coil.model_dump()])[meta["feature_names"]]
    probs = model.predict_proba(X_df)[0]
    latency_ms = (time.perf_counter() - t0) * 1000

    all_probs = []
    for label, prob in zip(meta["label_names"], probs):
        fault_type, stand = parse_label(label)
        th = float(meta["thresholds"][label])
        all_probs.append(FaultProbability(
            label=label, fault_type=fault_type, stand=stand,
            probability=round(float(prob), 4), threshold=th, detected=float(prob) >= th,
        ))

    detected = sorted([p for p in all_probs if p.detected], key=lambda p: p.probability, reverse=True)

    # Confidence of the final decision:
    #   faulty  -> probability of the strongest detected fault
    #   healthy -> 1 - highest fault probability (how sure we are that NO fault is present)
    max_prob = max(p.probability for p in all_probs)
    confidence = detected[0].probability if detected else 1.0 - max_prob

    # Values outside the training range are still predicted, but flagged
    warnings = []
    values = coil.model_dump()
    for f, rng in meta["feature_ranges"].items():
        v = values[f]
        if v < rng["train_min"] or v > rng["train_max"]:
            warnings.append(RangeWarning(field=f, value=v, train_min=rng["train_min"], train_max=rng["train_max"]))

    return PredictionResponse(
        status="FAULT_DETECTED" if detected else "HEALTHY",
        is_faulty=bool(detected),
        n_faults=len(detected),
        confidence=round(float(confidence), 4),
        detected_faults=detected,
        affected_stands=sorted({p.stand for p in detected if p.stand is not None}),
        line_wide_fault=any(p.stand is None for p in detected),
        probabilities=all_probs,
        out_of_range_warnings=warnings,
        latency_ms=round(latency_ms, 2),
        model_name=meta["model_name"],
        model_version=meta["model_version"],
    )


# ---------------------------------------------------------------------------
# Serve the HTML/CSS/JS dashboard from the same server (must stay LAST,
# after all API routes, so /health, /predict, /docs ... are matched first)
# ---------------------------------------------------------------------------
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
