# 8_app — TCM Cold-Rolling Fault Diagnosis App

Web app for the final model in `7_models/model.joblib`.

| Part | Technology | Folder |
|---|---|---|
| **Backend** | Python · FastAPI · Pydantic (pure JSON API) | `8_app/backend/` |
| **Frontend** | HTML5 · CSS3 · Vanilla JavaScript (`fetch()` JSON) — no Streamlit / Gradio | `8_app/frontend/` |

```
8_app/
├── requirements.txt        # pinned libraries for the app
├── README.md
├── backend/
│   ├── main.py             # FastAPI app: lifespan model loading + endpoints
│   └── schemas.py          # Pydantic schemas: strict validation of the 51 inputs
└── frontend/
    ├── index.html          # control-room dashboard layout
    ├── style.css           # ISA-101 light industrial theme
    └── app.js              # fetch() calls, schematic, bars, 422 feedback
```

---

## 1. Setup (once)

Requires **Python 3.11** (the model was saved with 3.11.5 and scikit-learn 1.7.2 — keep these exact versions so `model.joblib` loads).

Run from the **repository root** (`Group_Project_MachineLearning/`):

**Windows (PowerShell)**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r 8_app/requirements.txt
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r 8_app/requirements.txt
```

## 2. Run the app — ONE terminal, ONE command

From the repository root (with `.venv` activated):

```bash
uvicorn main:app --app-dir 8_app/backend --host 127.0.0.1 --port 8000
```

You should see `[startup] model loaded from …/7_models`. FastAPI serves **both** the JSON API and the HTML/CSS/JS dashboard from the same port (no CORS issues):

| What | URL |
|---|---|
| **Dashboard (frontend)** | http://127.0.0.1:8000 |
| API docs (Swagger) | http://127.0.0.1:8000/docs |
| Health check | http://127.0.0.1:8000/health |

> Optional: the frontend can still be served separately
> (`python -m http.server 5500 --directory 8_app/frontend` → http://127.0.0.1:5500) — it then calls the API at `http://127.0.0.1:8000`.

---

## API reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | The dashboard (static files from `8_app/frontend/`) |
| GET | `/api` | API info |
| GET | `/health` | Server + model status (`model_loaded`, version, uptime) |
| GET | `/metadata` | 51 feature names with units and training ranges, 16 labels with thresholds |
| GET | `/samples` | The 6 real demo coils from `7_models/samples.json` |
| POST | `/predict` | 51 inputs → 16 fault probabilities + final decision |
| GET | `/docs` | Interactive Swagger UI |

### `POST /predict` — request
A flat JSON object with **exactly** the 51 fields (order does not matter):

```json
{
  "thickness_entry": 4.0, "thickness_exit": 1.68, "width": 1147.0, "ys_entry": 370.0, "ys_exit": 565.0,
  "work_roll_diam_1": 557.0, "...": "...",
  "motor_power_5": 3209.74
}
```

### `POST /predict` — response (200)
```json
{
  "status": "FAULT_DETECTED",
  "is_faulty": true,
  "n_faults": 2,
  "confidence": 0.9979,
  "detected_faults": [
    {"label": "Anomaly_WorkRoll_2", "fault_type": "WorkRoll", "stand": 2, "probability": 0.9979, "threshold": 0.5, "detected": true},
    {"label": "Anomaly_Electric_4", "fault_type": "Electric", "stand": 4, "probability": 0.9967, "threshold": 0.35, "detected": true}
  ],
  "affected_stands": [2, 4],
  "line_wide_fault": false,
  "probabilities": ["... all 16 labels ..."],
  "out_of_range_warnings": [],
  "latency_ms": 23.86,
  "model_name": "ProductConditioned_HealthyRef_Topology_SelectiveTransfer_HGB",
  "model_version": "1.0.0"
}
```

### Validation rules (Pydantic → HTTP 422)

| Group | Fields | Rule |
|---|---|---|
| Product specs (5) | `thickness_entry, thickness_exit, width, ys_entry, ys_exit` | all `> 0`, `thickness_exit < thickness_entry`, `ys_exit > ys_entry` |
| Work rolls (10) | `work_roll_diam_1..5`, `work_roll_mileage_1..5` | diameter `> 0`, mileage `>= 0` |
| Reductions (5) | `reduction_1..5` | `0 < r < 1` |
| Tensions (6) | `tension_0..5` | `>= 0` |
| Stand measurements (25) | `roll_speed, force, torque, gap, motor_power` × 5 | `> 0` |
| Whole body | — | numbers only (no text / NaN / Infinity), no missing fields, no extra fields |

Example 422 response:
```json
{
  "detail": "Input validation failed",
  "error_count": 2,
  "errors": [
    {"field": "force_3", "message": "Input should be greater than 0", "type": "greater_than", "input": -100},
    {"field": "thickness_exit", "message": "thickness_exit (4.6) must be smaller than thickness_entry (4.0) - cold rolling only reduces thickness", "type": "value_error", "input": 4.6}
  ]
}
```

`confidence` = probability of the strongest detected fault, or `1 − highest fault probability` when the coil is healthy.
In **/docs → POST /predict → Try it out**, the body is pre-filled with a real healthy coil, so **Execute** returns 200 OK directly.

Values that are valid but **outside the training range** are still predicted and listed in `out_of_range_warnings` (expected for new products / +30% speed).

---

## Live demo script (discussion)

1. **Healthy Coil** → `HEALTHY COIL`, all 5 stands green, confidence ≈ 99.9% (no false alarm under a new product + 30% speed).
2. **Motor Fault (Stand 3)** → Stand 3 turns red with the fault name.
3. **2 Faults Together (Stands 2 & 4)** → two stands red at the same time (multilabel).
4. **More examples ▾** → Bearing Fault (Stand 2), Roll Friction (Stand 4), Schedule Fault (whole line → line-wide banner).
5. **Test Invalid Input** → backend returns **422**; the wrong fields are outlined in red with the reason.
6. Open **/docs → POST /predict → Try it out → Execute** to show the raw JSON API.

## UI / colour choices (ISA-101 HMI)

| Colour | Used only for | Why |
|---|---|---|
| `#f4f7fb` page + `#ffffff` cards, `#0f172a` text | background / content | calm, high contrast, readable on a projector |
| `#1d4ed8` cobalt | normal actions (buttons, links) | never confused with a status colour |
| `#15803d` on `#ecfdf5` | healthy | |
| `#b45309` on `#fffbeb` | warnings (out-of-range, 422) | |
| `#dc2626` on `#fef2f2` | faults | the faulty stand is found in under a second |

Following ISA-101 high-performance HMI practice, colour carries meaning only for abnormal states, so a red element always means a fault.

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: pipeline_components` | Start uvicorn from the repo root with `--app-dir 8_app/backend` (main.py adds `7_models/` to `sys.path`). |
| `InconsistentVersionWarning` / unpickling error | Reinstall the pinned versions: `pip install -r 8_app/requirements.txt`. |
| Header shows **API Offline** | Backend not running on port 8000, or a different port → use `?api=`. |
| `Address already in use` | Another server is on port 8000 → close it, or use `--port 8001` and open http://127.0.0.1:8001 |
| `Activate.ps1 cannot be loaded` (Windows) | `Set-ExecutionPolicy -Scope Process Bypass` then activate again. |
