import os
import tempfile
import traceback
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import UploadFile

from model_engine import load_radreport_assets, run_study_analysis

BASE_DIR = Path(__file__).resolve().parent
WORK_DIR = Path(tempfile.gettempdir()) / "radreport_web_runs"
WORK_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="RadReport AI Backend", version="4.4")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ASSETS = None


@app.on_event("startup")
def startup_event():
    global ASSETS
    try:
        ASSETS = load_radreport_assets()
    except Exception as exc:
        print(f"Warning loading RadReport assets at startup: {exc}")
        ASSETS = None


@app.get("/", response_class=HTMLResponse)
def serve_index():
    for candidate in (BASE_DIR / "index.html", BASE_DIR / "static" / "index.html"):
        if candidate.exists():
            return candidate.read_text(encoding="utf-8")
    return "<h1>RadReport API is running</h1>"


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": ASSETS is not None,
        "artifacts_dir": str(ASSETS["artifacts_dir"]) if ASSETS else None,
    }


@app.get("/api/heatmap/{run_id}/{filename}")
def get_heatmap(run_id: str, filename: str):
    safe_name = os.path.basename(filename)
    target = WORK_DIR / run_id / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Heatmap not found")
    return FileResponse(str(target), media_type="image/png")


def _pick_upload(form, keys: list[str]) -> UploadFile | None:
    for k in keys:
        val = form.get(k)
        if isinstance(val, UploadFile) and val.filename:
            return val
    for _, val in form.multi_items():
        if isinstance(val, UploadFile) and val.filename:
            return val
    return None


@app.post("/api/analyze")
async def analyze_study(request: Request):
    global ASSETS
    try:
        if ASSETS is None:
            ASSETS = load_radreport_assets()

        form = await request.form()
        frontal_upload = _pick_upload(
            form,
            ["frontal_image", "frontal", "frontal_cxr", "frontal_radiograph", "image", "file"],
        )
        if frontal_upload is None:
            raise HTTPException(
                status_code=400,
                detail=f"Missing frontal image. Received fields: {list(form.keys())}",
            )

        lateral_upload = None
        for k in ["lateral_image", "lateral", "lateral_cxr", "lateral_radiograph"]:
            val = form.get(k)
            if isinstance(val, UploadFile) and val.filename:
                lateral_upload = val
                break

        role = (
            str(form.get("role") or form.get("user_role") or form.get("mode") or "doctor")
            .strip()
            .lower()
        )

        run_id = str(uuid.uuid4())
        run_dir = WORK_DIR / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        f_ext = Path(frontal_upload.filename or "frontal.png").suffix or ".png"
        frontal_path = run_dir / f"frontal{f_ext}"
        frontal_path.write_bytes(await frontal_upload.read())

        lateral_path = None
        if lateral_upload is not None:
            l_ext = Path(lateral_upload.filename or "lateral.png").suffix or ".png"
            lat_file = run_dir / f"lateral{l_ext}"
            lat_file.write_bytes(await lateral_upload.read())
            lateral_path = str(lat_file)

        hm_file = run_dir / "gradcam.png"
        result = run_study_analysis(
            frontal_path=str(frontal_path),
            lateral_path=lateral_path,
            assets=ASSETS,
            heatmap_output_path=str(hm_file),
        )

        result["role"] = role
        result["run_id"] = run_id
        result["heatmap_url"] = f"/api/heatmap/{run_id}/gradcam.png"
        return result
    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc


static_dir = BASE_DIR / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")