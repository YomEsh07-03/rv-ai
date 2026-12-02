from collections import OrderedDict
import io
from pathlib import Path
from typing import Any
import uuid
import webbrowser
import cv2
import numpy as np
from PIL import ExifTags, Image
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
import torch
import uvicorn

from modules import (
    HPIEngine,
    PROJECT_METADATA,
    PrivacyFilter,
    RoadDefectDetector,
    TEAM_MEMBERS,
)

ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web"
SAMPLE_DIR = ROOT_DIR / "sample_images"
DATA_CSV = ROOT_DIR / "data" / "incidents.csv"

CORRIDOR_PRESETS: list[dict[str, Any]] = [
    {
        "name": "Pune-Alandi Highway (Dehu Phata Corridor)",
        "lat": 18.675820,
        "lon": 73.893140,
        "zone": "National / State Highway",
        "dt": 1.00,
        "chainage_km": 4.2,
    },
    {
        "name": "Indrayani River Approach Road - Alandi",
        "lat": 18.677410,
        "lon": 73.896850,
        "zone": "Urban Arterial Road",
        "dt": 0.85,
        "chainage_km": 6.8,
    },
    {
        "name": "MITAOE Campus Main Gate Road - Alandi",
        "lat": 18.674910,
        "lon": 73.892640,
        "zone": "School / Hospital / Campus Zone",
        "dt": 0.90,
        "chainage_km": 5.4,
    },
    {
        "name": "Dighi Magazine Chowk - Pune Alandi Road",
        "lat": 18.618620,
        "lon": 73.875340,
        "zone": "National / State Highway",
        "dt": 1.00,
        "chainage_km": 11.6,
    },
    {
        "name": "Vishrantwadi Airport Road Chowk",
        "lat": 18.596740,
        "lon": 73.878420,
        "zone": "Urban Arterial Road",
        "dt": 0.85,
        "chainage_km": 14.9,
    },
    {
        "name": "Moshi Toll Plaza Connector",
        "lat": 18.671480,
        "lon": 73.849120,
        "zone": "National / State Highway",
        "dt": 1.00,
        "chainage_km": 8.7,
    },
    {
        "name": "Charholi Budruk Residential Sector 4",
        "lat": 18.651280,
        "lon": 73.908140,
        "zone": "Residential / Collector Street",
        "dt": 0.60,
        "chainage_km": 9.5,
    },
]

SAMPLE_SCENES: list[dict[str, str]] = [
    {
        "key": "01_alandi_highway_pothole.jpg",
        "label": "01 · Alandi Highway Water Pothole",
        "corridor": "Pune-Alandi Highway (Dehu Phata Corridor)",
        "tag": "Highway · Wet Cavity",
    },
    {
        "key": "02_urban_street_cracks.jpg",
        "label": "02 · Urban Arterial Alligator & Longitudinal Cracks",
        "corridor": "Indrayani River Approach Road - Alandi",
        "tag": "Arterial · Dense Fatigue",
    },
    {
        "key": "03_dashcam_privacy_pothole.jpg",
        "label": "03 · MITAOE Campus Dashcam (Face & Plate Shield)",
        "corridor": "MITAOE Campus Main Gate Road - Alandi",
        "tag": "Campus · Privacy Redaction",
    },
]

FRAME_CACHE: OrderedDict[str, dict[str, bytes]] = OrderedDict()
MAX_CACHED_FRAMES = 24


class EngineState:
    def __init__(self) -> None:
        self.privacy_filter = PrivacyFilter()
        self.detector = RoadDefectDetector()
        self.hpi_engine = HPIEngine(DATA_CSV)
        self.active_weights = "models/best.pt"
        warmup_img = np.zeros((320, 320, 3), dtype=np.uint8)
        self.detector.detect(warmup_img, conf_threshold=0.50, tiled_ensemble=False)

    def reload_if_needed(self, weights_path: str) -> None:
        cleaned = weights_path.strip() or "models/best.pt"
        if cleaned == self.active_weights:
            return
        candidate = Path(cleaned)
        if not candidate.is_absolute():
            candidate = ROOT_DIR / candidate
        if candidate.exists() and candidate.is_file():
            self.detector = RoadDefectDetector(model_path=candidate)
            self.active_weights = cleaned


STATE = EngineState()


def _encode_jpeg(image_bgr: np.ndarray, quality: int = 90) -> bytes:
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode inspection image")
    return buf.tobytes()


def _store_frame_triplet(raw_bgr: np.ndarray, priv_bgr: np.ndarray, ann_bgr: np.ndarray) -> str:
    frame_id = uuid.uuid4().hex[:12]
    FRAME_CACHE[frame_id] = {
        "raw": _encode_jpeg(raw_bgr, quality=88),
        "privacy": _encode_jpeg(priv_bgr, quality=88),
        "annotated": _encode_jpeg(ann_bgr, quality=91),
    }
    while len(FRAME_CACHE) > MAX_CACHED_FRAMES:
        FRAME_CACHE.popitem(last=False)
    return frame_id


def _dms_to_decimal(dms_tuple: Any, ref: str) -> float | None:
    try:
        deg = float(dms_tuple[0])
        minutes = float(dms_tuple[1])
        seconds = float(dms_tuple[2])
        val = deg + (minutes / 60.0) + (seconds / 3600.0)
        if ref in {"S", "W"}:
            val = -val
        return round(val, 6)
    except Exception:
        return None


def _extract_exif_gps(raw_bytes: bytes) -> dict[str, float] | None:
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        exif = pil_img.getexif()
        if not exif:
            return None
        gps_ifd = exif.get_ifd(0x8825)
        if not gps_ifd:
            return None
        named = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
        lat = _dms_to_decimal(named.get("GPSLatitude"), str(named.get("GPSLatitudeRef", "N")))
        lon = _dms_to_decimal(named.get("GPSLongitude"), str(named.get("GPSLongitudeRef", "E")))
        if lat is None or lon is None:
            return None
        return {"lat": lat, "lon": lon}
    except Exception:
        return None


def _serialize_incidents() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    df = STATE.hpi_engine.load_incidents()
    summary = STATE.hpi_engine.compute_summary_metrics(df)
    records = df.to_dict(orient="records")
    return (records, summary)


async def health_endpoint(_request: Request) -> PlainTextResponse:
    return PlainTextResponse("ok")


async def bootstrap_endpoint(_request: Request) -> JSONResponse:
    records, summary = _serialize_incidents()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU Software Engine"
    return JSONResponse(
        {
            "metadata": PROJECT_METADATA,
            "team": TEAM_MEMBERS,
            "runtime": {
                "cuda_available": bool(torch.cuda.is_available()),
                "gpu_name": gpu_name,
                "device_label": STATE.detector.device_label,
                "engine_badge": STATE.detector.engine_badge,
                "loaded_models": STATE.detector.loaded_model_names,
                "pytorch_version": torch.__version__,
                "opencv_version": cv2.__version__,
                "active_weights": STATE.active_weights,
            },
            "corridors": CORRIDOR_PRESETS,
            "samples": SAMPLE_SCENES,
            "hazard_weights": HPIEngine.HAZARD_WEIGHTS,
            "zone_weights": HPIEngine.ROAD_ZONE_WEIGHTS,
            "statuses": HPIEngine.DISPATCH_STATUSES,
            "incidents": records,
            "summary": summary,
        }
    )


async def inspect_endpoint(request: Request) -> JSONResponse:
    form = await request.form()
    sample_key = str(form.get("sample_key", "")).strip()
    weights_path = str(form.get("weights_path", "models/best.pt")).strip()
    conf_threshold = float(form.get("conf_threshold", 0.25))
    tiled_ensemble = str(form.get("tiled_ensemble", "true")).lower() in {"true", "1", "yes", "on"}
    enable_privacy = str(form.get("enable_privacy", "true")).lower() in {"true", "1", "yes", "on"}
    enable_clahe = str(form.get("enable_clahe", "false")).lower() in {"true", "1", "yes", "on"}
    road_zone = str(form.get("road_zone", "National / State Highway"))
    traffic_density = float(form.get("traffic_density", 0.90))
    alpha = float(form.get("alpha", 0.80))
    beta = float(form.get("beta", 0.20))

    STATE.reload_if_needed(weights_path)

    raw_bgr: np.ndarray | None = None
    exif_gps: dict[str, float] | None = None
    source_label = sample_key or "Uploaded Frame"

    upload_obj = form.get("image")
    if upload_obj is not None and hasattr(upload_obj, "read"):
        img_bytes = await upload_obj.read()
        if img_bytes:
            exif_gps = _extract_exif_gps(img_bytes)
            arr = np.frombuffer(img_bytes, dtype=np.uint8)
            raw_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            source_label = getattr(upload_obj, "filename", "Uploaded Frame") or "Uploaded Frame"

    if raw_bgr is None:
        chosen = sample_key or "01_alandi_highway_pothole.jpg"
        sample_path = SAMPLE_DIR / Path(chosen).name
        if not sample_path.exists():
            return JSONResponse({"error": f"Sample image not found: {chosen}"}, status_code=404)
        raw_bgr = cv2.imread(str(sample_path))
        source_label = sample_path.name

    if raw_bgr is None or raw_bgr.size == 0:
        return JSONResponse({"error": "Decoded image is empty or unsupported."}, status_code=400)

    if enable_privacy:
        priv_res = STATE.privacy_filter.apply_privacy_filter(raw_bgr, draw_badges=True)
        masked_bgr = priv_res["anonymized_image"]
        faces_blurred = int(priv_res["faces_blurred"])
        plates_blurred = int(priv_res["plates_blurred"])
        total_redactions = int(priv_res["total_redactions"])
    else:
        masked_bgr = raw_bgr.copy()
        faces_blurred = 0
        plates_blurred = 0
        total_redactions = 0

    det_input = (
        STATE.privacy_filter.enhance_road_contrast(masked_bgr) if enable_clahe else masked_bgr
    )
    det_res = STATE.detector.detect(
        det_input,
        conf_threshold=conf_threshold,
        tiled_ensemble=tiled_ensemble,
    )
    scene_eval = STATE.hpi_engine.evaluate_scene(
        det_res["detections"],
        road_zone=road_zone,
        traffic_density=traffic_density,
        alpha=alpha,
        beta=beta,
    )
    annotated_bgr = STATE.detector.draw_detections(
        masked_bgr,
        det_res["detections"],
        hpi_breakdown=scene_eval["breakdown"],
    )

    frame_id = _store_frame_triplet(raw_bgr, masked_bgr, annotated_bgr)
    img_h, img_w = raw_bgr.shape[:2]

    accel_tag = "CUDA" if torch.cuda.is_available() else "CPU"
    active_badge = (
        f"YOLOv8 Ensemble ({accel_tag})"
        if tiled_ensemble and len(STATE.detector.models) >= 2
        else f"YOLOv8m ({accel_tag})"
    )

    return JSONResponse(
        {
            "frame_id": frame_id,
            "source_label": source_label,
            "width": int(img_w),
            "height": int(img_h),
            "urls": {
                "raw": f"/api/frames/{frame_id}/raw.jpg",
                "privacy": f"/api/frames/{frame_id}/privacy.jpg",
                "annotated": f"/api/frames/{frame_id}/annotated.jpg",
            },
            "privacy": {
                "enabled": enable_privacy,
                "faces_blurred": faces_blurred,
                "plates_blurred": plates_blurred,
                "total_redactions": total_redactions,
            },
            "detections": det_res["detections"],
            "scene_eval": scene_eval,
            "inference_ms": det_res["inference_ms"],
            "engine_badge": active_badge,
            "loaded_models": STATE.detector.loaded_model_names,
            "pipeline_mode": det_res["pipeline_mode"],
            "exif_gps": exif_gps,
        }
    )


async def frame_image_endpoint(request: Request) -> Response:
    frame_id = request.path_params.get("frame_id", "")
    stage = request.path_params.get("stage", "")
    entry = FRAME_CACHE.get(frame_id)
    if entry is None or stage not in entry:
        return PlainTextResponse("Frame expired or not found", status_code=404)
    return Response(
        content=entry[stage],
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=3600"},
    )


async def log_incident_endpoint(request: Request) -> JSONResponse:
    payload = await request.json()
    location_name = str(payload.get("location_name", "Pune-Alandi Corridor"))
    latitude = float(payload.get("latitude", 18.675820))
    longitude = float(payload.get("longitude", 73.893140))
    road_zone = str(payload.get("road_zone", "National / State Highway"))
    scene_summary = dict(payload.get("scene_summary", {}))
    privacy_redactions = int(payload.get("privacy_redactions", 0))

    if int(scene_summary.get("hazard_count", 0)) <= 0:
        return JSONResponse({"error": "Cannot log an empty hazard scene."}, status_code=400)

    record = STATE.hpi_engine.log_incident(
        location_name=location_name,
        latitude=latitude,
        longitude=longitude,
        road_zone=road_zone,
        scene_summary=scene_summary,
        privacy_redactions=privacy_redactions,
        status="Pending",
    )
    records, summary = _serialize_incidents()
    return JSONResponse({"record": record, "incidents": records, "summary": summary})


async def update_status_endpoint(request: Request) -> JSONResponse:
    payload = await request.json()
    updates = dict(payload.get("updates", {}))
    if not updates:
        return JSONResponse({"error": "No status updates supplied."}, status_code=400)

    df = STATE.hpi_engine.load_incidents()
    previous: dict[str, str] = {}
    new_statuses: list[str] = []

    for iid, cur_st in zip(df["incident_id"].astype(str), df["status"].astype(str)):
        if iid in updates and updates[iid] in HPIEngine.DISPATCH_STATUSES:
            previous[iid] = cur_st
            new_statuses.append(str(updates[iid]))
        else:
            new_statuses.append(cur_st)

    df["status"] = new_statuses
    STATE.hpi_engine.save_incidents(df)
    records, summary = _serialize_incidents()
    return JSONResponse({"previous": previous, "incidents": records, "summary": summary})


async def delete_incident_endpoint(request: Request) -> JSONResponse:
    iid = str(request.path_params.get("incident_id", ""))
    df = STATE.hpi_engine.load_incidents()
    removed = df[df["incident_id"].astype(str) == iid].to_dict(orient="records")
    kept = df[df["incident_id"].astype(str) != iid].copy()
    STATE.hpi_engine.save_incidents(kept)
    records, summary = _serialize_incidents()
    return JSONResponse({"removed": removed, "incidents": records, "summary": summary})


async def export_csv_endpoint(_request: Request) -> Response:
    df = STATE.hpi_engine.load_incidents()
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=rv_ai_municipal_dispatch_report.csv"},
    )


async def index_endpoint(_request: Request) -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


routes = [
    Route("/", endpoint=index_endpoint, methods=["GET"]),
    Route("/api/health", endpoint=health_endpoint, methods=["GET"]),
    Route("/_stcore/health", endpoint=health_endpoint, methods=["GET"]),
    Route("/api/bootstrap", endpoint=bootstrap_endpoint, methods=["GET"]),
    Route("/api/inspect", endpoint=inspect_endpoint, methods=["POST"]),
    Route("/api/frames/{frame_id}/{stage}.jpg", endpoint=frame_image_endpoint, methods=["GET"]),
    Route("/api/incidents", endpoint=log_incident_endpoint, methods=["POST"]),
    Route("/api/incidents/status", endpoint=update_status_endpoint, methods=["PATCH"]),
    Route("/api/incidents/export.csv", endpoint=export_csv_endpoint, methods=["GET"]),
    Route("/api/incidents/{incident_id}", endpoint=delete_incident_endpoint, methods=["DELETE"]),
    Mount("/samples", app=StaticFiles(directory=str(SAMPLE_DIR)), name="samples"),
    Mount("/", app=StaticFiles(directory=str(WEB_DIR), html=True), name="web"),
]

app = Starlette(debug=False, routes=routes)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="R.V AI Precision Web Server")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()

    if args.open_browser:
        sep = chr(47) * 2
        webbrowser.open(f"http:{sep}localhost:{args.port}")

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
