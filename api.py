import base64
from datetime import datetime
import io
import math
from pathlib import Path
import re
from typing import Any
import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, Response
import numpy as np
from PIL import ExifTags, Image
from pydantic import BaseModel
import torch
import uvicorn

from modules import HPIEngine, PrivacyFilter, RoadDefectDetector

ROOT_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = ROOT_DIR / "sample_images"
DATA_CSV = ROOT_DIR / "data" / "incidents.csv"

CLASS_WEIGHTS: dict[str, float] = {
    "Pothole": 1.00,
    "Alligator Crack": 0.85,
    "Transverse Crack": 0.60,
    "Longitudinal Crack": 0.60,
    "Surface Wear": 0.30,
}

CATEGORY_META: list[dict[str, Any]] = [
    {"key": "POTHOLES", "defect": "Pothole", "weight": 1.00, "tone": "orange"},
    {"key": "ALLIGATOR CRACKS", "defect": "Alligator Crack", "weight": 0.85, "tone": "yellow"},
    {"key": "TRANSVERSE CRACKS", "defect": "Transverse Crack", "weight": 0.60, "tone": "blue"},
    {"key": "LONGITUDINAL CRACKS", "defect": "Longitudinal Crack", "weight": 0.60, "tone": "pink"},
    {"key": "SURFACE WEAR", "defect": "Surface Wear", "weight": 0.30, "tone": "ink"},
]

CORRIDOR_PRESETS: list[dict[str, Any]] = [
    {
        "name": "Moshi Alandi Highway Junction",
        "latitude": 18.6789,
        "longitude": 73.8542,
        "road_zone": "National / State Highway",
        "traffic_density": 0.95,
    },
    {
        "name": "Pune Nashik Highway Bhosari",
        "latitude": 18.6298,
        "longitude": 73.8475,
        "road_zone": "National / State Highway",
        "traffic_density": 0.95,
    },
    {
        "name": "Dighi Vishrantwadi Stretch",
        "latitude": 18.6185,
        "longitude": 73.8764,
        "road_zone": "National / State Highway",
        "traffic_density": 0.90,
    },
    {
        "name": "MITAOE Main Gate Road Alandi",
        "latitude": 18.6752,
        "longitude": 73.8925,
        "road_zone": "School / Hospital / Campus Zone",
        "traffic_density": 0.85,
    },
    {
        "name": "Alandi Dehu Phata Road",
        "latitude": 18.6815,
        "longitude": 73.8840,
        "road_zone": "Urban Arterial Road",
        "traffic_density": 0.85,
    },
    {
        "name": "Indrayani River Bridge Approach Alandi",
        "latitude": 18.6773,
        "longitude": 73.8974,
        "road_zone": "Urban Arterial Road",
        "traffic_density": 0.80,
    },
    {
        "name": "Charholi Budruk Collector Street",
        "latitude": 18.6513,
        "longitude": 73.9081,
        "road_zone": "Residential / Collector Street",
        "traffic_density": 0.60,
    },
]

SAMPLE_MAP: dict[str, dict[str, str]] = {
    "highway_pothole": {
        "file": "01_alandi_highway_pothole.jpg",
        "label": "Highway Pothole",
        "corridor": "Moshi Alandi Highway Junction",
    },
    "cracked_street": {
        "file": "02_urban_street_cracks.jpg",
        "label": "Cracked Street",
        "corridor": "Alandi Dehu Phata Road",
    },
    "dashcam_plate": {
        "file": "03_dashcam_privacy_pothole.jpg",
        "label": "Dashcam Plate",
        "corridor": "MITAOE Main Gate Road Alandi",
    },
    "01_alandi_highway_pothole.jpg": {
        "file": "01_alandi_highway_pothole.jpg",
        "label": "Highway Pothole",
        "corridor": "Moshi Alandi Highway Junction",
    },
    "02_urban_street_cracks.jpg": {
        "file": "02_urban_street_cracks.jpg",
        "label": "Cracked Street",
        "corridor": "Alandi Dehu Phata Road",
    },
    "03_dashcam_privacy_pothole.jpg": {
        "file": "03_dashcam_privacy_pothole.jpg",
        "label": "Dashcam Plate",
        "corridor": "MITAOE Main Gate Road Alandi",
    },
}


class IncidentCreatePayload(BaseModel):
    corridor: str
    latitude: float
    longitude: float
    road_zone: str = "National / State Highway"
    defect_class: str = "Pothole"
    hazards_count: int = 1
    confidence: float = 0.85
    relative_area: float = 0.15
    hpi: float = 0.45
    severity: str = "CRITICAL"
    privacy_blurs: int = 0


class StatusUpdatePayload(BaseModel):
    status: str


class LocalVisionRuntime:
    def __init__(self) -> None:
        self.privacy_filter = PrivacyFilter()
        self.detector = RoadDefectDetector()
        self.hpi_engine = HPIEngine(DATA_CSV)
        warmup = np.zeros((320, 320, 3), dtype=np.uint8)
        self.detector.detect(warmup, conf_threshold=0.50, tiled_ensemble=False)


RUNTIME = LocalVisionRuntime()

app = FastAPI(title="R.V AI Local Vision API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def strip_dashes(text: str) -> str:
    cleaned = re.sub(r"[\-\u2010-\u2015]+", " ", str(text or ""))
    cleaned = re.sub(r"[()]+", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_defect_name(raw_label: str) -> str:
    val = str(raw_label or "Pothole").strip()
    if val in CLASS_WEIGHTS:
        return val
    low = val.lower()
    if "pothole" in low:
        return "Pothole"
    if "alligator" in low:
        return "Alligator Crack"
    if "transverse" in low:
        return "Transverse Crack"
    if "longitudinal" in low:
        return "Longitudinal Crack"
    return "Surface Wear"


def defect_to_category(defect_name: str) -> str:
    norm = normalize_defect_name(defect_name)
    for item in CATEGORY_META:
        if item["defect"] == norm:
            return str(item["key"])
    return "SURFACE WEAR"


def classify_unit_hpi(score: float) -> str:
    if score >= 0.38:
        return "CRITICAL"
    if score >= 0.24:
        return "MODERATE"
    return "LOW"


def format_display_id(raw_id: str, fallback_num: int) -> str:
    digits = re.findall(r"\d+", str(raw_id or ""))
    if digits:
        tail = int(digits[-1])
        return f"RV{tail}"
    return f"RV{fallback_num}"


def format_gps_text(lat: float, lon: float) -> str:
    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"
    return f"{abs(lat):.4f} {ns} {abs(lon):.4f} {ew}"


def format_timestamp_clean(raw_ts: str) -> str:
    txt = str(raw_ts or "").strip()
    try:
        dt = datetime.strptime(txt, "%Y-%m-%d %H:%M:%S")
        return dt.strftime("%d %b %Y %H:%M").upper()
    except Exception:
        return strip_dashes(txt).upper() or "RECENT SCAN"


def encode_base64_jpeg(image_bgr: np.ndarray, quality: int = 86, max_width: int = 1120) -> str:
    work = image_bgr
    h, w = work.shape[:2]
    if w > max_width:
        nh = max(64, int(round(float(h) * (float(max_width) / float(w)))))
        work = cv2.resize(work, (max_width, nh), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", work, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def dms_to_decimal(dms_tuple: Any, ref: str) -> float | None:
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


def extract_exif_gps(raw_bytes: bytes) -> dict[str, float] | None:
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        exif = pil_img.getexif()
        if not exif:
            return None
        gps_ifd = exif.get_ifd(0x8825)
        if not gps_ifd:
            return None
        named = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
        lat = dms_to_decimal(named.get("GPSLatitude"), str(named.get("GPSLatitudeRef", "N")))
        lon = dms_to_decimal(named.get("GPSLongitude"), str(named.get("GPSLongitudeRef", "E")))
        if lat is None or lon is None:
            return None
        return {"latitude": lat, "longitude": lon}
    except Exception:
        return None


def draw_industrial_detections(
    canvas_bgr: np.ndarray,
    detections: list[dict[str, Any]],
    alpha: float,
    traffic_density: float,
) -> np.ndarray:
    out = canvas_bgr.copy()
    img_h, img_w = out.shape[:2]
    beta = round(1.0 - alpha, 2)
    bgr_map = {
        "CRITICAL": (34, 101, 240),
        "MODERATE": (61, 193, 244),
        "LOW": (184, 155, 242),
    }
    for det in detections:
        bbox = det.get("bbox", [0, 0, 0, 0])
        if len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
        x1 = max(0, min(img_w - 1, x1))
        y1 = max(0, min(img_h - 1, y1))
        x2 = max(x1 + 2, min(img_w, x2))
        y2 = max(y1 + 2, min(img_h, y2))

        d_name = normalize_defect_name(str(det.get("hazard_type", "Pothole")))
        w_c = CLASS_WEIGHTS.get(d_name, 0.60)
        a_rel = max(0.0, min(1.0, float(det.get("area_ratio", 0.02))))
        s_area = min(1.0, math.sqrt(a_rel / 0.12))
        conf = max(0.0, min(1.0, float(det.get("confidence", 0.50))))
        box_hpi = round(min(1.0, (alpha * s_area * w_c) + (beta * traffic_density)), 2)
        sev = classify_unit_hpi(box_hpi)
        color = bgr_map.get(sev, (34, 101, 240))

        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
        tag = f"{d_name.upper()} {int(round(conf * 100))}% HPI {box_hpi:.2f}"
        scale = 0.56
        thick = 2
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        ty1 = max(0, y1 - th - 12)
        ty2 = ty1 + th + 10
        tx2 = min(img_w, x1 + tw + 14)
        cv2.rectangle(out, (x1, ty1), (tx2, ty2), color, -1)
        cv2.putText(
            out,
            tag,
            (x1 + 7, ty2 - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (13, 13, 13),
            thick,
            cv2.LINE_AA,
        )
    return out


def serialize_incidents_and_breakdown() -> dict[str, Any]:
    df = RUNTIME.hpi_engine.load_incidents()
    rows: list[dict[str, Any]] = []
    counts_by_cat: dict[str, int] = {m["key"]: 0 for m in CATEGORY_META}

    for idx, raw in enumerate(df.to_dict(orient="records"), start=101):
        raw_id = str(raw.get("incident_id", f"RV-2026-{idx:04d}"))
        disp_id = format_display_id(raw_id, idx)
        corridor = strip_dashes(str(raw.get("location_name", "Alandi Urban Corridor")))
        defect = normalize_defect_name(str(raw.get("hazard_type", "Pothole")))
        cat_key = defect_to_category(defect)
        counts_by_cat[cat_key] = counts_by_cat.get(cat_key, 0) + 1

        lat = float(raw.get("latitude", 18.6752))
        lon = float(raw.get("longitude", 73.8925))
        area_ratio = max(0.0, min(1.0, float(raw.get("area_ratio", 0.05))))
        conf = max(0.0, min(1.0, float(raw.get("confidence", 0.80))))
        raw_score = float(raw.get("hpi_score", 0.40))
        unit_hpi = round(raw_score / 100.0, 2) if raw_score > 1.0 else round(raw_score, 2)
        unit_hpi = max(0.01, min(1.0, unit_hpi))

        stored_sev = str(raw.get("severity", "")).strip().upper()
        if stored_sev in {"CRITICAL", "MODERATE", "LOW"}:
            if raw_score > 1.0:
                sev = stored_sev
            else:
                sev = classify_unit_hpi(unit_hpi)
        else:
            sev = classify_unit_hpi(unit_hpi)

        raw_status = str(raw.get("status", "Pending")).strip()
        if raw_status == "Resolved":
            ui_status = "FIXED"
        elif raw_status == "Dispatched":
            ui_status = "DISPATCHED"
        else:
            ui_status = "PENDING"

        rows.append(
            {
                "id": raw_id,
                "display_id": disp_id,
                "corridor": corridor,
                "road_zone": strip_dashes(str(raw.get("road_zone", "Urban Arterial Road"))),
                "defect_class": defect,
                "category_key": cat_key,
                "hazards_count": int(raw.get("hazard_count", 1)),
                "latitude": round(lat, 6),
                "longitude": round(lon, 6),
                "gps_text": format_gps_text(lat, lon),
                "area_ratio": round(area_ratio, 4),
                "area_pct": round(area_ratio * 100.0, 1),
                "confidence": round(conf, 3),
                "conf_pct": round(conf * 100.0, 1),
                "hpi": unit_hpi,
                "severity": sev,
                "status": ui_status,
                "privacy_blurs": int(raw.get("privacy_redactions", 0)),
                "timestamp_label": format_timestamp_clean(str(raw.get("timestamp", ""))),
            }
        )

    rows.sort(key=lambda r: (r["hpi"], r["area_ratio"]), reverse=True)
    breakdown = [
        {
            "key": item["key"],
            "defect": item["defect"],
            "weight": item["weight"],
            "tone": item["tone"],
            "count": counts_by_cat.get(item["key"], 0),
        }
        for item in CATEGORY_META
    ]
    return {"incidents": rows, "breakdown": breakdown, "total": len(rows)}


def active_engine_label() -> str:
    if torch.cuda.is_available():
        gpu = strip_dashes(torch.cuda.get_device_name(0)).upper()
        return f"YOLOV8 ENSEMBLE CUDA ({gpu})"
    return "YOLOV8 ENSEMBLE LOCAL CPU"


@app.get("/api/health")
def get_health() -> dict[str, Any]:
    return {
        "status": "ok",
        "cuda_available": bool(torch.cuda.is_available()),
        "active_engine": active_engine_label(),
        "loaded_models": [strip_dashes(m) for m in RUNTIME.detector.loaded_model_names],
        "corridors": CORRIDOR_PRESETS,
        "samples": [
            {"key": "highway_pothole", "label": "Highway Pothole", "corridor": "Moshi Alandi Highway Junction"},
            {"key": "cracked_street", "label": "Cracked Street", "corridor": "Alandi Dehu Phata Road"},
            {"key": "dashcam_plate", "label": "Dashcam Plate", "corridor": "MITAOE Main Gate Road Alandi"},
        ],
    }


@app.get("/api/incidents")
def get_incidents() -> dict[str, Any]:
    return serialize_incidents_and_breakdown()


@app.get("/api/incidents/export")
def export_incidents_csv() -> Response:
    df = RUNTIME.hpi_engine.load_incidents()
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="rv_ai_alandi_pune_hazards.csv"'},
    )


@app.post("/api/scan")
async def scan_road_photo(
    sample_key: str = Form(default=""),
    corridor: str = Form(default="Moshi Alandi Highway Junction"),
    conf: float = Form(default=0.25),
    alpha: float = Form(default=0.70),
    traffic_density: float | None = Form(default=None),
    file: UploadFile | None = File(default=None),
) -> dict[str, Any]:
    preset = next(
        (c for c in CORRIDOR_PRESETS if c["name"].lower() == strip_dashes(corridor).lower()),
        CORRIDOR_PRESETS[0],
    )
    lat = float(preset["latitude"])
    lon = float(preset["longitude"])
    road_zone = str(preset["road_zone"])
    td = (
        max(0.10, min(1.00, float(traffic_density)))
        if traffic_density is not None
        else float(preset["traffic_density"])
    )
    alpha_clamped = max(0.10, min(0.95, float(alpha)))
    beta_clamped = round(1.0 - alpha_clamped, 2)
    conf_clamped = max(0.10, min(0.85, float(conf)))

    raw_bgr: np.ndarray | None = None
    exif_used = False
    source_name = "Uploaded Road Photo"

    if file is not None:
        raw_bytes = await file.read()
        if raw_bytes:
            gps = extract_exif_gps(raw_bytes)
            if gps is not None:
                lat = gps["latitude"]
                lon = gps["longitude"]
                exif_used = True
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            raw_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            source_name = strip_dashes(Path(file.filename or "Uploaded Road Photo").stem)

    if raw_bgr is None:
        chosen = SAMPLE_MAP.get(sample_key.strip(), SAMPLE_MAP["highway_pothole"])
        sample_path = SAMPLE_DIR / chosen["file"]
        if not sample_path.exists():
            raise HTTPException(status_code=404, detail="Sample image not found")
        raw_bgr = cv2.imread(str(sample_path))
        source_name = chosen["label"]
        if not corridor.strip():
            matched = next((c for c in CORRIDOR_PRESETS if c["name"] == chosen["corridor"]), preset)
            preset = matched
            lat = float(matched["latitude"])
            lon = float(matched["longitude"])
            road_zone = str(matched["road_zone"])
            if traffic_density is None:
                td = float(matched["traffic_density"])

    if raw_bgr is None or raw_bgr.size == 0:
        raise HTTPException(status_code=400, detail="Invalid or unreadable road image")

    pre_priv = RUNTIME.privacy_filter.apply_privacy_filter(raw_bgr, draw_badges=False)
    det_res = RUNTIME.detector.detect(
        pre_priv["anonymized_image"],
        conf_threshold=conf_clamped,
        tiled_ensemble=True,
    )
    detections = det_res["detections"]
    priv_res = RUNTIME.privacy_filter.apply_privacy_filter(
        raw_bgr,
        draw_badges=True,
        vehicle_boxes=det_res.get("vehicle_boxes"),
        pedestrian_boxes=det_res.get("pedestrian_boxes"),
    )
    masked_bgr = priv_res["anonymized_image"]
    faces_blurred = int(priv_res["faces_blurred"])
    plates_blurred = int(priv_res["plates_blurred"])
    total_blurs = int(priv_res["total_redactions"])

    scene_eval = RUNTIME.hpi_engine.evaluate_scene(
        detections,
        road_zone=road_zone,
        traffic_density=td,
        alpha=alpha_clamped,
        beta=beta_clamped,
    )

    detected_bgr = draw_industrial_detections(
        masked_bgr,
        detections,
        alpha=alpha_clamped,
        traffic_density=td,
    )

    hazards_count = len(detections)
    if hazards_count > 0:
        rel_area = round(
            min(1.0, sum(float(d.get("area_ratio", 0.0)) for d in detections)),
            4,
        )
        s_area = min(1.0, math.sqrt(rel_area / 0.12))
        dom_defect = normalize_defect_name(str(scene_eval.get("dominant_hazard", "Pothole")))
        w_c = CLASS_WEIGHTS.get(dom_defect, 0.60)
        mean_conf = round(
            sum(float(d.get("confidence", 0.0)) for d in detections) / float(hazards_count),
            3,
        )
        top_hpi = round(min(1.0, (alpha_clamped * s_area * w_c) + (beta_clamped * td)), 2)
        severity = classify_unit_hpi(top_hpi)
    else:
        rel_area = 0.0
        dom_defect = "Surface Wear"
        w_c = 0.30
        mean_conf = 0.0
        top_hpi = 0.0
        severity = "LOW"

    return {
        "source_name": source_name,
        "corridor": strip_dashes(preset["name"]),
        "road_zone": strip_dashes(road_zone),
        "latitude": round(lat, 6),
        "longitude": round(lon, 6),
        "gps_text": format_gps_text(lat, lon),
        "exif_gps_used": exif_used,
        "hazards_count": hazards_count,
        "dominant_defect": dom_defect,
        "class_weight": w_c,
        "relative_area": rel_area,
        "area_pct": round(rel_area * 100.0, 1),
        "mean_confidence": mean_conf,
        "conf_pct": round(mean_conf * 100.0, 1),
        "alpha": round(alpha_clamped, 2),
        "beta": beta_clamped,
        "traffic_density": round(td, 2),
        "conf_threshold": round(conf_clamped, 2),
        "top_hpi": top_hpi,
        "severity": severity,
        "privacy_blurs": total_blurs,
        "faces_blurred": faces_blurred,
        "plates_blurred": plates_blurred,
        "active_engine": active_engine_label(),
        "inference_ms": float(det_res["inference_ms"]),
        "detections": [
            {
                "defect_class": normalize_defect_name(str(d.get("hazard_type", "Pothole"))),
                "confidence": round(float(d.get("confidence", 0.0)), 3),
                "area_ratio": round(float(d.get("area_ratio", 0.0)), 4),
                "bbox": [int(round(float(v))) for v in d.get("bbox", [0, 0, 0, 0])],
            }
            for d in detections
        ],
        "images": {
            "detected": encode_base64_jpeg(detected_bgr, quality=90),
            "privacy_masked": encode_base64_jpeg(masked_bgr, quality=88),
            "original": encode_base64_jpeg(raw_bgr, quality=88),
        },
    }


@app.post("/api/incidents")
def create_incident(payload: IncidentCreatePayload) -> dict[str, Any]:
    sev_title = (
        "Critical"
        if payload.severity.upper() == "CRITICAL"
        else "Moderate"
        if payload.severity.upper() == "MODERATE"
        else "Low"
    )
    sla_map = {
        "Critical": "Immediate Dispatch (< 24 Hours)",
        "Moderate": "Priority Repair (48 to 72 Hours)",
        "Low": "Routine Inspection (14 Days)",
    }
    scene_summary = {
        "dominant_hazard": normalize_defect_name(payload.defect_class),
        "hazard_count": max(1, int(payload.hazards_count)),
        "mean_confidence": max(0.0, min(1.0, float(payload.confidence))),
        "total_area_ratio": max(0.0, min(1.0, float(payload.relative_area))),
        "scene_hpi": max(0.01, min(1.0, round(float(payload.hpi), 3))),
        "severity": sev_title,
        "repair_sla": sla_map[sev_title],
    }
    created = RUNTIME.hpi_engine.log_incident(
        location_name=strip_dashes(payload.corridor),
        latitude=payload.latitude,
        longitude=payload.longitude,
        road_zone=payload.road_zone,
        scene_summary=scene_summary,
        privacy_redactions=max(0, int(payload.privacy_blurs)),
        status="Pending",
    )
    bundle = serialize_incidents_and_breakdown()
    created_row = next(
        (r for r in bundle["incidents"] if r["id"] == created["incident_id"]),
        bundle["incidents"][0] if bundle["incidents"] else None,
    )
    return {
        "created": created_row,
        "incidents": bundle["incidents"],
        "breakdown": bundle["breakdown"],
        "total": bundle["total"],
    }


@app.patch("/api/incidents/{incident_id}")
def patch_incident_status(incident_id: str, payload: StatusUpdatePayload) -> dict[str, Any]:
    desired_upper = payload.status.strip().upper()
    csv_status_map = {
        "PENDING": "Pending",
        "DISPATCHED": "Dispatched",
        "FIXED": "Resolved",
        "RESOLVED": "Resolved",
    }
    if desired_upper not in csv_status_map:
        raise HTTPException(status_code=400, detail="Invalid status value")

    df = RUNTIME.hpi_engine.load_incidents()
    if df.empty:
        raise HTTPException(status_code=404, detail="Incident log is empty")

    matched_idx = None
    for idx, row in df.iterrows():
        raw_id = str(row["incident_id"])
        disp_id = format_display_id(raw_id, int(idx) + 101)
        if incident_id in {raw_id, disp_id}:
            matched_idx = idx
            break

    if matched_idx is None:
        raise HTTPException(status_code=404, detail="Incident ID not found")

    df.at[matched_idx, "status"] = csv_status_map[desired_upper]
    RUNTIME.hpi_engine.save_incidents(df)

    bundle = serialize_incidents_and_breakdown()
    target_raw_id = str(df.at[matched_idx, "incident_id"])
    updated_row = next((r for r in bundle["incidents"] if r["id"] == target_raw_id), None)
    return {
        "updated": updated_row,
        "incidents": bundle["incidents"],
        "breakdown": bundle["breakdown"],
        "total": bundle["total"],
    }


@app.get("/")
def root_status() -> PlainTextResponse:
    return PlainTextResponse("R.V AI Local Vision API Active on Port 8000")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
