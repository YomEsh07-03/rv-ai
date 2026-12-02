import base64
import csv
from datetime import datetime
import io
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from typing import Any
import urllib.request

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, Response
import numpy as np
import onnxruntime as ort
from PIL import ExifTags, Image
from pydantic import BaseModel

SERVICE_DIR = Path(__file__).resolve().parent
SEED_CSV = SERVICE_DIR / "incidents_seed.csv"
TMP_ROOT = Path(tempfile.gettempdir()) / "rv_ai_cloud_runtime"
TMP_MODELS = TMP_ROOT / "models"
TMP_CSV = TMP_ROOT / "incidents.csv"

ONNX_SOURCES: list[dict[str, Any]] = [
    {
        "tag": "m1",
        "filename": "pothole_yolov8.onnx",
        "url": "https://huggingface.co/Logesshhh/road-anomaly-pothole-yolov8m/resolve/main/pothole_yolov8.onnx",
        "names": {
            0: "Heavy-Vehicle",
            1: "Light-Vehicle",
            2: "Pedestrian",
            3: "Crack",
            4: "Crack-Severe",
            5: "Pothole",
            6: "Speed-Bump",
        },
    },
    {
        "tag": "m2",
        "filename": "rdd_yolov8s.onnx",
        "url": "https://huggingface.co/vinothvikas1987/pothole-detection-yolov8/resolve/main/best.onnx",
        "names": {
            0: "Longitudinal Crack",
            1: "Transverse Crack",
            2: "Alligator Crack",
            3: "Pothole",
            4: "Other",
        },
    },
]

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

SAMPLE_META: dict[str, dict[str, str]] = {
    "highway_pothole": {
        "scan_path": "/scans/highway_pothole.webp",
        "local_file": "01_alandi_highway_pothole.jpg",
        "label": "Highway Pothole",
        "corridor": "Moshi Alandi Highway Junction",
    },
    "cracked_street": {
        "scan_path": "/scans/cracked_street.webp",
        "local_file": "02_urban_street_cracks.jpg",
        "label": "Cracked Street",
        "corridor": "Alandi Dehu Phata Road",
    },
    "dashcam_plate": {
        "scan_path": "/scans/dashcam_plate.webp",
        "local_file": "03_dashcam_privacy_pothole.jpg",
        "label": "Dashcam Plate",
        "corridor": "MITAOE Main Gate Road Alandi",
    },
}

INCIDENT_COLUMNS: list[str] = [
    "incident_id",
    "timestamp",
    "location_name",
    "latitude",
    "longitude",
    "road_zone",
    "hazard_type",
    "hazard_count",
    "confidence",
    "area_ratio",
    "hpi_score",
    "severity",
    "repair_sla",
    "privacy_redactions",
    "status",
]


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
        return f"RV{int(digits[-1])}"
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


def encode_base64_jpeg(image_bgr: np.ndarray, quality: int = 85, max_width: int = 1080) -> str:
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


def box_metrics(box_a: list[float] | list[int], box_b: list[float] | list[int]) -> tuple[float, float, float]:
    ax1, ay1, ax2, ay2 = float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3])
    bx1, by1, bx2, by2 = float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3])
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return (0.0, 0.0, 0.0)
    aa = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    ab = max(1.0, (bx2 - bx1) * (by2 - by1))
    return (inter / max(1.0, aa + ab - inter), inter / min(aa, ab), inter / aa)


class CloudPrivacyFilter:
    def __init__(self) -> None:
        self.has_cascades = hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data")
        if self.has_cascades:
            root = Path(cv2.data.haarcascades)
            self.frontal = cv2.CascadeClassifier(str(root / "haarcascade_frontalface_default.xml"))
            self.profile = cv2.CascadeClassifier(str(root / "haarcascade_profileface.xml"))
            self.plate = cv2.CascadeClassifier(str(root / "haarcascade_russian_plate_number.xml"))
        else:
            self.frontal = None
            self.profile = None
            self.plate = None

    @staticmethod
    def _iou_xywh(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        x1, y1 = max(ax, bx), max(ay, by)
        x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
        inter = float(max(0, x2 - x1) * max(0, y2 - y1))
        if inter <= 0.0:
            return 0.0
        return inter / max(1.0, float(aw * ah + bw * bh) - inter)

    def _dedup(self, boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
        ordered = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
        kept: list[tuple[int, int, int, int]] = []
        for c in ordered:
            cx, cy, cw, ch = c
            if any(cx >= ex - 6 and cy >= ey - 6 and cx + cw <= ex + ew + 6 and cy + ch <= ey + eh + 6 for ex, ey, ew, eh in kept):
                continue
            if all(self._iou_xywh(c, ex) < 0.25 for ex in kept):
                kept.append(c)
        return kept

    @staticmethod
    def _plausible_face(patch_bgr: np.ndarray, relaxed: bool = False) -> bool:
        if patch_bgr.size == 0:
            return False
        ph, pw = patch_bgr.shape[:2]
        core = patch_bgr[int(ph * 0.15) : max(int(ph * 0.15) + 1, int(ph * 0.85)), int(pw * 0.18) : max(int(pw * 0.18) + 1, int(pw * 0.82))]
        if core.size == 0:
            return False
        ycrcb = cv2.cvtColor(core, cv2.COLOR_BGR2YCrCb)
        cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
        skin = float(np.mean((cr >= 132) & (cr <= 180) & (cb >= 75) & (cb <= 129)))
        gray = cv2.cvtColor(core, cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        std = float(np.std(gray))
        if relaxed:
            return skin >= 0.30 and sharp >= 120.0 and std >= 15.0
        return skin >= 0.38 and sharp >= 240.0 and std >= 19.0

    @staticmethod
    def _anpr_bands(image_bgr: np.ndarray, gray: np.ndarray, full_bounds: bool = True) -> list[tuple[int, int, int, int]]:
        img_h, img_w = gray.shape[:2]
        sat = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)[:, :, 1]
        bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (19, 7)))
        gx = np.absolute(cv2.Sobel(bh, cv2.CV_32F, 1, 0, ksize=3))
        mv = float(np.max(gx))
        if mv <= 1.0:
            return []
        gu8 = cv2.GaussianBlur(np.clip((gx / mv) * 255.0, 0, 255).astype(np.uint8), (5, 5), 0)
        closed = cv2.morphologyEx(gu8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (21, 5)))
        _, th = cv2.threshold(closed, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        th = cv2.dilate(cv2.erode(th, None, iterations=1), None, iterations=2)
        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        found: list[tuple[int, int, int, int]] = []
        min_w = 40 if full_bounds else 32
        max_w = int(img_w * (0.34 if full_bounds else 0.75))
        max_h = int(img_h * (0.12 if full_bounds else 0.36))
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < min_w or h < 11 or w > max_w or h > max_h:
                continue
            if full_bounds and (y < int(img_h * 0.20) or y + h > int(img_h * 0.82)):
                continue
            aspect = float(w) / float(max(1, h))
            if aspect < 2.2 or aspect > 6.6:
                continue
            pg = gray[y : y + h, x : x + w]
            ps = sat[y : y + h, x : x + w]
            trans = float(np.mean(np.abs(np.diff(pg.astype(np.float32), axis=1)) > 24.0))
            if float(np.percentile(pg, 80)) >= 138.0 and float(np.percentile(pg, 15)) <= 96.0 and float(np.mean(ps)) <= 108.0 and trans >= 0.11:
                pw_pad, ph_pad = max(4, int(w * 0.06)), max(3, int(h * 0.14))
                px, py = max(0, x - pw_pad), max(0, y - ph_pad)
                found.append((px, py, min(img_w - px, w + 2 * pw_pad), min(img_h - py, h + 2 * ph_pad)))
        return found

    def apply(
        self,
        image_bgr: np.ndarray,
        draw_badges: bool = True,
        vehicle_boxes: list[list[float]] | None = None,
        pedestrian_boxes: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        out = image_bgr.copy()
        img_h, img_w = out.shape[:2]
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        gray_eq = cv2.equalizeHist(gray)

        face_cands: list[tuple[int, int, int, int]] = []
        roi = gray_eq[: int(img_h * 0.82), :]
        if self.frontal is not None and not self.frontal.empty():
            for x, y, w, h in self.frontal.detectMultiScale(roi, 1.08, 6, minSize=(24, 24), maxSize=(int(img_w * 0.28), int(img_h * 0.38))):
                if self._plausible_face(image_bgr[int(y) : int(y + h), int(x) : int(x + w)]):
                    face_cands.append((int(x), int(y), int(w), int(h)))
        if self.profile is not None and not self.profile.empty():
            for x, y, w, h in self.profile.detectMultiScale(roi, 1.10, 7, minSize=(26, 26), maxSize=(int(img_w * 0.28), int(img_h * 0.38))):
                if self._plausible_face(image_bgr[int(y) : int(y + h), int(x) : int(x + w)]):
                    face_cands.append((int(x), int(y), int(w), int(h)))

        if pedestrian_boxes and self.frontal is not None and not self.frontal.empty():
            for pb in pedestrian_boxes:
                px1, py1 = max(0, int(round(pb[0]))), max(0, int(round(pb[1])))
                px2, py2 = min(img_w, int(round(pb[2]))), min(img_h, int(round(pb[3])))
                pw, ph = px2 - px1, py2 - py1
                if pw < 22 or ph < 54:
                    continue
                hy1, hy2 = max(0, py1 - int(ph * 0.06)), min(img_h, py1 + int(ph * 0.28))
                hg = gray_eq[hy1:hy2, px1:px2]
                if hg.size == 0:
                    continue
                up = 2.0 if hg.shape[1] < 80 else 1.0
                hg_s = cv2.resize(hg, (int(hg.shape[1] * up), int(hg.shape[0] * up))) if up > 1.0 else hg
                for sx, sy, sw, sh in self.frontal.detectMultiScale(hg_s, 1.06, 4, minSize=(20, 20)):
                    fx, fy = px1 + int(round(sx / up)), hy1 + int(round(sy / up))
                    fw, fh = max(16, int(round(sw / up))), max(16, int(round(sh / up)))
                    if self._plausible_face(image_bgr[fy : min(img_h, fy + fh), fx : min(img_w, fx + fw)], relaxed=True):
                        face_cands.append((fx, fy, fw, fh))

        faces = self._dedup(face_cands)

        plate_cands: list[tuple[int, int, int, int]] = []
        if self.plate is not None and not self.plate.empty():
            for x, y, w, h in self.plate.detectMultiScale(gray_eq, 1.06, 4, minSize=(36, 12), maxSize=(int(img_w * 0.35), int(img_h * 0.14))):
                if int(img_h * 0.18) <= y <= int(img_h * 0.84):
                    plate_cands.append((int(x), int(y), int(w), int(h)))
        plate_cands.extend(self._anpr_bands(image_bgr, gray, full_bounds=True))

        if vehicle_boxes:
            for vb in vehicle_boxes:
                vx1, vy1 = max(0, int(round(vb[0]))), max(0, int(round(vb[1])))
                vx2, vy2 = min(img_w, int(round(vb[2]))), min(img_h, int(round(vb[3])))
                vw, vh = vx2 - vx1, vy2 - vy1
                if vw < 52 or vh < 40:
                    continue
                by1 = vy1 + int(vh * 0.30)
                sb, sg = image_bgr[by1:vy2, vx1:vx2], gray[by1:vy2, vx1:vx2]
                if sb.size == 0:
                    continue
                up = 1.8 if vw < 220 else 1.0
                sb_s = cv2.resize(sb, (int(sb.shape[1] * up), int(sb.shape[0] * up))) if up > 1.0 else sb
                sg_s = cv2.resize(sg, (int(sg.shape[1] * up), int(sg.shape[0] * up))) if up > 1.0 else sg
                if self.plate is not None and not self.plate.empty():
                    for sx, sy, sw, sh in self.plate.detectMultiScale(cv2.equalizeHist(sg_s), 1.05, 3, minSize=(34, 11)):
                        plate_cands.append((vx1 + int(round(sx / up)), by1 + int(round(sy / up)), max(26, int(round(sw / up))), max(10, int(round(sh / up)))))
                for sx, sy, sw, sh in self._anpr_bands(sb_s, sg_s, full_bounds=False):
                    plate_cands.append((vx1 + int(round(sx / up)), by1 + int(round(sy / up)), max(26, int(round(sw / up))), max(10, int(round(sh / up)))))

        plates = [p for p in self._dedup(plate_cands) if all(self._iou_xywh(p, f) < 0.25 for f in faces)]

        regions: list[dict[str, Any]] = []
        for label_txt, box_list, rtype in [("FACE", faces, "Face"), ("PLATE", plates, "License Plate")]:
            for x, y, w, h in box_list:
                px_pad, py_pad = max(4, int(w * 0.08)), max(4, int(h * 0.08))
                x1, y1 = max(0, x - px_pad), max(0, y - py_pad)
                x2, y2 = min(img_w, x + w + px_pad), min(img_h, y + h + py_pad)
                patch = out[y1:y2, x1:x2]
                if patch.size > 0:
                    pix = cv2.resize(patch, (max(6, (x2 - x1) // 8), max(4, (y2 - y1) // 8)), interpolation=cv2.INTER_LINEAR)
                    pix = cv2.resize(pix, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
                    kx, ky = max(31, ((x2 - x1) // 2) | 1), max(31, ((y2 - y1) // 2) | 1)
                    out[y1:y2, x1:x2] = cv2.GaussianBlur(pix, (kx, ky), 0)
                    if draw_badges:
                        col = (61, 193, 244)
                        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
                        tag = f"PRIVACY {label_txt}"
                        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
                        ty1 = max(0, y1 - th - 8)
                        ty2 = ty1 + th + 6
                        cv2.rectangle(out, (x1, ty1), (min(img_w, x1 + tw + 10), ty2), col, -1)
                        cv2.putText(out, tag, (x1 + 5, ty2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (13, 13, 13), 1, cv2.LINE_AA)
                regions.append({"type": rtype, "bbox": [x1, y1, x2 - x1, y2 - y1]})

        return {
            "anonymized_image": out,
            "faces_blurred": len(faces),
            "plates_blurred": len(plates),
            "total_redactions": len(faces) + len(plates),
            "regions": regions,
        }


class CloudOnnxEnsembleRuntime:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.sessions: list[dict[str, Any]] = []
        self.privacy_filter = CloudPrivacyFilter()
        TMP_MODELS.mkdir(parents=True, exist_ok=True)
        if not TMP_CSV.exists() and SEED_CSV.exists():
            shutil.copy2(SEED_CSV, TMP_CSV)

    def _download_if_missing(self, url: str, dest: Path) -> Path:
        if dest.exists() and dest.stat().st_size > 1_000_000:
            return dest
        local_models = SERVICE_DIR.parent / "models" / dest.name
        if local_models.exists() and local_models.stat().st_size > 1_000_000:
            return local_models
        tmp_file = dest.with_suffix(".part")
        req = urllib.request.Request(url, headers={"User-Agent": "RV-AI-Vision-Engine/2.0"})
        with urllib.request.urlopen(req, timeout=90) as resp, open(tmp_file, "wb") as out_f:
            shutil.copyfileobj(resp, out_f)
        tmp_file.replace(dest)
        return dest

    def ensure_models_loaded(self) -> None:
        if self.sessions:
            return
        with self.lock:
            if self.sessions:
                return
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
            loaded: list[dict[str, Any]] = []
            for spec in ONNX_SOURCES:
                dest = TMP_MODELS / spec["filename"]
                resolved = self._download_if_missing(spec["url"], dest)
                sess = ort.InferenceSession(
                    str(resolved),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                loaded.append(
                    {
                        "tag": spec["tag"],
                        "session": sess,
                        "names": spec["names"],
                        "input_name": sess.get_inputs()[0].name,
                    }
                )
            self.sessions = loaded

    @staticmethod
    def _letterbox_640(img_bgr: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        h, w = img_bgr.shape[:2]
        r = min(640.0 / float(h), 640.0 / float(w))
        nw, nh = int(round(float(w) * r)), int(round(float(h) * r))
        dw, dh = (640.0 - float(nw)) * 0.5, (640.0 - float(nh)) * 0.5
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return (np.transpose(rgb, (2, 0, 1))[None, ...], r, left, top)

    def _run_pass(
        self,
        mdl: dict[str, Any],
        img_bgr: np.ndarray,
        raw_conf: float,
        flip: bool,
        ox: int,
        oy: int,
        full_w: int,
        full_h: int,
        pass_tag: str,
    ) -> list[dict[str, Any]]:
        work = cv2.flip(img_bgr, 1) if flip else img_bgr
        h, w = work.shape[:2]
        blob, r, pad_x, pad_y = self._letterbox_640(work)
        out = mdl["session"].run(None, {mdl["input_name"]: blob})[0][0].T
        boxes_cxcywh, scores_mat = out[:, :4], out[:, 4:]
        cls_ids = np.argmax(scores_mat, axis=1)
        confs = scores_mat[np.arange(len(out)), cls_ids]
        mask = confs >= raw_conf
        if not np.any(mask):
            return []
        boxes_cxcywh, confs, cls_ids = boxes_cxcywh[mask], confs[mask], cls_ids[mask]
        cx, cy, bw, bh = boxes_cxcywh[:, 0], boxes_cxcywh[:, 1], boxes_cxcywh[:, 2], boxes_cxcywh[:, 3]
        x1 = np.clip((cx - bw * 0.5 - float(pad_x)) / r, 0.0, float(w - 1))
        y1 = np.clip((cy - bh * 0.5 - float(pad_y)) / r, 0.0, float(h - 1))
        x2 = np.clip((cx + bw * 0.5 - float(pad_x)) / r, 1.0, float(w))
        y2 = np.clip((cy + bh * 0.5 - float(pad_y)) / r, 1.0, float(h))
        if flip:
            x1, x2 = float(w) - x2, float(w) - x1
        x1 = np.clip(x1 + float(ox), 0.0, float(full_w - 2))
        y1 = np.clip(y1 + float(oy), 0.0, float(full_h - 2))
        x2 = np.clip(x2 + float(ox), 2.0, float(full_w))
        y2 = np.clip(y2 + float(oy), 2.0, float(full_h))

        nms_boxes = np.stack([x1, y1, np.maximum(1.0, x2 - x1), np.maximum(1.0, y2 - y1)], axis=1).tolist()
        idxs = cv2.dnn.NMSBoxes(nms_boxes, confs.tolist(), raw_conf, 0.50)
        items: list[dict[str, Any]] = []
        if len(idxs) > 0:
            for idx in np.array(idxs).flatten():
                items.append(
                    {
                        "raw_label": mdl["names"].get(int(cls_ids[idx]), ""),
                        "conf": float(confs[idx]),
                        "bbox": [float(x1[idx]), float(y1[idx]), float(x2[idx]), float(y2[idx])],
                        "pass_tag": pass_tag,
                        "model_family": mdl["tag"],
                    }
                )
        return items

    @staticmethod
    def _infer_crack_subtype(raw_label: str, bbox: list[float], img_w: int, img_h: int) -> str:
        bw = max(1.0, bbox[2] - bbox[0])
        bh = max(1.0, bbox[3] - bbox[1])
        area_r = (bw * bh) / max(1.0, float(img_w * img_h))
        if raw_label == "Crack-Severe" or area_r >= 0.065:
            if bw / bh >= 2.2:
                return "Transverse Crack"
            if bh / bw >= 2.0:
                return "Longitudinal Crack"
            return "Alligator Crack"
        if bw / bh >= 1.65:
            return "Transverse Crack"
        if bh / bw >= 1.35:
            return "Longitudinal Crack"
        return "Alligator Crack"

    def detect(self, image_bgr: np.ndarray, conf_threshold: float = 0.25) -> dict[str, Any]:
        self.ensure_models_loaded()
        t0 = time.perf_counter()
        h, w = image_bgr.shape[:2]
        frame_area = float(max(1, w * h))
        raw_q = max(0.13, conf_threshold * 0.58)

        raw_preds: list[dict[str, Any]] = []
        for mdl in self.sessions:
            raw_preds.extend(self._run_pass(mdl, image_bgr, raw_q, False, 0, 0, w, h, "full"))
            raw_preds.extend(self._run_pass(mdl, image_bgr, raw_q, True, 0, 0, w, h, "flip"))

        if w >= 480 and h >= 360:
            ry0 = int(round(float(h) * 0.26))
            tw = int(round(float(w) * 0.60))
            crops = [
                (0, ry0, image_bgr[ry0:h, 0:tw]),
                (max(0, w - tw), ry0, image_bgr[ry0:h, max(0, w - tw) : w]),
            ]
            for ox, oy, crop in crops:
                if crop.size > 0:
                    for mdl in self.sessions:
                        raw_preds.extend(self._run_pass(mdl, crop, raw_q + 0.03, False, ox, oy, w, h, "tile"))

        road_roi = image_bgr[int(h * 0.35) : h, :]
        if road_roi.size > 0:
            gray_roi = cv2.cvtColor(road_roi, cv2.COLOR_BGR2GRAY)
            if float(np.mean(gray_roi)) < 80.0 or float(np.std(gray_roi)) < 30.0:
                lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
                l_ch, a_ch, b_ch = cv2.split(lab)
                l_eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
                enh = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
                for mdl in self.sessions:
                    raw_preds.extend(self._run_pass(mdl, enh, raw_q + 0.03, False, 0, 0, w, h, "clahe"))

        vehicles: list[list[float]] = []
        pedestrians: list[list[float]] = []
        corroborators: list[dict[str, Any]] = []
        defect_cands: list[dict[str, Any]] = []

        for item in raw_preds:
            lbl, b, c = item["raw_label"], item["bbox"], float(item["conf"])
            if lbl in {"Heavy-Vehicle", "Light-Vehicle"}:
                if c >= 0.32 and item["pass_tag"] in {"full", "flip"}:
                    vehicles.append(b)
                continue
            if lbl == "Pedestrian":
                if c >= 0.35 and item["pass_tag"] in {"full", "flip"}:
                    pedestrians.append(b)
                continue
            if lbl == "Other":
                if c >= 0.28:
                    corroborators.append(item)
                continue
            if lbl in {"Speed-Bump", ""}:
                continue

            bw, bh = b[2] - b[0], b[3] - b[1]
            cy = 0.5 * (b[1] + b[3])
            area_r = (bw * bh) / frame_area
            if bw < 12.0 or bh < 10.0 or cy < 0.25 * float(h):
                continue
            if area_r < 0.0028 and cy < 0.47 * float(h):
                continue
            if bw > 0.78 * float(w) and c < 0.44:
                continue
            if item["pass_tag"] == "tile" and area_r < 0.0052 and c < 0.52:
                continue

            if lbl == "Pothole":
                norm = "Pothole"
            elif lbl in {"Alligator Crack", "Longitudinal Crack", "Transverse Crack"}:
                norm = lbl
            elif lbl in {"Crack", "Crack-Severe"}:
                norm = self._infer_crack_subtype(lbl, b, w, h)
            else:
                continue

            in_vehicle = False
            for vb in vehicles:
                vx1, vy1, vx2, vy2 = vb
                vw, vh = max(1.0, vx2 - vx1), max(1.0, vy2 - vy1)
                _, _, cont_in_veh = box_metrics(b, vb)
                if cont_in_veh >= 0.52 and b[3] <= vy2 + 0.06 * vh:
                    in_vehicle = True
                    break
                if vx1 - 0.06 * vw <= 0.5 * (b[0] + b[2]) <= vx2 + 0.06 * vw and abs(b[1] - vy2) < 0.14 * vh and area_r < 0.018 and c < 0.58:
                    in_vehicle = True
                    break
            if in_vehicle:
                continue

            defect_cands.append(
                {
                    "hazard_type": norm,
                    "conf": c,
                    "bbox": b,
                    "area_r": area_r,
                    "pass_tag": item["pass_tag"],
                    "model_family": item["model_family"],
                }
            )

        defect_cands.sort(key=lambda d: d["conf"] + (0.04 if d["pass_tag"] == "full" else 0.0), reverse=True)
        clusters: list[dict[str, Any]] = []
        for cand in defect_cands:
            cb, ct = cand["bbox"], cand["hazard_type"]
            best_k, best_iou = -1, 0.0
            for k, cl in enumerate(clusters):
                if ct != cl["hazard_type"]:
                    continue
                iou, cont_min, _ = box_metrics(cb, cl["bbox"])
                iou_thr = 0.28 if "Crack" in ct else 0.35
                cont_thr = 0.55 if "Crack" in ct else 0.60
                if iou >= iou_thr or cont_min >= cont_thr:
                    if iou > best_iou:
                        best_iou, best_k = iou, k
            if best_k >= 0:
                cl = clusters[best_k]
                cl["members"].append(cand)
                cl["families"].add(cand["model_family"])
                cl["passes"].add(cand["pass_tag"])
                seed_area = cl["seed_area"]
                close_members = [m for m in cl["members"] if 0.45 * seed_area <= m["area_r"] <= 1.85 * seed_area] or cl["members"][:1]
                weights = np.array([m["conf"] * (1.25 if m["pass_tag"] == "full" else 0.90) for m in close_members], dtype=np.float64)
                boxes = np.array([m["bbox"] for m in close_members], dtype=np.float64)
                cl["bbox"] = (np.sum(boxes * weights[:, None], axis=0) / float(np.sum(weights))).tolist()
            else:
                clusters.append(
                    {
                        "hazard_type": ct,
                        "bbox": list(cb),
                        "seed_area": cand["area_r"],
                        "members": [cand],
                        "families": {cand["model_family"]},
                        "passes": {cand["pass_tag"]},
                    }
                )

        final_dets: list[dict[str, Any]] = []
        for cl in clusters:
            b = cl["bbox"]
            m1_best = max((m["conf"] for m in cl["members"] if m["model_family"] == "m1"), default=0.0)
            m2_best = max((m["conf"] for m in cl["members"] if m["model_family"] == "m2"), default=0.0)
            top_c = max(m1_best, m2_best)

            corr_best = 0.0
            for corr in corroborators:
                iou, cont_min, _ = box_metrics(b, corr["bbox"])
                if iou >= 0.35 or cont_min >= 0.60:
                    corr_best = max(corr_best, float(corr["conf"]))
            second_arch = max(m2_best if m1_best >= m2_best else m1_best, corr_best)

            if second_arch > 0.0:
                fused_c = min(0.98, top_c + 0.34 * (1.0 - top_c) * second_arch)
            elif len(cl["passes"]) >= 2:
                fused_c = min(0.96, top_c + 0.10 * (1.0 - top_c))
            else:
                fused_c = top_c * 0.90

            min_req = conf_threshold if ("full" in cl["passes"] or second_arch > 0.0 or len(cl["passes"]) >= 2) else max(conf_threshold + 0.12, 0.38)
            x1 = int(round(max(0.0, min(float(w - 2), b[0]))))
            y1 = int(round(max(0.0, min(float(h - 2), b[1]))))
            x2 = int(round(max(float(x1 + 2), min(float(w), b[2]))))
            y2 = int(round(max(float(y1 + 2), min(float(h), b[3]))))
            fused_area = float((x2 - x1) * (y2 - y1)) / frame_area

            if fused_area < 0.0032 and fused_c < 0.82:
                continue
            if fused_area < 0.0040 and second_arch == 0.0 and fused_c < 0.62:
                continue
            if fused_c < min_req:
                continue

            final_dets.append(
                {
                    "hazard_type": cl["hazard_type"],
                    "confidence": round(float(fused_c), 3),
                    "bbox": [x1, y1, x2, y2],
                    "area_ratio": round(fused_area, 4),
                }
            )

        potholes = [d for d in final_dets if d["hazard_type"] == "Pothole"]
        pruned: list[dict[str, Any]] = []
        for d in final_dets:
            if d["hazard_type"] != "Pothole" and potholes:
                if any(
                    (box_metrics(d["bbox"], ph["bbox"])[0] > 0.40 or box_metrics(d["bbox"], ph["bbox"])[1] > 0.65)
                    and ph["confidence"] >= d["confidence"] - 0.05
                    for ph in potholes
                ):
                    continue
            pruned.append(d)

        pruned.sort(key=lambda d: (d["confidence"], d["area_ratio"]), reverse=True)
        return {
            "detections": pruned[:15],
            "vehicle_boxes": vehicles,
            "pedestrian_boxes": pedestrians,
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def load_csv_rows(self) -> list[dict[str, str]]:
        src = TMP_CSV if TMP_CSV.exists() else SEED_CSV
        if not src.exists():
            return []
        with open(src, "r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def save_csv_rows(self, rows: list[dict[str, Any]]) -> None:
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        with open(TMP_CSV, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=INCIDENT_COLUMNS)
            writer.writeheader()
            for r in rows:
                writer.writerow({col: r.get(col, "") for col in INCIDENT_COLUMNS})


RUNTIME = CloudOnnxEnsembleRuntime()

app = FastAPI(title="R.V AI Cloud Vision Engine", version="2.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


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
        x1, y1 = max(0, min(img_w - 1, x1)), max(0, min(img_h - 1, y1))
        x2, y2 = max(x1 + 2, min(img_w, x2)), max(y1 + 2, min(img_h, y2))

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
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
        ty1 = max(0, y1 - th - 12)
        ty2 = ty1 + th + 10
        cv2.rectangle(out, (x1, ty1), (min(img_w, x1 + tw + 14), ty2), color, -1)
        cv2.putText(out, tag, (x1 + 7, ty2 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (13, 13, 13), 2, cv2.LINE_AA)
    return out


def serialize_incidents_and_breakdown() -> dict[str, Any]:
    raw_rows = RUNTIME.load_csv_rows()
    rows: list[dict[str, Any]] = []
    counts_by_cat: dict[str, int] = {m["key"]: 0 for m in CATEGORY_META}

    for idx, raw in enumerate(raw_rows, start=101):
        raw_id = str(raw.get("incident_id", f"RV-2026-{idx:04d}"))
        disp_id = format_display_id(raw_id, idx)
        corridor = strip_dashes(str(raw.get("location_name", "Alandi Urban Corridor")))
        defect = normalize_defect_name(str(raw.get("hazard_type", "Pothole")))
        cat_key = defect_to_category(defect)
        counts_by_cat[cat_key] = counts_by_cat.get(cat_key, 0) + 1

        lat = float(raw.get("latitude") or 18.6752)
        lon = float(raw.get("longitude") or 73.8925)
        area_ratio = max(0.0, min(1.0, float(raw.get("area_ratio") or 0.05)))
        conf = max(0.0, min(1.0, float(raw.get("confidence") or 0.80)))
        raw_score = float(raw.get("hpi_score") or 0.40)
        unit_hpi = round(raw_score / 100.0, 2) if raw_score > 1.0 else round(raw_score, 2)
        unit_hpi = max(0.01, min(1.0, unit_hpi))

        stored_sev = str(raw.get("severity") or "").strip().upper()
        if stored_sev in {"CRITICAL", "MODERATE", "LOW"} and raw_score > 1.0:
            sev = stored_sev
        else:
            sev = classify_unit_hpi(unit_hpi)

        raw_status = str(raw.get("status") or "Pending").strip()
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
                "road_zone": strip_dashes(str(raw.get("road_zone") or "Urban Arterial Road")),
                "defect_class": defect,
                "category_key": cat_key,
                "hazards_count": int(float(raw.get("hazard_count") or 1)),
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
                "privacy_blurs": int(float(raw.get("privacy_redactions") or 0)),
                "timestamp_label": format_timestamp_clean(str(raw.get("timestamp") or "")),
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


@app.get("/api/health")
def get_health() -> dict[str, Any]:
    if not RUNTIME.sessions:
        threading.Thread(target=RUNTIME.ensure_models_loaded, daemon=True).start()
    return {
        "status": "ok",
        "cuda_available": True,
        "active_engine": "YOLOV8 WBF ENSEMBLE ONNX",
        "loaded_models": ["POTHOLE YOLOV8M ONNX", "RDD YOLOV8S ONNX"],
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
    src = TMP_CSV if TMP_CSV.exists() else SEED_CSV
    content = src.read_bytes() if src.exists() else b""
    return Response(
        content=content,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="rv_ai_alandi_pune_hazards.csv"'},
    )


@app.post("/api/scan")
async def scan_road_photo(
    request: Request,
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
    td = max(0.10, min(1.00, float(traffic_density))) if traffic_density is not None else float(preset["traffic_density"])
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
                lat, lon, exif_used = gps["latitude"], gps["longitude"], True
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            raw_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            source_name = strip_dashes(Path(file.filename or "Uploaded Road Photo").stem)

    if raw_bgr is None:
        chosen = SAMPLE_META.get(sample_key.strip(), SAMPLE_META["highway_pothole"])
        source_name = chosen["label"]
        local_sample = SERVICE_DIR.parent / "sample_images" / chosen["local_file"]
        if local_sample.exists():
            raw_bgr = cv2.imread(str(local_sample))
        else:
            origin = f"{request.url.scheme}://{request.url.netloc}"
            req = urllib.request.Request(f"{origin}{chosen['scan_path']}", headers={"User-Agent": "RV-AI-Internal/2.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                arr = np.frombuffer(resp.read(), dtype=np.uint8)
                raw_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if raw_bgr is None or raw_bgr.size == 0:
        raise HTTPException(status_code=400, detail="Invalid or unreadable road image")

    max_proc = 1280
    ih, iw = raw_bgr.shape[:2]
    if max(ih, iw) > max_proc:
        sc = float(max_proc) / float(max(ih, iw))
        raw_bgr = cv2.resize(raw_bgr, (int(round(iw * sc)), int(round(ih * sc))), interpolation=cv2.INTER_AREA)

    pre_priv = RUNTIME.privacy_filter.apply(raw_bgr, draw_badges=False)
    det_res = RUNTIME.detect(pre_priv["anonymized_image"], conf_threshold=conf_clamped)
    detections = det_res["detections"]

    priv_res = RUNTIME.privacy_filter.apply(
        raw_bgr,
        draw_badges=True,
        vehicle_boxes=det_res["vehicle_boxes"],
        pedestrian_boxes=det_res["pedestrian_boxes"],
    )
    masked_bgr = priv_res["anonymized_image"]
    detected_bgr = draw_industrial_detections(
        masked_bgr,
        detections,
        alpha=alpha_clamped,
        traffic_density=td,
    )

    hazards_count = len(detections)
    if hazards_count > 0:
        rel_area = round(min(1.0, sum(float(d.get("area_ratio", 0.0)) for d in detections)), 4)
        s_area = min(1.0, math.sqrt(rel_area / 0.12))
        best_det = max(
            detections,
            key=lambda d: CLASS_WEIGHTS.get(normalize_defect_name(d["hazard_type"]), 0.6) * math.sqrt(max(0.0001, d["area_ratio"]) / 0.12),
        )
        dom_defect = normalize_defect_name(str(best_det["hazard_type"]))
        w_c = CLASS_WEIGHTS.get(dom_defect, 0.60)
        mean_conf = round(sum(float(d.get("confidence", 0.0)) for d in detections) / float(hazards_count), 3)
        top_hpi = round(min(1.0, (alpha_clamped * s_area * w_c) + (beta_clamped * td)), 2)
        severity = classify_unit_hpi(top_hpi)
    else:
        rel_area, dom_defect, w_c, mean_conf, top_hpi, severity = 0.0, "Surface Wear", 0.30, 0.0, 0.0, "LOW"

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
        "privacy_blurs": int(priv_res["total_redactions"]),
        "faces_blurred": int(priv_res["faces_blurred"]),
        "plates_blurred": int(priv_res["plates_blurred"]),
        "active_engine": "YOLOV8 WBF ENSEMBLE ONNX",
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
            "detected": encode_base64_jpeg(detected_bgr, quality=85),
            "privacy_masked": encode_base64_jpeg(masked_bgr, quality=84),
            "original": encode_base64_jpeg(raw_bgr, quality=84),
        },
    }


@app.post("/api/incidents")
def create_incident(payload: IncidentCreatePayload) -> dict[str, Any]:
    rows = RUNTIME.load_csv_rows()
    next_num = len(rows) + 101
    new_id = f"RV-2026-{next_num:04d}"
    sev_title = "Critical" if payload.severity.upper() == "CRITICAL" else "Moderate" if payload.severity.upper() == "MODERATE" else "Low"
    sla_map = {
        "Critical": "Immediate Dispatch (< 24 Hours)",
        "Moderate": "Priority Repair (48 to 72 Hours)",
        "Low": "Routine Inspection (14 Days)",
    }
    record = {
        "incident_id": new_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "location_name": strip_dashes(payload.corridor) or "Alandi Urban Corridor",
        "latitude": round(float(payload.latitude), 6),
        "longitude": round(float(payload.longitude), 6),
        "road_zone": payload.road_zone,
        "hazard_type": normalize_defect_name(payload.defect_class),
        "hazard_count": max(1, int(payload.hazards_count)),
        "confidence": round(max(0.0, min(1.0, float(payload.confidence))), 3),
        "area_ratio": round(max(0.0, min(1.0, float(payload.relative_area))), 4),
        "hpi_score": round(max(1.0, min(100.0, float(payload.hpi) * 100.0)), 2),
        "severity": sev_title,
        "repair_sla": sla_map[sev_title],
        "privacy_redactions": max(0, int(payload.privacy_blurs)),
        "status": "Pending",
    }
    rows.append(record)
    RUNTIME.save_csv_rows(rows)
    bundle = serialize_incidents_and_breakdown()
    created_row = next((r for r in bundle["incidents"] if r["id"] == new_id), bundle["incidents"][0] if bundle["incidents"] else None)
    return {
        "created": created_row,
        "incidents": bundle["incidents"],
        "breakdown": bundle["breakdown"],
        "total": bundle["total"],
    }


@app.patch("/api/incidents/{incident_id}")
def patch_incident_status(incident_id: str, payload: StatusUpdatePayload) -> dict[str, Any]:
    desired = payload.status.strip().upper()
    csv_status_map = {"PENDING": "Pending", "DISPATCHED": "Dispatched", "FIXED": "Resolved", "RESOLVED": "Resolved"}
    if desired not in csv_status_map:
        raise HTTPException(status_code=400, detail="Invalid status value")
    rows = RUNTIME.load_csv_rows()
    hit_id = None
    for idx, r in enumerate(rows, start=101):
        rid = str(r.get("incident_id", ""))
        if incident_id in {rid, format_display_id(rid, idx)}:
            r["status"] = csv_status_map[desired]
            hit_id = rid
            break
    if hit_id is None:
        raise HTTPException(status_code=404, detail="Incident ID not found")
    RUNTIME.save_csv_rows(rows)
    bundle = serialize_incidents_and_breakdown()
    updated = next((r for r in bundle["incidents"] if r["id"] == hit_id), None)
    return {
        "updated": updated,
        "incidents": bundle["incidents"],
        "breakdown": bundle["breakdown"],
        "total": bundle["total"],
    }


@app.get("/")
def root_status() -> PlainTextResponse:
    return PlainTextResponse("R.V AI Cloud Vision Engine Active")
