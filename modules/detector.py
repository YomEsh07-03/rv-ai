import math
from pathlib import Path
import time
from typing import Any
import cv2
import numpy as np
import torch
from ultralytics import YOLO


class RoadDefectDetector:
    DEFECT_CLASS_IDS: dict[str, int] = {
        "Pothole": 0,
        "Longitudinal Crack": 1,
        "Transverse Crack": 2,
        "Alligator Crack": 3,
        "Structural Crack": 4,
    }

    IGNORED_RAW_LABELS: set[str] = {
        "speed-bump",
        "speed bump",
        "car",
        "truck",
        "bus",
        "person",
        "motorcycle",
        "bicycle",
        "traffic light",
        "stop sign",
    }

    LABEL_NORMALIZATION_MAP: dict[str, str] = {
        "pothole": "Pothole",
        "potholes": "Pothole",
        "d40": "Pothole",
        "alligator crack": "Alligator Crack",
        "alligator-crack": "Alligator Crack",
        "alligator cracking": "Alligator Crack",
        "d20": "Alligator Crack",
        "longitudinal crack": "Longitudinal Crack",
        "longitudinal-crack": "Longitudinal Crack",
        "d00": "Longitudinal Crack",
        "transverse crack": "Transverse Crack",
        "transverse-crack": "Transverse Crack",
        "d10": "Transverse Crack",
        "crack": "Structural Crack",
        "crack-severe": "Structural Crack",
        "structural crack": "Structural Crack",
    }

    SEVERITY_COLORS_BGR: dict[str, tuple[int, int, int]] = {
        "Critical": (68, 68, 239),
        "Moderate": (11, 158, 245),
        "Low": (129, 185, 16),
    }

    CLASS_FALLBACK_BGR: dict[str, tuple[int, int, int]] = {
        "Pothole": (68, 68, 239),
        "Alligator Crack": (40, 115, 245),
        "Structural Crack": (11, 158, 245),
        "Transverse Crack": (20, 175, 245),
        "Longitudinal Crack": (129, 185, 16),
    }

    QUICK_TYPE_WEIGHTS: dict[str, float] = {
        "Pothole": 1.00,
        "Alligator Crack": 0.82,
        "Structural Crack": 0.72,
        "Transverse Crack": 0.62,
        "Longitudinal Crack": 0.55,
    }

    def __init__(
        self,
        model_path: str | Path | None = None,
        conf_threshold: float = 0.25,
    ) -> None:
        self.root_dir = Path(__file__).resolve().parent.parent
        self.models_dir = self.root_dir / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.conf_threshold = float(conf_threshold)

        if torch.cuda.is_available():
            self.device = "cuda:0"
            self.use_half = True
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = round(
                torch.cuda.get_device_properties(0).total_memory / float(1024 ** 3), 1
            )
            self.device_label = f"{gpu_name} ({vram_gb} GB VRAM, CUDA FP16)"
            accel_suffix = "CUDA"
        else:
            self.device = "cpu"
            self.use_half = False
            self.device_label = "CPU Execution"
            accel_suffix = "CPU"

        ensemble_files = self._resolve_ensemble_paths(model_path)
        self.models: list[YOLO] = []
        self.loaded_model_names: list[str] = []

        for w_path in ensemble_files:
            try:
                loaded = YOLO(str(w_path))
                self.models.append(loaded)
                self.loaded_model_names.append(w_path.name)
            except Exception:
                continue

        if not self.models:
            fallback = self.models_dir / "yolov8n.pt"
            self.models.append(YOLO(str(fallback)))
            self.loaded_model_names.append(fallback.name)

        self.weights_path = ensemble_files[0] if ensemble_files else (self.models_dir / "best.pt")
        self.is_custom_road_model = self._verify_road_classes()

        if len(self.models) >= 2:
            self.engine_badge = f"YOLOv8 Triple WBF Ensemble ({accel_suffix})"
        elif "yolov8m" in self.loaded_model_names[0].lower() or self.loaded_model_names[0] == "best.pt":
            self.engine_badge = f"YOLOv8m ({accel_suffix})"
        elif "yolov8s" in self.loaded_model_names[0].lower():
            self.engine_badge = f"YOLOv8s ({accel_suffix})"
        else:
            self.engine_badge = f"YOLOv8 ({accel_suffix})"

    def _resolve_ensemble_paths(self, model_path: str | Path | None) -> list[Path]:
        primary_m = self.models_dir / "pothole_yolov8m.pt"
        secondary_rdd = self.models_dir / "rdd_yolov8s.pt"
        specialist = self.models_dir / "pothole_specialist.pt"
        best_pt = self.models_dir / "best.pt"

        requested: Path | None = None
        if model_path is not None:
            cand = Path(model_path)
            if not cand.is_absolute():
                cand = self.root_dir / cand
            if cand.exists() and cand.is_file():
                requested = cand

        is_default_best = requested is None or requested.name == "best.pt"
        selected: list[Path] = []

        if is_default_best:
            for candidate in [primary_m, secondary_rdd, specialist]:
                if candidate.exists() and candidate.stat().st_size > 100_000:
                    selected.append(candidate)
                if len(selected) >= 3:
                    break
            if not selected and best_pt.exists():
                selected.append(best_pt)
        elif requested is not None:
            selected.append(requested)
            for candidate in [secondary_rdd, primary_m, specialist]:
                if candidate.exists() and candidate.name not in {p.name for p in selected}:
                    selected.append(candidate)
                if len(selected) >= 3:
                    break

        return selected

    def _verify_road_classes(self) -> bool:
        for mdl in self.models:
            names_map = getattr(mdl, "names", {})
            raw_vals = names_map.values() if isinstance(names_map, dict) else names_map
            for val in raw_vals:
                norm = self._normalize_class_name(str(val))
                if norm is not None:
                    return True
        return False

    @classmethod
    def _normalize_class_name(cls, raw_label: str) -> str | None:
        cleaned = raw_label.strip().lower()
        if cleaned in cls.IGNORED_RAW_LABELS or cleaned in {"heavy-vehicle", "light-vehicle", "pedestrian", "other"}:
            return None
        if cleaned in cls.LABEL_NORMALIZATION_MAP:
            return cls.LABEL_NORMALIZATION_MAP[cleaned]
        if "pothole" in cleaned:
            return "Pothole"
        if "alligator" in cleaned:
            return "Alligator Crack"
        if "longitudinal" in cleaned:
            return "Longitudinal Crack"
        if "transverse" in cleaned:
            return "Transverse Crack"
        if "crack" in cleaned:
            return "Structural Crack"
        return None

    @staticmethod
    def _infer_crack_subtype(raw_label: str, bbox: list[float], img_w: int, img_h: int) -> str:
        bw = max(1.0, float(bbox[2] - bbox[0]))
        bh = max(1.0, float(bbox[3] - bbox[1]))
        area_r = (bw * bh) / max(1.0, float(img_w * img_h))
        low = raw_label.strip().lower()
        if "severe" in low or area_r >= 0.065:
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

    @staticmethod
    def _box_metrics(
        box_a: list[float] | list[int], box_b: list[float] | list[int]
    ) -> tuple[float, float, float]:
        ax1, ay1, ax2, ay2 = float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3])
        bx1, by1, bx2, by2 = float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3])
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0.0:
            return (0.0, 0.0, 0.0)
        area_a = max((ax2 - ax1) * (ay2 - ay1), 1.0)
        area_b = max((bx2 - bx1) * (by2 - by1), 1.0)
        union = area_a + area_b - inter
        iou = inter / max(union, 1.0)
        containment_min = inter / max(min(area_a, area_b), 1.0)
        containment_a = inter / area_a
        return (iou, containment_min, containment_a)

    def _collect_raw_pass(
        self,
        results_list: list[Any],
        offsets: list[tuple[int, int]],
        img_w: int,
        img_h: int,
        source_pass: str,
        model_idx: int,
        flipped: bool = False,
    ) -> list[dict[str, Any]]:
        collected: list[dict[str, Any]] = []
        for res, (ox, oy) in zip(results_list, offsets):
            if res.boxes is None or len(res.boxes) == 0:
                continue
            names_map = res.names
            xyxy_arr = res.boxes.xyxy.detach().cpu().numpy()
            conf_arr = res.boxes.conf.detach().cpu().numpy()
            cls_arr = res.boxes.cls.detach().cpu().numpy().astype(int)
            orig_h, orig_w = res.orig_shape

            for coords, conf_val, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
                raw_name = str(names_map.get(int(cls_id), "")).strip()
                c0, c1, c2, c3 = float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3])
                if flipped:
                    c0, c2 = float(orig_w) - c2, float(orig_w) - c0

                x1 = max(0.0, min(float(img_w - 2), c0 + float(ox)))
                y1 = max(0.0, min(float(img_h - 2), c1 + float(oy)))
                x2 = max(x1 + 2.0, min(float(img_w), c2 + float(ox)))
                y2 = max(y1 + 2.0, min(float(img_h), c3 + float(oy)))

                collected.append(
                    {
                        "raw_label": raw_name,
                        "conf": float(conf_val),
                        "bbox": [x1, y1, x2, y2],
                        "pass_tag": source_pass,
                        "model_idx": model_idx,
                    }
                )
        return collected

    def _wbf_fuse_and_filter(
        self,
        raw_preds: list[dict[str, Any]],
        img_w: int,
        img_h: int,
        active_conf: float,
    ) -> tuple[list[dict[str, Any]], list[list[float]], list[list[float]]]:
        frame_area = float(max(img_w * img_h, 1))
        vehicles: list[list[float]] = []
        pedestrians: list[list[float]] = []
        corroborators: list[dict[str, Any]] = []
        defect_cands: list[dict[str, Any]] = []

        for item in raw_preds:
            raw_low = item["raw_label"].lower()
            b = item["bbox"]
            c = float(item["conf"])

            if raw_low in {"heavy-vehicle", "light-vehicle"}:
                if c >= 0.32 and item["pass_tag"] in {"full", "flip"}:
                    vehicles.append(b)
                continue
            if raw_low == "pedestrian":
                if c >= 0.35 and item["pass_tag"] in {"full", "flip"}:
                    pedestrians.append(b)
                continue
            if raw_low == "other":
                if c >= 0.28:
                    corroborators.append(item)
                continue
            if raw_low in self.IGNORED_RAW_LABELS or not raw_low:
                continue

            bw = b[2] - b[0]
            bh = b[3] - b[1]
            cy = 0.5 * (b[1] + b[3])
            area_r = (bw * bh) / frame_area

            if bw < 12.0 or bh < 10.0 or cy < 0.25 * float(img_h):
                continue
            if area_r < 0.0028 and cy < 0.47 * float(img_h):
                continue
            if bw > 0.78 * float(img_w) and c < 0.44:
                continue
            if item["pass_tag"] == "tile" and area_r < 0.0052 and c < 0.52:
                continue

            norm_name = self._normalize_class_name(item["raw_label"])
            if norm_name is None:
                continue
            if norm_name == "Structural Crack":
                norm_name = self._infer_crack_subtype(item["raw_label"], b, img_w, img_h)

            in_vehicle = False
            for vb in vehicles:
                vx1, vy1, vx2, vy2 = vb
                vw = max(1.0, vx2 - vx1)
                vh = max(1.0, vy2 - vy1)
                _, _, cont_in_veh = self._box_metrics(b, vb)
                if cont_in_veh >= 0.52 and b[3] <= vy2 + 0.06 * vh:
                    in_vehicle = True
                    break
                if (
                    vx1 - 0.06 * vw <= 0.5 * (b[0] + b[2]) <= vx2 + 0.06 * vw
                    and abs(b[1] - vy2) < 0.14 * vh
                    and area_r < 0.018
                    and c < 0.58
                ):
                    in_vehicle = True
                    break
            if in_vehicle:
                continue

            defect_cands.append(
                {
                    "hazard_type": norm_name,
                    "conf": c,
                    "bbox": b,
                    "area_r": area_r,
                    "pass_tag": item["pass_tag"],
                    "model_idx": int(item["model_idx"]),
                }
            )

        defect_cands.sort(
            key=lambda d: d["conf"] + (0.04 if d["pass_tag"] == "full" else 0.0),
            reverse=True,
        )

        clusters: list[dict[str, Any]] = []
        for cand in defect_cands:
            cb = cand["bbox"]
            ct = cand["hazard_type"]
            best_k = -1
            best_iou = 0.0
            for k, cl in enumerate(clusters):
                if ct != cl["hazard_type"]:
                    continue
                iou, cont_min, _ = self._box_metrics(cb, cl["bbox"])
                iou_thr = 0.28 if "Crack" in ct else 0.35
                cont_thr = 0.55 if "Crack" in ct else 0.60
                if iou >= iou_thr or cont_min >= cont_thr:
                    if iou > best_iou:
                        best_iou = iou
                        best_k = k

            if best_k >= 0:
                cl = clusters[best_k]
                cl["members"].append(cand)
                cl["models"].add(cand["model_idx"])
                cl["passes"].add(cand["pass_tag"])
                seed_area = cl["seed_area"]
                close_members = [
                    m for m in cl["members"] if 0.45 * seed_area <= m["area_r"] <= 1.85 * seed_area
                ] or cl["members"][:1]
                weights = np.array(
                    [m["conf"] * (1.25 if m["pass_tag"] == "full" else 0.90) for m in close_members],
                    dtype=np.float64,
                )
                boxes = np.array([m["bbox"] for m in close_members], dtype=np.float64)
                cl["bbox"] = (np.sum(boxes * weights[:, None], axis=0) / float(np.sum(weights))).tolist()
            else:
                clusters.append(
                    {
                        "hazard_type": ct,
                        "bbox": list(cb),
                        "seed_area": cand["area_r"],
                        "members": [cand],
                        "models": {cand["model_idx"]},
                        "passes": {cand["pass_tag"]},
                    }
                )

        fused_list: list[dict[str, Any]] = []
        for cl in clusters:
            b = cl["bbox"]
            by_model: dict[int, float] = {}
            for m in cl["members"]:
                mid = m["model_idx"]
                by_model[mid] = max(by_model.get(mid, 0.0), float(m["conf"]))

            sorted_model_confs = sorted(by_model.values(), reverse=True)
            top_c = sorted_model_confs[0]
            second_model_c = sorted_model_confs[1] if len(sorted_model_confs) >= 2 else 0.0

            corr_best = 0.0
            for corr in corroborators:
                iou, cont_min, _ = self._box_metrics(b, corr["bbox"])
                if iou >= 0.35 or cont_min >= 0.60:
                    corr_best = max(corr_best, float(corr["conf"]))

            second_arch = max(second_model_c, corr_best)
            if second_arch > 0.0:
                fused_c = min(0.98, top_c + 0.34 * (1.0 - top_c) * second_arch)
            elif len(cl["passes"]) >= 2:
                fused_c = min(0.96, top_c + 0.10 * (1.0 - top_c))
            else:
                fused_c = top_c * 0.90

            area_r = ((b[2] - b[0]) * (b[3] - b[1])) / frame_area
            min_req = (
                active_conf
                if ("full" in cl["passes"] or second_arch > 0.0 or len(cl["passes"]) >= 2)
                else max(active_conf + 0.12, 0.38)
            )
            if area_r < 0.0040 and second_arch == 0.0 and fused_c < 0.62:
                continue
            if fused_c < min_req:
                continue

            x1 = int(round(max(0.0, min(float(img_w - 2), b[0]))))
            y1 = int(round(max(0.0, min(float(img_h - 2), b[1]))))
            x2 = int(round(max(float(x1 + 2), min(float(img_w), b[2]))))
            y2 = int(round(max(float(y1 + 2), min(float(img_h), b[3]))))
            fused_area = float((x2 - x1) * (y2 - y1)) / frame_area
            if fused_area < 0.0032 and fused_c < 0.82:
                continue

            fused_list.append(
                {
                    "class_id": self.DEFECT_CLASS_IDS.get(cl["hazard_type"], 0),
                    "hazard_type": cl["hazard_type"],
                    "confidence": round(float(fused_c), 3),
                    "bbox": [x1, y1, x2, y2],
                    "area_ratio": round(fused_area, 4),
                }
            )

        potholes = [d for d in fused_list if d["hazard_type"] == "Pothole"]
        filtered: list[dict[str, Any]] = []
        for det in fused_list:
            if det["hazard_type"] != "Pothole" and potholes:
                suppressed = False
                for ph in potholes:
                    iou, cont_min, _ = self._box_metrics(det["bbox"], ph["bbox"])
                    if (iou > 0.40 or cont_min > 0.65) and ph["confidence"] >= det["confidence"] - 0.05:
                        suppressed = True
                        break
                if suppressed:
                    continue
            filtered.append(det)

        for det in filtered:
            det["quick_hpi"] = self._estimate_normalized_hpi(det, len(filtered))

        filtered.sort(
            key=lambda d: (d["quick_hpi"], d["confidence"]),
            reverse=True,
        )
        return filtered[:20], vehicles, pedestrians

    @classmethod
    def _estimate_normalized_hpi(cls, det: dict[str, Any], cluster_count: int) -> float:
        wc = cls.QUICK_TYPE_WEIGHTS.get(str(det.get("hazard_type", "Pothole")), 0.65)
        area_r = max(0.0, min(1.0, float(det.get("area_ratio", 0.01))))
        s_area = min(1.0, math.sqrt(area_r / 0.12))
        conf = max(0.0, min(1.0, float(det.get("confidence", 0.5))))
        base_01 = 0.80 * (0.4375 * wc + 0.3750 * s_area + 0.1875 * conf) + 0.20 * 0.85
        mult = min(1.25, 1.0 + 0.06 * max(0, cluster_count - 1))
        return round(min(1.0, base_01 * mult), 3)

    @staticmethod
    def _rects_overlap(r1: tuple[int, int, int, int], r2: tuple[int, int, int, int]) -> bool:
        return not (r1[2] <= r2[0] or r1[0] >= r2[2] or r1[3] <= r2[1] or r1[1] >= r2[3])

    def draw_detections(
        self,
        image_bgr: np.ndarray,
        detections: list[dict[str, Any]],
        hpi_breakdown: list[dict[str, Any]] | None = None,
    ) -> np.ndarray:
        annotated = image_bgr.copy()
        if not detections:
            return annotated

        img_h, img_w = annotated.shape[:2]
        font_scale = max(0.40, min(0.54, float(img_w) / 2100.0))
        font_thickness = 1
        box_thickness = 2

        bbox_lookup: dict[tuple[int, int, int, int], dict[str, Any]] = {}
        if hpi_breakdown:
            for item in hpi_breakdown:
                b = item.get("bbox")
                if isinstance(b, (list, tuple)) and len(b) == 4:
                    bbox_lookup[(int(b[0]), int(b[1]), int(b[2]), int(b[3]))] = item

        short_names = {
            "Pothole": "Pothole",
            "Alligator Crack": "Alligator",
            "Longitudinal Crack": "Long. Crack",
            "Transverse Crack": "Trans. Crack",
            "Structural Crack": "Crack",
        }

        placed_labels: list[tuple[int, int, int, int]] = []
        defect_boxes: list[tuple[int, int, int, int]] = [
            (int(d["bbox"][0]), int(d["bbox"][1]), int(d["bbox"][2]), int(d["bbox"][3]))
            for d in detections
        ]

        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
            hazard_type = str(det["hazard_type"])
            conf_pct = int(round(float(det["confidence"]) * 100.0))

            matched = bbox_lookup.get((x1, y1, x2, y2))
            if matched is not None:
                hpi_100 = float(matched.get("hpi_score", 50.0))
                severity = str(matched.get("severity", "Moderate"))
                hpi_norm = hpi_100 / 100.0
            else:
                hpi_norm = float(det.get("quick_hpi", self._estimate_normalized_hpi(det, len(detections))))
                hpi_100 = hpi_norm * 100.0
                if hpi_100 >= 70.0:
                    severity = "Critical"
                elif hpi_100 >= 40.0:
                    severity = "Moderate"
                else:
                    severity = "Low"

            color = self.SEVERITY_COLORS_BGR.get(
                severity, self.CLASS_FALLBACK_BGR.get(hazard_type, (11, 158, 245))
            )
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, box_thickness, cv2.LINE_AA)

            disp_name = short_names.get(hazard_type, hazard_type)
            label = f"{disp_name} {conf_pct}% | HPI {hpi_norm:.2f}"
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
            )
            pad_x, pad_y = 6, 4
            pill_w = tw + 2 * pad_x
            pill_h = th + 2 * pad_y

            candidate_positions = [
                (x1, max(2, y1 - pill_h - 2)),
                (x1, min(img_h - pill_h - 2, y2 + 2)),
                (max(2, x2 - pill_w), max(2, y1 - pill_h - 2)),
                (x1 + 3, y1 + 3),
            ]

            chosen_lx = candidate_positions[0][0]
            chosen_ly = candidate_positions[0][1]
            for lx, ly in candidate_positions:
                lx_clamped = max(2, min(img_w - pill_w - 2, lx))
                ly_clamped = max(2, min(img_h - pill_h - 2, ly))
                rect = (lx_clamped, ly_clamped, lx_clamped + pill_w, ly_clamped + pill_h)
                overlaps_label = any(self._rects_overlap(rect, prev) for prev in placed_labels)
                overlaps_other_box = any(
                    b != (x1, y1, x2, y2) and self._rects_overlap(rect, b)
                    for b in defect_boxes
                )
                if not overlaps_label and not overlaps_other_box:
                    chosen_lx, chosen_ly = lx_clamped, ly_clamped
                    break
                if not overlaps_label:
                    chosen_lx, chosen_ly = lx_clamped, ly_clamped

            rx1, ry1 = chosen_lx, chosen_ly
            rx2, ry2 = min(img_w, rx1 + pill_w), min(img_h, ry1 + pill_h)
            placed_labels.append((rx1, ry1, rx2, ry2))

            roi = annotated[ry1:ry2, rx1:rx2]
            if roi.size > 0:
                bg_layer = np.full_like(roi, (14, 20, 34))
                blended = cv2.addWeighted(bg_layer, 0.82, roi, 0.18, 0)
                annotated[ry1:ry2, rx1:rx2] = blended
                cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), color, 1, cv2.LINE_AA)

            cv2.putText(
                annotated,
                label,
                (rx1 + pad_x, ry2 - pad_y - 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (248, 250, 252),
                font_thickness,
                cv2.LINE_AA,
            )

        return annotated

    def detect(
        self,
        image_bgr: np.ndarray,
        conf_threshold: float | None = None,
        iou_threshold: float = 0.50,
        tiled_ensemble: bool = True,
        enable_cv_fallback: bool = False,
    ) -> dict[str, Any]:
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty or invalid.")

        active_conf = (
            float(conf_threshold) if conf_threshold is not None else self.conf_threshold
        )
        raw_query_conf = max(0.13, active_conf * 0.58)
        img_h, img_w = image_bgr.shape[:2]

        start_t = time.perf_counter()
        raw_preds: list[dict[str, Any]] = []

        active_models = self.models if tiled_ensemble else self.models[:1]
        fp16_opt = "fp16" if self.use_half else None
        flipped_bgr = cv2.flip(image_bgr, 1) if tiled_ensemble else None

        for m_idx, mdl in enumerate(active_models):
            full_results = mdl.predict(
                source=image_bgr,
                imgsz=960,
                conf=raw_query_conf,
                iou=iou_threshold,
                quantize=fp16_opt,
                device=self.device,
                verbose=False,
            )
            raw_preds.extend(
                self._collect_raw_pass(
                    list(full_results),
                    [(0, 0)],
                    img_w=img_w,
                    img_h=img_h,
                    source_pass="full",
                    model_idx=m_idx,
                    flipped=False,
                )
            )
            if flipped_bgr is not None:
                flip_results = mdl.predict(
                    source=flipped_bgr,
                    imgsz=640,
                    conf=raw_query_conf,
                    iou=iou_threshold,
                    quantize=fp16_opt,
                    device=self.device,
                    verbose=False,
                )
                raw_preds.extend(
                    self._collect_raw_pass(
                        list(flip_results),
                        [(0, 0)],
                        img_w=img_w,
                        img_h=img_h,
                        source_pass="flip",
                        model_idx=m_idx,
                        flipped=True,
                    )
                )

        if tiled_ensemble and img_w >= 480 and img_h >= 360:
            ry0 = int(round(float(img_h) * 0.26))
            tile_w = max(128, int(round(float(img_w) * 0.60)))
            tiles: list[np.ndarray] = [
                image_bgr[ry0:img_h, 0:tile_w],
                image_bgr[ry0:img_h, max(0, img_w - tile_w) : img_w],
            ]
            tile_offsets: list[tuple[int, int]] = [
                (0, ry0),
                (max(0, img_w - tile_w), ry0),
            ]
            valid_tiles = [(t, off) for t, off in zip(tiles, tile_offsets) if t.size > 0]
            if valid_tiles:
                t_imgs = [p[0] for p in valid_tiles]
                t_offs = [p[1] for p in valid_tiles]
                for m_idx, mdl in enumerate(active_models[:2]):
                    tile_results = mdl.predict(
                        source=t_imgs,
                        imgsz=640,
                        conf=raw_query_conf + 0.03,
                        iou=iou_threshold,
                        quantize=fp16_opt,
                        device=self.device,
                        verbose=False,
                    )
                    raw_preds.extend(
                        self._collect_raw_pass(
                            list(tile_results),
                            t_offs,
                            img_w=img_w,
                            img_h=img_h,
                            source_pass="tile",
                            model_idx=m_idx,
                            flipped=False,
                        )
                    )

        if tiled_ensemble:
            road_roi = image_bgr[int(img_h * 0.35) : img_h, :]
            if road_roi.size > 0:
                gray_roi = cv2.cvtColor(road_roi, cv2.COLOR_BGR2GRAY)
                if float(np.mean(gray_roi)) < 80.0 or float(np.std(gray_roi)) < 30.0:
                    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
                    l_ch, a_ch, b_ch = cv2.split(lab)
                    l_eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
                    enh_bgr = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
                    for m_idx, mdl in enumerate(active_models[:2]):
                        enh_results = mdl.predict(
                            source=enh_bgr,
                            imgsz=640,
                            conf=raw_query_conf + 0.03,
                            iou=iou_threshold,
                            quantize=fp16_opt,
                            device=self.device,
                            verbose=False,
                        )
                        raw_preds.extend(
                            self._collect_raw_pass(
                                list(enh_results),
                                [(0, 0)],
                                img_w=img_w,
                                img_h=img_h,
                                source_pass="clahe",
                                model_idx=m_idx,
                                flipped=False,
                            )
                        )

        detections, vehicles, pedestrians = self._wbf_fuse_and_filter(
            raw_preds,
            img_w=img_w,
            img_h=img_h,
            active_conf=active_conf,
        )

        elapsed_ms = round((time.perf_counter() - start_t) * 1000.0, 2)
        annotated = self.draw_detections(image_bgr, detections)

        mode_suffix = "WBF Tiled Ensemble" if tiled_ensemble and len(active_models) >= 1 else "Single-Pass"
        return {
            "annotated_image": annotated,
            "detections": detections,
            "vehicle_boxes": vehicles,
            "pedestrian_boxes": pedestrians,
            "inference_ms": elapsed_ms,
            "device_used": self.device_label,
            "model_name": " + ".join(self.loaded_model_names[:3]),
            "engine_badge": self.engine_badge,
            "pipeline_mode": mode_suffix,
            "is_custom_model": self.is_custom_road_model,
        }


RoadHazardDetector = RoadDefectDetector
