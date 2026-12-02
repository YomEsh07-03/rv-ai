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
        "heavy-vehicle",
        "light-vehicle",
        "pedestrian",
        "speed-bump",
        "speed bump",
        "other",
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
            self.engine_badge = f"YOLOv8 Ensemble ({accel_suffix})"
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
                if len(selected) >= 2:
                    break
            if not selected and best_pt.exists():
                selected.append(best_pt)
        elif requested is not None:
            selected.append(requested)
            if requested.name != secondary_rdd.name and secondary_rdd.exists():
                selected.append(secondary_rdd)
            elif requested.name != primary_m.name and primary_m.exists():
                selected.append(primary_m)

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
        if cleaned in cls.IGNORED_RAW_LABELS:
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
    def _box_metrics(
        box_a: list[int], box_b: list[int]
    ) -> tuple[float, float, float]:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        iw = max(0, ix2 - ix1)
        ih = max(0, iy2 - iy1)
        inter = float(iw * ih)
        if inter <= 0.0:
            return (0.0, 0.0, 0.0)
        area_a = float(max((ax2 - ax1) * (ay2 - ay1), 1))
        area_b = float(max((bx2 - bx1) * (by2 - by1), 1))
        union = area_a + area_b - inter
        iou = inter / max(union, 1.0)
        containment_min = inter / max(min(area_a, area_b), 1.0)
        containment_b = inter / area_b
        return (iou, containment_min, containment_b)

    def _extract_predictions(
        self,
        results_list: list[Any],
        offsets: list[tuple[int, int]],
        img_w: int,
        img_h: int,
        source_pass: str,
    ) -> list[dict[str, Any]]:
        frame_area = float(max(img_w * img_h, 1))
        min_cy = 0.22 * float(img_h)
        raw_dets: list[dict[str, Any]] = []

        for res, (ox, oy) in zip(results_list, offsets):
            if res.boxes is None or len(res.boxes) == 0:
                continue
            names_map = res.names
            xyxy_arr = res.boxes.xyxy.detach().cpu().numpy()
            conf_arr = res.boxes.conf.detach().cpu().numpy()
            cls_arr = res.boxes.cls.detach().cpu().numpy().astype(int)

            for coords, conf_val, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
                raw_name = str(names_map.get(int(cls_id), ""))
                norm_name = self._normalize_class_name(raw_name)
                if norm_name is None:
                    continue

                x1 = max(0, min(img_w - 2, int(round(coords[0])) + ox))
                y1 = max(0, min(img_h - 2, int(round(coords[1])) + oy))
                x2 = max(x1 + 2, min(img_w, int(round(coords[2])) + ox))
                y2 = max(y1 + 2, min(img_h, int(round(coords[3])) + oy))

                bw = x2 - x1
                bh = y2 - y1
                if bw < 8 or bh < 6:
                    continue

                cy = 0.5 * float(y1 + y2)
                if cy < min_cy:
                    continue

                conf_f = float(conf_val)
                if (
                    float(bw) > 0.45 * float(img_w)
                    and float(bh) > 0.45 * float(img_h)
                    and conf_f < 0.70
                ):
                    continue

                area_ratio = float(bw * bh) / frame_area
                raw_dets.append(
                    {
                        "class_id": self.DEFECT_CLASS_IDS.get(norm_name, 0),
                        "hazard_type": norm_name,
                        "confidence": round(conf_f, 4),
                        "bbox": [x1, y1, x2, y2],
                        "area_ratio": round(area_ratio, 4),
                        "source_pass": source_pass,
                    }
                )

        return raw_dets

    def _smart_merge_detections(
        self, candidates: list[dict[str, Any]], img_w: int, img_h: int
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []

        frame_area = float(max(img_w * img_h, 1))
        class_priority = {
            "Pothole": 5,
            "Alligator Crack": 4,
            "Longitudinal Crack": 3,
            "Transverse Crack": 2,
            "Structural Crack": 1,
        }

        ordered = sorted(
            candidates,
            key=lambda d: (
                d["confidence"] + (0.04 if d.get("source_pass") == "full" else 0.0),
                class_priority.get(d["hazard_type"], 1),
            ),
            reverse=True,
        )

        merged_same: list[dict[str, Any]] = []
        for cand in ordered:
            c_box = cand["bbox"]
            c_type = cand["hazard_type"]
            duplicate_idx = -1

            for idx, kept in enumerate(merged_same):
                k_type = kept["hazard_type"]
                same_group = (c_type == k_type) or (
                    "Crack" in c_type and k_type == "Structural Crack"
                ) or (c_type == "Structural Crack" and "Crack" in k_type)
                if not same_group:
                    continue

                iou, cont_min, _ = self._box_metrics(c_box, kept["bbox"])
                same_thresh = 0.34 if c_type == "Alligator Crack" and k_type == "Alligator Crack" else 0.42
                cont_thresh = 0.55 if c_type == "Alligator Crack" and k_type == "Alligator Crack" else 0.65
                if iou > same_thresh or cont_min > cont_thresh:
                    duplicate_idx = idx
                    break

            if duplicate_idx >= 0:
                kept = merged_same[duplicate_idx]
                kx1, ky1, kx2, ky2 = kept["bbox"]
                cx1, cy1, cx2, cy2 = c_box
                k_area = (kx2 - kx1) * (ky2 - ky1)
                c_area = (cx2 - cx1) * (cy2 - cy1)

                if (
                    cand.get("source_pass") == "full"
                    and kept.get("source_pass") == "tile"
                    and c_area > k_area
                    and cand["confidence"] >= kept["confidence"] - 0.12
                ):
                    kept["bbox"] = [min(kx1, cx1), min(ky1, cy1), max(kx2, cx2), max(ky2, cy2)]
                    nx1, ny1, nx2, ny2 = kept["bbox"]
                    kept["area_ratio"] = round(
                        float((nx2 - nx1) * (ny2 - ny1)) / frame_area, 4
                    )

                if kept["hazard_type"] == "Structural Crack" and c_type != "Structural Crack":
                    kept["hazard_type"] = c_type
                    kept["class_id"] = self.DEFECT_CLASS_IDS.get(c_type, 0)

                kept["confidence"] = round(max(kept["confidence"], cand["confidence"]), 3)
            else:
                entry = dict(cand)
                entry["confidence"] = round(float(entry["confidence"]), 3)
                merged_same.append(entry)

        potholes = [d for d in merged_same if d["hazard_type"] == "Pothole"]
        filtered: list[dict[str, Any]] = []

        for det in merged_same:
            dtype = det["hazard_type"]
            if dtype in {"Transverse Crack", "Structural Crack", "Alligator Crack"} and potholes:
                suppressed_by_pothole = False
                covered_pothole_inter = 0.0
                d_box = det["bbox"]
                d_area = float(max((d_box[2] - d_box[0]) * (d_box[3] - d_box[1]), 1))

                for ph in potholes:
                    iou, cont_min, cont_ph = self._box_metrics(d_box, ph["bbox"])
                    if dtype == "Alligator Crack":
                        if (iou > 0.50 or cont_ph > 0.80) and ph["confidence"] >= det["confidence"]:
                            suppressed_by_pothole = True
                            break
                    else:
                        if iou > 0.35 or cont_min > 0.60 or cont_ph > 0.60:
                            suppressed_by_pothole = True
                            break
                        ix1 = max(d_box[0], ph["bbox"][0])
                        iy1 = max(d_box[1], ph["bbox"][1])
                        ix2 = min(d_box[2], ph["bbox"][2])
                        iy2 = min(d_box[3], ph["bbox"][3])
                        if ix2 > ix1 and iy2 > iy1:
                            covered_pothole_inter += float((ix2 - ix1) * (iy2 - iy1))

                if suppressed_by_pothole or (
                    dtype != "Alligator Crack" and (covered_pothole_inter / d_area > 0.45)
                ):
                    continue

            det.pop("source_pass", None)
            filtered.append(det)

        for det in filtered:
            det["quick_hpi"] = self._estimate_normalized_hpi(det, len(filtered))

        filtered.sort(
            key=lambda d: (d["quick_hpi"], d["confidence"]),
            reverse=True,
        )
        return filtered[:25]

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
        iou_threshold: float = 0.45,
        tiled_ensemble: bool = True,
        enable_cv_fallback: bool = False,
    ) -> dict[str, Any]:
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty or invalid.")

        active_conf = (
            float(conf_threshold) if conf_threshold is not None else self.conf_threshold
        )
        img_h, img_w = image_bgr.shape[:2]

        start_t = time.perf_counter()
        all_candidates: list[dict[str, Any]] = []

        active_models = self.models if tiled_ensemble else self.models[:1]
        fp16_opt = "fp16" if self.use_half else None

        for mdl in active_models:
            full_results = mdl.predict(
                source=image_bgr,
                imgsz=1024,
                conf=active_conf,
                iou=iou_threshold,
                augment=bool(tiled_ensemble),
                quantize=fp16_opt,
                device=self.device,
                verbose=False,
            )
            all_candidates.extend(
                self._extract_predictions(
                    list(full_results),
                    [(0, 0)],
                    img_w=img_w,
                    img_h=img_h,
                    source_pass="full",
                )
            )

        if tiled_ensemble and img_w >= 320 and img_h >= 240:
            road_y_start = int(round(float(img_h) * 0.22))
            road_h = max(64, img_h - road_y_start)
            tile_w = max(64, int(round(float(img_w) * 0.60)))
            tile_h = max(64, int(round(float(road_h) * 0.60)))

            x_starts = [0, max(0, img_w - tile_w)]
            y_starts = [road_y_start, max(road_y_start, img_h - tile_h)]

            tiles: list[np.ndarray] = []
            tile_offsets: list[tuple[int, int]] = []
            for ty in y_starts:
                for tx in x_starts:
                    crop = image_bgr[ty : min(img_h, ty + tile_h), tx : min(img_w, tx + tile_w)]
                    if crop.size > 0:
                        tiles.append(crop)
                        tile_offsets.append((tx, ty))

            if tiles:
                for mdl in active_models:
                    tile_results = mdl.predict(
                        source=tiles,
                        imgsz=640,
                        conf=active_conf,
                        iou=iou_threshold,
                        augment=False,
                        quantize=fp16_opt,
                        device=self.device,
                        verbose=False,
                    )
                    all_candidates.extend(
                        self._extract_predictions(
                            list(tile_results),
                            tile_offsets,
                            img_w=img_w,
                            img_h=img_h,
                            source_pass="tile",
                        )
                    )

        detections = self._smart_merge_detections(all_candidates, img_w=img_w, img_h=img_h)

        elapsed_ms = round((time.perf_counter() - start_t) * 1000.0, 2)
        annotated = self.draw_detections(image_bgr, detections)

        mode_suffix = "Tiled Ensemble" if tiled_ensemble and len(active_models) >= 1 else "Single-Pass"
        return {
            "annotated_image": annotated,
            "detections": detections,
            "inference_ms": elapsed_ms,
            "device_used": self.device_label,
            "model_name": " + ".join(self.loaded_model_names[:2]),
            "engine_badge": self.engine_badge,
            "pipeline_mode": mode_suffix,
            "is_custom_model": self.is_custom_road_model,
        }


RoadHazardDetector = RoadDefectDetector
