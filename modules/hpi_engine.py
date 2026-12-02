from datetime import datetime
import math
from pathlib import Path
from typing import Any
import pandas as pd


class HPIEngine:
    HAZARD_WEIGHTS: dict[str, float] = {
        "Pothole": 1.00,
        "Alligator Crack": 0.82,
        "Structural Crack": 0.72,
        "Transverse Crack": 0.62,
        "Longitudinal Crack": 0.55,
    }

    ROAD_ZONE_WEIGHTS: dict[str, float] = {
        "National / State Highway": 1.00,
        "School / Hospital / Campus Zone": 0.90,
        "Urban Arterial Road": 0.85,
        "Residential / Collector Street": 0.60,
        "Rural / Service Lane": 0.45,
    }

    DISPATCH_STATUSES: list[str] = ["Pending", "Dispatched", "Resolved"]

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

    def __init__(self, csv_path: str | Path | None = None) -> None:
        root_dir = Path(__file__).resolve().parent.parent
        self.csv_path = Path(csv_path) if csv_path else root_dir / "data" / "incidents.csv"

    @classmethod
    def classify_severity(cls, hpi_score: float) -> tuple[str, str]:
        if hpi_score >= 70.0:
            return ("Critical", "Immediate Dispatch (< 24 Hours)")
        if hpi_score >= 40.0:
            return ("Moderate", "Priority Repair (48 - 72 Hours)")
        if hpi_score > 0.0:
            return ("Low", "Routine Inspection (14 Days)")
        return ("None", "No Action Required")

    @classmethod
    def calculate_detection_hpi(
        cls,
        hazard_type: str,
        confidence: float,
        area_ratio: float,
        road_zone: str,
        cluster_count: int = 1,
        traffic_density: float | None = None,
        alpha: float = 0.80,
        beta: float = 0.20,
    ) -> dict[str, Any]:
        type_weight = cls.HAZARD_WEIGHTS.get(hazard_type, 0.65)
        clamped_area = max(0.0, min(1.0, float(area_ratio)))
        area_factor = min(1.0, math.sqrt(clamped_area / 0.12))
        zone_weight = (
            max(0.1, min(1.5, float(traffic_density)))
            if traffic_density is not None
            else cls.ROAD_ZONE_WEIGHTS.get(road_zone, 0.70)
        )
        conf_factor = max(0.0, min(1.0, float(confidence)))

        ab_sum = max(float(alpha) + float(beta), 1e-6)
        alpha_norm = float(alpha) / ab_sum
        beta_norm = float(beta) / ab_sum

        structural_term = 0.4375 * type_weight + 0.3750 * area_factor + 0.1875 * conf_factor
        base_score = 100.0 * (alpha_norm * structural_term + beta_norm * zone_weight)

        density_multiplier = min(1.25, 1.0 + 0.06 * max(0, int(cluster_count) - 1))
        hpi_score = round(min(100.0, base_score * density_multiplier), 3)
        severity, repair_sla = cls.classify_severity(hpi_score)

        return {
            "hazard_type": hazard_type,
            "type_weight": round(type_weight, 3),
            "area_ratio": round(clamped_area, 4),
            "area_factor": round(area_factor, 3),
            "zone_weight": round(zone_weight, 3),
            "confidence": round(conf_factor, 3),
            "alpha_norm": round(alpha_norm, 3),
            "beta_norm": round(beta_norm, 3),
            "structural_term": round(structural_term, 3),
            "density_multiplier": round(density_multiplier, 3),
            "hpi_score": hpi_score,
            "severity": severity,
            "repair_sla": repair_sla,
        }

    def evaluate_scene(
        self,
        detections: list[dict[str, Any]],
        road_zone: str,
        traffic_density: float | None = None,
        alpha: float = 0.80,
        beta: float = 0.20,
    ) -> dict[str, Any]:
        if not detections:
            return {
                "scene_hpi": 0.0,
                "severity": "None",
                "repair_sla": "No Action Required",
                "dominant_hazard": "No Hazard Detected",
                "hazard_count": 0,
                "mean_confidence": 0.0,
                "total_area_ratio": 0.0,
                "breakdown": [],
            }

        cluster_count = len(detections)
        breakdown: list[dict[str, Any]] = []
        for idx, det in enumerate(detections, start=1):
            scored = self.calculate_detection_hpi(
                hazard_type=str(det.get("hazard_type", "Pothole")),
                confidence=float(det.get("confidence", 0.5)),
                area_ratio=float(det.get("area_ratio", 0.02)),
                road_zone=road_zone,
                cluster_count=cluster_count,
                traffic_density=traffic_density,
                alpha=alpha,
                beta=beta,
            )
            scored["id"] = idx
            scored["area_percent"] = round(float(det.get("area_ratio", 0.0)) * 100.0, 2)
            scored["bbox"] = det.get("bbox", [0, 0, 0, 0])
            breakdown.append(scored)

        breakdown.sort(key=lambda item: item["hpi_score"], reverse=True)
        top_item = breakdown[0]
        scene_hpi = float(top_item["hpi_score"])
        severity, repair_sla = self.classify_severity(scene_hpi)
        mean_conf = round(
            sum(float(d.get("confidence", 0.0)) for d in detections) / float(cluster_count), 3
        )
        total_area = round(
            min(1.0, sum(float(d.get("area_ratio", 0.0)) for d in detections)), 4
        )

        return {
            "scene_hpi": scene_hpi,
            "severity": severity,
            "repair_sla": repair_sla,
            "dominant_hazard": str(top_item["hazard_type"]),
            "hazard_count": cluster_count,
            "mean_confidence": mean_conf,
            "total_area_ratio": total_area,
            "breakdown": breakdown,
        }

    def load_incidents(self) -> pd.DataFrame:
        if not self.csv_path.exists():
            return pd.DataFrame(columns=self.INCIDENT_COLUMNS)
        df = pd.read_csv(self.csv_path)
        for col in self.INCIDENT_COLUMNS:
            if col not in df.columns:
                df[col] = "Pending" if col == "status" else None

        status_map = {
            "Open": "Pending",
            "Scheduled": "Pending",
            "Pending": "Pending",
            "Dispatched": "Dispatched",
            "Resolved": "Resolved",
        }
        df["status"] = (
            df["status"]
            .fillna("Pending")
            .astype(str)
            .map(lambda s: status_map.get(s.strip(), "Pending"))
        )

        hpi_vals = pd.to_numeric(df["hpi_score"], errors="coerce").fillna(0.0)
        normalized_sev: list[str] = []
        for cur_sev, score in zip(df["severity"].fillna("Moderate").astype(str), hpi_vals):
            if cur_sev in {"Critical", "Moderate", "Low"}:
                normalized_sev.append(cur_sev)
            else:
                normalized_sev.append(self.classify_severity(float(score))[0])
        df["severity"] = normalized_sev

        return df[self.INCIDENT_COLUMNS]

    def save_incidents(self, df: pd.DataFrame) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        out_df = df.copy()
        for col in self.INCIDENT_COLUMNS:
            if col not in out_df.columns:
                out_df[col] = "Pending" if col == "status" else None
        out_df[self.INCIDENT_COLUMNS].to_csv(self.csv_path, index=False)

    def log_incident(
        self,
        location_name: str,
        latitude: float,
        longitude: float,
        road_zone: str,
        scene_summary: dict[str, Any],
        privacy_redactions: int = 0,
        status: str = "Pending",
    ) -> dict[str, Any]:
        df = self.load_incidents()
        next_num = len(df) + 101
        incident_id = f"RV-2026-{next_num:04d}"
        record = {
            "incident_id": incident_id,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "location_name": location_name.strip() or "Alandi Urban Corridor",
            "latitude": round(float(latitude), 6),
            "longitude": round(float(longitude), 6),
            "road_zone": road_zone,
            "hazard_type": scene_summary.get("dominant_hazard", "Pothole"),
            "hazard_count": int(scene_summary.get("hazard_count", 1)),
            "confidence": round(float(scene_summary.get("mean_confidence", 0.0)), 3),
            "area_ratio": round(float(scene_summary.get("total_area_ratio", 0.0)), 4),
            "hpi_score": round(float(scene_summary.get("scene_hpi", 0.0)), 3),
            "severity": scene_summary.get("severity", "Low"),
            "repair_sla": scene_summary.get("repair_sla", "Routine Inspection (14 Days)"),
            "privacy_redactions": int(privacy_redactions),
            "status": status if status in self.DISPATCH_STATUSES else "Pending",
        }
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        updated_df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
        updated_df.to_csv(self.csv_path, index=False)
        return record

    @staticmethod
    def compute_summary_metrics(df: pd.DataFrame) -> dict[str, Any]:
        if df.empty:
            return {
                "total_incidents": 0,
                "critical_incidents": 0,
                "moderate_incidents": 0,
                "low_incidents": 0,
                "high_incidents": 0,
                "mean_hpi": 0.0,
                "max_hpi": 0.0,
                "peak_corridor": "N/A",
                "active_corridors": 0,
                "top_hazard": "N/A",
                "total_redactions": 0,
            }
        hpi_series = pd.to_numeric(df["hpi_score"], errors="coerce").fillna(0.0)
        redactions = pd.to_numeric(df["privacy_redactions"], errors="coerce").fillna(0)
        top_mode = df["hazard_type"].mode()
        peak_idx = int(hpi_series.idxmax())
        peak_corridor = str(df.loc[peak_idx, "location_name"]) if peak_idx in df.index else "N/A"
        return {
            "total_incidents": int(len(df)),
            "critical_incidents": int((df["severity"] == "Critical").sum()),
            "moderate_incidents": int((df["severity"] == "Moderate").sum()),
            "low_incidents": int((df["severity"] == "Low").sum()),
            "high_incidents": int((df["severity"] == "Moderate").sum()),
            "mean_hpi": round(float(hpi_series.mean()), 3),
            "max_hpi": round(float(hpi_series.max()), 3),
            "peak_corridor": peak_corridor,
            "active_corridors": int(df["location_name"].nunique()),
            "top_hazard": str(top_mode.iloc[0]) if not top_mode.empty else "Pothole",
            "total_redactions": int(redactions.sum()),
        }
