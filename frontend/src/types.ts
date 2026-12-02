export type SeverityTier = "CRITICAL" | "MODERATE" | "LOW";

export type DispatchStatus = "PENDING" | "DISPATCHED" | "FIXED";

export type ScannerTabKey = "detected" | "privacy_masked" | "original";

export interface CorridorPreset {
  name: string;
  latitude: number;
  longitude: number;
  road_zone: string;
  traffic_density: number;
}

export interface SamplePreset {
  key: string;
  label: string;
  corridor: string;
}

export interface DetectionBox {
  defect_class: string;
  confidence: number;
  area_ratio: number;
  bbox: number[];
}

export interface ScanResponse {
  source_name: string;
  corridor: string;
  road_zone: string;
  latitude: number;
  longitude: number;
  gps_text: string;
  exif_gps_used: boolean;
  hazards_count: number;
  dominant_defect: string;
  class_weight: number;
  relative_area: number;
  area_pct: number;
  mean_confidence: number;
  conf_pct: number;
  alpha: number;
  beta: number;
  traffic_density: number;
  conf_threshold: number;
  top_hpi: number;
  severity: SeverityTier;
  privacy_blurs: number;
  faces_blurred: number;
  plates_blurred: number;
  active_engine: string;
  inference_ms: number;
  detections: DetectionBox[];
  images: {
    detected: string;
    privacy_masked: string;
    original: string;
  };
}

export interface HazardIncident {
  id: string;
  display_id: string;
  corridor: string;
  road_zone: string;
  defect_class: string;
  category_key: string;
  hazards_count: number;
  latitude: number;
  longitude: number;
  gps_text: string;
  area_ratio: number;
  area_pct: number;
  confidence: number;
  conf_pct: number;
  hpi: number;
  severity: SeverityTier;
  status: DispatchStatus;
  privacy_blurs: number;
  timestamp_label: string;
}

export interface BreakdownCategory {
  key: string;
  defect: string;
  weight: number;
  tone: "orange" | "yellow" | "blue" | "pink" | "ink";
  count: number;
}
