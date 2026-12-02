import html
from pathlib import Path
from typing import Any
import cv2
import numpy as np
import pandas as pd
from PIL import ExifTags, Image
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium
import torch

from modules import (
    GeoMapper,
    HPIEngine,
    PROJECT_METADATA,
    PrivacyFilter,
    RoadDefectDetector,
    TEAM_MEMBERS,
)

ROOT_DIR = Path(__file__).resolve().parent
ASSETS_CSS = ROOT_DIR / "assets" / "styles.css"
SAMPLE_DIR = ROOT_DIR / "sample_images"
DATA_CSV = ROOT_DIR / "data" / "incidents.csv"

WORKSPACES = [
    "Command Overview",
    "Road Inspector Studio",
    "Municipal Dispatch Queue",
    "Architecture & Team",
]

WORKSPACE_SUBTITLES = {
    "Command Overview": "Executive geospatial situational awareness, corridor risk heatmap, and live priority dispatch alerts.",
    "Road Inspector Studio": "Guided 3-stage computer vision pipeline: privacy anonymization, YOLOv8 defect detection, and live HPI scoring.",
    "Municipal Dispatch Queue": "Interactive municipal repair triage, live status checklist persistence, and corridor defect analytics.",
    "Architecture & Team": "End-to-end local software architecture, HPI mathematical specification, and MITAOE module ownership.",
}

CORRIDOR_PRESETS: dict[str, dict[str, Any]] = {
    "Pune-Alandi Highway (Dehu Phata Corridor)": {
        "lat": 18.675820,
        "lon": 73.893140,
        "zone": "National / State Highway",
        "dt": 1.00,
    },
    "Indrayani River Approach Road - Alandi": {
        "lat": 18.677410,
        "lon": 73.896850,
        "zone": "Urban Arterial Road",
        "dt": 0.85,
    },
    "MITAOE Campus Main Gate Road - Alandi": {
        "lat": 18.674910,
        "lon": 73.892640,
        "zone": "School / Hospital / Campus Zone",
        "dt": 0.90,
    },
    "Dighi Magazine Chowk - Pune Alandi Road": {
        "lat": 18.618620,
        "lon": 73.875340,
        "zone": "National / State Highway",
        "dt": 1.00,
    },
    "Vishrantwadi Airport Road Junction": {
        "lat": 18.596740,
        "lon": 73.878420,
        "zone": "Urban Arterial Road",
        "dt": 0.85,
    },
    "Charholi Budruk Collector Street": {
        "lat": 18.651280,
        "lon": 73.908140,
        "zone": "Residential / Collector Street",
        "dt": 0.60,
    },
}

SAMPLE_PRESETS: dict[str, dict[str, str]] = {
    "01_alandi_highway_pothole.jpg": {
        "label": "01 — Alandi Highway Deep Pothole",
        "corridor": "Pune-Alandi Highway (Dehu Phata Corridor)",
    },
    "02_urban_street_cracks.jpg": {
        "label": "02 — Urban Arterial Longitudinal & Alligator Cracks",
        "corridor": "Indrayani River Approach Road - Alandi",
    },
    "03_dashcam_privacy_pothole.jpg": {
        "label": "03 — Campus Dashcam Pothole (Face & Plate Shield)",
        "corridor": "MITAOE Campus Main Gate Road - Alandi",
    },
}

st.set_page_config(
    page_title="R.V AI — Road Vision Command",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_design_system() -> None:
    if ASSETS_CSS.exists():
        css_content = ASSETS_CSS.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)


@st.cache_resource
def load_privacy_engine() -> PrivacyFilter:
    return PrivacyFilter()


@st.cache_resource
def load_detector_engine(weights_str: str) -> RoadDefectDetector:
    candidate = Path(weights_str)
    if not candidate.is_absolute():
        candidate = ROOT_DIR / candidate
    if candidate.exists() and candidate.is_file():
        return RoadDefectDetector(model_path=candidate)
    return RoadDefectDetector()


def standardize_display_frame(
    image_bgr: np.ndarray, target_w: int = 800, target_h: int = 600
) -> np.ndarray:
    src_h, src_w = image_bgr.shape[:2]
    scale = min(float(target_w) / float(max(src_w, 1)), float(target_h) / float(max(src_h, 1)))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((target_h, target_w, 3), (6, 11, 22), dtype=np.uint8)
    pad_x = int((target_w - new_w) / 2)
    pad_y = int((target_h - new_h) / 2)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def _dms_to_decimal(dms_tuple: Any, ref: str) -> float | None:
    try:
        deg = float(dms_tuple[0])
        minutes = float(dms_tuple[1])
        seconds = float(dms_tuple[2])
        decimal = deg + (minutes / 60.0) + (seconds / 3600.0)
        if ref in {"S", "W"}:
            decimal = -decimal
        return round(decimal, 6)
    except Exception:
        return None


def extract_exif_gps(pil_img: Image.Image) -> tuple[float, float] | None:
    try:
        exif = pil_img.getexif()
        if not exif:
            return None
        gps_ifd = exif.get_ifd(0x8825)
        if not gps_ifd:
            return None
        gps_named = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
        lat_dms = gps_named.get("GPSLatitude")
        lat_ref = str(gps_named.get("GPSLatitudeRef", "N"))
        lon_dms = gps_named.get("GPSLongitude")
        lon_ref = str(gps_named.get("GPSLongitudeRef", "E"))
        if lat_dms is None or lon_dms is None:
            return None
        lat_val = _dms_to_decimal(lat_dms, lat_ref)
        lon_val = _dms_to_decimal(lon_dms, lon_ref)
        if lat_val is None or lon_val is None:
            return None
        return (lat_val, lon_val)
    except Exception:
        return None


def severity_pill_html(severity: str) -> str:
    sev = severity.strip().capitalize()
    if sev == "Critical":
        return "<span class='rv-pill rv-pill-critical'>● CRITICAL</span>"
    if sev in {"Moderate", "High"}:
        return "<span class='rv-pill rv-pill-moderate'>▲ MODERATE</span>"
    return "<span class='rv-pill rv-pill-low'>✓ LOW</span>"


def render_top_header(
    workspace_name: str, summary: dict[str, Any], gpu_mode_text: str
) -> None:
    subtitle = WORKSPACE_SUBTITLES.get(workspace_name, "")
    st.markdown(
        f"""
        <div class="rv-top-bar">
            <div>
                <h1 class="rv-page-title">{html.escape(workspace_name)}</h1>
                <p class="rv-page-sub">{html.escape(subtitle)}</p>
            </div>
            <div class="rv-header-pills">
                <span class="rv-pill">
                    Logged Hazards:
                    <span class="rv-pill-mono">{summary['total_incidents']}</span>
                </span>
                <span class="rv-pill rv-pill-critical">
                    ● Critical Alerts:
                    <span class="rv-pill-mono">{summary['critical_incidents']}</span>
                </span>
                <span class="rv-pill rv-pill-sky">{html.escape(gpu_mode_text)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_command_overview(
    incidents_df: pd.DataFrame, summary: dict[str, Any], geo_mapper: GeoMapper
) -> None:
    total = max(summary["total_incidents"], 1)
    crit_pct = (float(summary["critical_incidents"]) / float(total)) * 100.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
            <div class="rv-kpi-card">
                <div class="rv-kpi-label">Total Mapped Defects</div>
                <div class="rv-kpi-value">{summary['total_incidents']}</div>
                <div class="rv-kpi-meta">Across {summary['active_corridors']} active municipal corridors</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="rv-kpi-card rv-kpi-critical">
                <div class="rv-kpi-label">Critical Hazards</div>
                <div class="rv-kpi-value">{summary['critical_incidents']}</div>
                <div class="rv-kpi-meta">{crit_pct:.1f}% of total logged defects (&lt;24h SLA)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="rv-kpi-card">
                <div class="rv-kpi-label">Mean HPI Score</div>
                <div class="rv-kpi-value">{summary['mean_hpi']:.3f}</div>
                <div class="rv-kpi-meta">Composite structural &amp; traffic priority index</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="rv-kpi-card">
                <div class="rv-kpi-label">Peak Priority Alert</div>
                <div class="rv-kpi-value">{summary['max_hpi']:.3f}</div>
                <div class="rv-kpi-meta" title="{html.escape(summary['peak_corridor'])}">{html.escape(summary['peak_corridor'])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    col_map, col_feed = st.columns([0.68, 0.32], gap="medium")

    with col_map:
        with st.container(border=True):
            t1, t2, t3 = st.columns([0.48, 0.32, 0.20])
            severity_opts = ["Critical", "Moderate", "Low"]
            with t1:
                selected_sevs = st.multiselect(
                    "Severity Filter",
                    options=severity_opts,
                    default=severity_opts,
                    label_visibility="collapsed",
                    placeholder="Filter severity tiers...",
                )
            with t2:
                map_theme = st.selectbox(
                    "Map Theme",
                    options=list(GeoMapper.MAP_THEMES.keys()),
                    index=0,
                    label_visibility="collapsed",
                )
            with t3:
                show_heat = st.toggle("Heatmap", value=True)

            filtered_map_df = (
                incidents_df[incidents_df["severity"].isin(selected_sevs)].copy()
                if selected_sevs
                else incidents_df.iloc[0:0].copy()
            )
            fmap = geo_mapper.create_hazard_map(
                filtered_map_df,
                zoom_start=12,
                show_heatmap=show_heat,
                cluster_markers=False,
                map_theme=map_theme,
            )
            st_folium(fmap, width=None, height=500, returned_objects=[])

    with col_feed:
        with st.container(border=True):
            st.markdown(
                """
                <div class="rv-section-head">
                    <span class="rv-section-title">Urgent Dispatch Feed</span>
                    <span class="rv-stage-badge">Top 5 HPI</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.container(height=500, border=False):
                if incidents_df.empty:
                    st.info("No active incidents logged.")
                else:
                    top_five = (
                        incidents_df.assign(
                            _num_hpi=pd.to_numeric(incidents_df["hpi_score"], errors="coerce").fillna(0.0)
                        )
                        .sort_values("_num_hpi", ascending=False)
                        .head(5)
                    )
                    for _, row in top_five.iterrows():
                        pill = severity_pill_html(str(row.get("severity", "Moderate")))
                        defect = html.escape(str(row.get("hazard_type", "Pothole")))
                        corridor = html.escape(str(row.get("location_name", "Unknown Corridor")))
                        hpi_val = float(row.get("hpi_score", 0.0))
                        lat_v = float(row.get("latitude", 0.0))
                        lon_v = float(row.get("longitude", 0.0))
                        inc_id = html.escape(str(row.get("incident_id", "")))
                        st.markdown(
                            f"""
                            <div class="rv-dispatch-card">
                                <div class="rv-dispatch-top">
                                    {pill}
                                    <span class="rv-mono-val">HPI {hpi_val:.3f}</span>
                                </div>
                                <div class="rv-dispatch-corridor">{corridor}</div>
                                <div class="rv-dispatch-meta">
                                    <span>{defect}</span>
                                    <span class="rv-mono-val">{inc_id}</span>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.code(f"{lat_v:.6f}, {lon_v:.6f}", language=None)


def render_inspector_studio(
    privacy_filter: PrivacyFilter,
    detector: RoadDefectDetector,
    hpi_engine: HPIEngine,
    conf_threshold: float,
    tiled_ensemble: bool,
    enable_privacy: bool,
    enable_clahe: bool,
    alpha_weight: float,
    beta_weight: float,
) -> None:
    left_panel, right_stage = st.columns([0.34, 0.66], gap="medium")

    raw_bgr: np.ndarray | None = None
    exif_coords: tuple[float, float] | None = None

    with left_panel:
        with st.container(border=True):
            st.markdown(
                "<div class='rv-step-label'><span class='rv-step-num'>1</span>Imagery Source</div>",
                unsafe_allow_html=True,
            )
            source_mode = st.radio(
                "Imagery Source Mode",
                options=["Built-in Sample", "Upload Dashcam / Photo"],
                horizontal=True,
                label_visibility="collapsed",
            )

            preset_corridor_default = "Pune-Alandi Highway (Dehu Phata Corridor)"
            if source_mode == "Built-in Sample":
                sample_key = st.selectbox(
                    "Demo Road Frame",
                    options=list(SAMPLE_PRESETS.keys()),
                    format_func=lambda k: SAMPLE_PRESETS[k]["label"],
                )
                preset_corridor_default = SAMPLE_PRESETS[sample_key]["corridor"]
                sample_path = SAMPLE_DIR / sample_key
                if sample_path.exists():
                    raw_bgr = cv2.imread(str(sample_path))
            else:
                uploaded = st.file_uploader(
                    "Upload Dashcam or Smartphone Frame",
                    type=["jpg", "jpeg", "png", "webp"],
                )
                if uploaded is not None:
                    pil_img = Image.open(uploaded)
                    exif_coords = extract_exif_gps(pil_img)
                    rgb_arr = np.array(pil_img.convert("RGB"))
                    raw_bgr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)

            st.divider()
            st.markdown(
                "<div class='rv-step-label'><span class='rv-step-num'>2</span>Location &amp; Traffic Context</div>",
                unsafe_allow_html=True,
            )
            corridor_names = list(CORRIDOR_PRESETS.keys())
            default_c_idx = (
                corridor_names.index(preset_corridor_default)
                if preset_corridor_default in corridor_names
                else 0
            )
            selected_corridor = st.selectbox(
                "Road Corridor Preset",
                options=corridor_names,
                index=default_c_idx,
            )
            corridor_info = CORRIDOR_PRESETS[selected_corridor]

            if exif_coords is not None:
                init_lat, init_lon = exif_coords
                gps_badge = "<span class='rv-pill rv-pill-low'>● EXIF GPS Locked</span>"
            else:
                init_lat = float(corridor_info["lat"])
                init_lon = float(corridor_info["lon"])
                gps_badge = "<span class='rv-pill rv-pill-sky'>◎ Using Corridor Preset</span>"

            st.markdown(
                f"<div style='margin:0.2rem 0 0.55rem 0;'>{gps_badge}</div>",
                unsafe_allow_html=True,
            )

            c_lat, c_lon = st.columns(2)
            with c_lat:
                lat_input = st.number_input("Latitude", value=init_lat, format="%.6f")
            with c_lon:
                lon_input = st.number_input("Longitude", value=init_lon, format="%.6f")

            traffic_dt = st.slider(
                "Local Traffic Density (D_t)",
                min_value=0.40,
                max_value=1.20,
                value=float(corridor_info["dt"]),
                step=0.05,
            )

            st.divider()
            st.markdown(
                "<div class='rv-step-label'><span class='rv-step-num'>3</span>Action Bar</div>",
                unsafe_allow_html=True,
            )
            log_clicked = st.button(
                "Log Top Hazard to Municipal Map",
                type="primary",
                width="stretch",
                disabled=(raw_bgr is None),
            )

    with right_stage:
        if raw_bgr is None:
            with st.container(border=True):
                st.info(
                    "Upload a dashcam or street-level road image in Step 1 (or switch to Built-in Sample) to run the 3-stage R.V AI inspection pipeline."
                )
            return

        if enable_privacy:
            priv_res = privacy_filter.apply_privacy_filter(raw_bgr, draw_badges=True)
            masked_bgr = priv_res["anonymized_image"]
            faces_n = int(priv_res["faces_blurred"])
            plates_n = int(priv_res["plates_blurred"])
            total_redactions = int(priv_res["total_redactions"])
        else:
            masked_bgr = raw_bgr.copy()
            faces_n = 0
            plates_n = 0
            total_redactions = 0

        det_input_bgr = (
            privacy_filter.enhance_road_contrast(masked_bgr) if enable_clahe else masked_bgr
        )
        det_res = detector.detect(
            det_input_bgr,
            conf_threshold=conf_threshold,
            tiled_ensemble=tiled_ensemble,
        )
        scene_eval = hpi_engine.evaluate_scene(
            det_res["detections"],
            road_zone=str(corridor_info["zone"]),
            traffic_density=traffic_dt,
            alpha=alpha_weight,
            beta=beta_weight,
        )
        annotated_stage_bgr = detector.draw_detections(
            masked_bgr,
            det_res["detections"],
            hpi_breakdown=scene_eval["breakdown"],
        )

        if log_clicked:
            if scene_eval["hazard_count"] > 0:
                saved = hpi_engine.log_incident(
                    location_name=selected_corridor,
                    latitude=lat_input,
                    longitude=lon_input,
                    road_zone=str(corridor_info["zone"]),
                    scene_summary=scene_eval,
                    privacy_redactions=total_redactions,
                    status="Pending",
                )
                st.toast(
                    f"Logged {saved['incident_id']} ({saved['severity']} • HPI {saved['hpi_score']:.2f})"
                )
                st.success(
                    f"Incident {saved['incident_id']} persisted to municipal map at "
                    f"({saved['latitude']:.6f}, {saved['longitude']:.6f}) — "
                    f"HPI {saved['hpi_score']:.3f} [{saved['severity']}]."
                )
            else:
                st.warning("No road defects detected in current frame to log.")

        with st.container(border=True):
            st.markdown(
                f"""
                <div class="rv-section-head">
                    <span class="rv-section-title">3-Stage Computer Vision Pipeline</span>
                    <span class="rv-stage-badge">Inference: {det_res['inference_ms']:.1f} ms &bull; {html.escape(det_res['model_name'])}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            v1, v2, v3 = st.columns(3, gap="small")
            with v1:
                st.markdown(
                    """
                    <div class="rv-stage-bar">
                        <span class="rv-stage-name">1. Raw Input</span>
                        <span class="rv-stage-badge">Sensor Frame</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.image(standardize_display_frame(raw_bgr), width="stretch")

            with v2:
                st.markdown(
                    f"""
                    <div class="rv-stage-bar">
                        <span class="rv-stage-name">2. OpenCV Privacy Masked</span>
                        <span class="rv-stage-badge">Faces: {faces_n} &bull; Plates: {plates_n}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.image(standardize_display_frame(masked_bgr), width="stretch")

            with v3:
                st.markdown(
                    f"""
                    <div class="rv-stage-bar">
                        <span class="rv-stage-name">3. Defect &amp; HPI Overlay</span>
                        <span class="rv-stage-badge">Hazards Found: {scene_eval['hazard_count']}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.image(
                    standardize_display_frame(annotated_stage_bgr),
                    width="stretch",
                )

        with st.container(border=True):
            st.markdown(
                f"""
                <div class="rv-section-head">
                    <span class="rv-section-title">HPI Analysis &amp; Live Formula Inspector</span>
                    {severity_pill_html(scene_eval['severity']) if scene_eval['hazard_count'] > 0 else "<span class='rv-stage-badge'>Clear Surface</span>"}
                </div>
                """,
                unsafe_allow_html=True,
            )
            if scene_eval["breakdown"]:
                table_rows = []
                for item in scene_eval["breakdown"]:
                    table_rows.append(
                        {
                            "Class": item["hazard_type"],
                            "Confidence": round(float(item["confidence"]), 3),
                            "Relative Area": round(float(item["area_ratio"]), 4),
                            "Weight W_c": round(float(item["type_weight"]), 2),
                            "Traffic D_t": round(float(item["zone_weight"]), 2),
                            "HPI Score": round(float(item["hpi_score"]), 3),
                            "Priority Tier": item["severity"],
                        }
                    )
                st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

                top = scene_eval["breakdown"][0]
                st.markdown("<div class='rv-formula-callout'>", unsafe_allow_html=True)
                st.caption("Live Substituted HPI Calculation (Top Priority Defect)")
                st.latex(
                    rf"\text{{HPI}} = \min\left(100,\; 100 \cdot \left[{top['alpha_norm']:.2f}\left(0.44({top['type_weight']:.2f}) + 0.38({top['area_factor']:.2f}) + 0.19({top['confidence']:.2f})\right) + {top['beta_norm']:.2f}({top['zone_weight']:.2f})\right] \cdot {top['density_multiplier']:.2f}\right) = {top['hpi_score']:.3f}"
                )
                st.markdown("</div>", unsafe_allow_html=True)

                incident_summary_text = (
                    f"Corridor: {selected_corridor} | Coords: ({lat_input:.6f}, {lon_input:.6f}) | "
                    f"Top Defect: {top['hazard_type']} | HPI: {top['hpi_score']:.3f} [{top['severity']}] | "
                    f"SLA: {top['repair_sla']} | Privacy Redactions: {faces_n}F/{plates_n}P"
                )
                st.code(incident_summary_text, language=None)
            else:
                st.info("No structural road hazards exceeded the active confidence threshold.")


def render_dispatch_queue(incidents_df: pd.DataFrame, hpi_engine: HPIEngine) -> None:
    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([0.28, 0.27, 0.23, 0.22], gap="small")
        corridor_options = ["All Corridors"] + sorted(
            incidents_df["location_name"].dropna().astype(str).unique().tolist()
        )
        sev_options = ["Critical", "Moderate", "Low"]

        with f1:
            corridor_filter = st.selectbox(
                "Corridor Filter",
                options=corridor_options,
                label_visibility="collapsed",
            )
        with f2:
            sev_filter = st.multiselect(
                "Severity Filter",
                options=sev_options,
                default=sev_options,
                label_visibility="collapsed",
                placeholder="Severity tiers...",
            )
        with f3:
            search_query = st.text_input(
                "Search Queue",
                value="",
                placeholder="Search ID, corridor, defect...",
                label_visibility="collapsed",
            )
        with f4:
            filtered_df = incidents_df.copy()
            if corridor_filter != "All Corridors":
                filtered_df = filtered_df[filtered_df["location_name"] == corridor_filter]
            if sev_filter:
                filtered_df = filtered_df[filtered_df["severity"].isin(sev_filter)]
            else:
                filtered_df = filtered_df.iloc[0:0]
            if search_query.strip():
                q = search_query.strip().lower()
                mask = (
                    filtered_df["incident_id"].astype(str).str.lower().str.contains(q, na=False)
                    | filtered_df["location_name"].astype(str).str.lower().str.contains(q, na=False)
                    | filtered_df["hazard_type"].astype(str).str.lower().str.contains(q, na=False)
                )
                filtered_df = filtered_df[mask]

            csv_payload = filtered_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Export Municipal CSV Report",
                data=csv_payload,
                file_name="rv_ai_municipal_dispatch_report.csv",
                mime="text/csv",
                type="primary",
                width="stretch",
            )

    with st.container(border=True):
        st.markdown(
            f"""
            <div class="rv-section-head">
                <span class="rv-section-title">Interactive Municipal Triage &amp; Dispatch Checklist</span>
                <span class="rv-stage-badge">{len(filtered_df)} Matching Records</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        editor_source = filtered_df.sort_values("hpi_score", ascending=False).copy()
        editor_source.insert(0, "mark_resolved", editor_source["status"] == "Resolved")

        display_cols = [
            "mark_resolved",
            "status",
            "incident_id",
            "severity",
            "hpi_score",
            "hazard_type",
            "location_name",
            "road_zone",
            "repair_sla",
            "latitude",
            "longitude",
            "timestamp",
        ]
        edited_df = st.data_editor(
            editor_source[display_cols],
            width="stretch",
            hide_index=True,
            disabled=[
                "incident_id",
                "severity",
                "hpi_score",
                "hazard_type",
                "location_name",
                "road_zone",
                "repair_sla",
                "latitude",
                "longitude",
                "timestamp",
            ],
            column_config={
                "mark_resolved": st.column_config.CheckboxColumn(
                    "Done",
                    help="Check to mark repair completed (Resolved)",
                    default=False,
                ),
                "status": st.column_config.SelectboxColumn(
                    "Dispatch Status",
                    options=HPIEngine.DISPATCH_STATUSES,
                    required=True,
                ),
                "incident_id": st.column_config.TextColumn("Incident ID"),
                "severity": st.column_config.TextColumn("Priority"),
                "hpi_score": st.column_config.NumberColumn("HPI Score", format="%.3f"),
                "hazard_type": st.column_config.TextColumn("Defect Class"),
                "location_name": st.column_config.TextColumn("Corridor"),
                "road_zone": st.column_config.TextColumn("Road Zone"),
                "repair_sla": st.column_config.TextColumn("Target SLA"),
                "latitude": st.column_config.NumberColumn("Lat", format="%.5f"),
                "longitude": st.column_config.NumberColumn("Lon", format="%.5f"),
                "timestamp": st.column_config.TextColumn("Logged At"),
            },
            key="dispatch_data_editor",
        )

        b_col1, b_col2 = st.columns([0.26, 0.74])
        with b_col1:
            if st.button("Save Dispatch Status", type="primary", width="stretch"):
                master_df = hpi_engine.load_incidents()
                status_updates: dict[str, str] = {}
                orig_resolved_map = dict(
                    zip(editor_source["incident_id"], editor_source["mark_resolved"])
                )
                for _, erow in edited_df.iterrows():
                    iid = str(erow["incident_id"])
                    chosen_status = str(erow["status"])
                    was_resolved = bool(orig_resolved_map.get(iid, False))
                    now_resolved = bool(erow["mark_resolved"])
                    if now_resolved and not was_resolved:
                        final_status = "Resolved"
                    elif (not now_resolved) and was_resolved and chosen_status == "Resolved":
                        final_status = "Pending"
                    else:
                        final_status = chosen_status
                    status_updates[iid] = final_status

                master_df["status"] = [
                    status_updates.get(str(iid), cur_st)
                    for iid, cur_st in zip(master_df["incident_id"], master_df["status"])
                ]
                hpi_engine.save_incidents(master_df)
                st.toast("Municipal dispatch statuses saved to incidents.csv")
                st.success("Dispatch queue changes saved cleanly to data/incidents.csv.")

    a1, a2 = st.columns(2, gap="medium")
    with a1:
        with st.container(border=True):
            st.markdown(
                "<div class='rv-section-head'><span class='rv-section-title'>Defects by Category</span></div>",
                unsafe_allow_html=True,
            )
            cat_counts = (
                filtered_df["hazard_type"]
                .value_counts()
                .sort_values(ascending=True)
            )
            fig_bar = go.Figure(
                go.Bar(
                    x=cat_counts.values.tolist(),
                    y=cat_counts.index.tolist(),
                    orientation="h",
                    marker=dict(
                        color="rgba(239, 68, 68, 0.82)",
                        line=dict(color="rgb(248, 113, 113)", width=1),
                    ),
                    text=cat_counts.values.tolist(),
                    textposition="auto",
                )
            )
            fig_bar.update_layout(
                height=290,
                margin=dict(l=12, r=20, t=10, b=12),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter, sans-serif", color="rgb(248, 250, 252)", size=12),
                xaxis=dict(
                    title="Logged Defects",
                    gridcolor="rgba(148, 163, 184, 0.14)",
                    zerolinecolor="rgba(148, 163, 184, 0.2)",
                ),
                yaxis=dict(title="", gridcolor="rgba(0,0,0,0)"),
            )
            st.plotly_chart(fig_bar, width="stretch")

    with a2:
        with st.container(border=True):
            st.markdown(
                "<div class='rv-section-head'><span class='rv-section-title'>Severity Tier Distribution</span></div>",
                unsafe_allow_html=True,
            )
            tier_order = ["Critical", "Moderate", "Low"]
            tier_counts = [int((filtered_df["severity"] == t).sum()) for t in tier_order]
            tier_colors = [
                "rgb(239, 68, 68)",
                "rgb(245, 158, 11)",
                "rgb(16, 185, 129)",
            ]
            total_filtered = sum(tier_counts)
            fig_donut = go.Figure(
                go.Pie(
                    labels=tier_order,
                    values=tier_counts,
                    hole=0.64,
                    marker=dict(colors=tier_colors, line=dict(color="rgb(6, 11, 22)", width=2)),
                    textinfo="percent",
                    sort=False,
                )
            )
            fig_donut.update_layout(
                height=290,
                margin=dict(l=12, r=12, t=10, b=12),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter, sans-serif", color="rgb(248, 250, 252)", size=12),
                legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
                annotations=[
                    dict(
                        text=f"<b>{total_filtered}</b><br><span style='font-size:11px;color:rgb(148,163,184)'>Incidents</span>",
                        x=0.5,
                        y=0.5,
                        font=dict(size=18, color="rgb(248, 250, 252)", family="JetBrains Mono, monospace"),
                        showarrow=False,
                    )
                ],
            )
            st.plotly_chart(fig_donut, width="stretch")


def render_architecture_and_team() -> None:
    with st.container(border=True):
        st.markdown(
            """
            <div class="rv-section-head">
                <span class="rv-section-title">5-Stage Local Geo-Spatial Computer Vision Pipeline</span>
                <span class="rv-stage-badge">100% Offline Execution &bull; Zero Cloud APIs</span>
            </div>
            <div class="rv-arch-flow">
                <div class="rv-arch-node">
                    <span class="rv-arch-step">STAGE 01 &rarr;</span>
                    <span class="rv-arch-title">Data Ingestion</span>
                    <span class="rv-arch-file">app.py</span>
                    <span class="rv-arch-desc">Dashcam &amp; smartphone frame loader with automatic EXIF GPS coordinate extraction.</span>
                </div>
                <div class="rv-arch-node">
                    <span class="rv-arch-step">STAGE 02 &rarr;</span>
                    <span class="rv-arch-title">OpenCV Privacy Filter</span>
                    <span class="rv-arch-file">modules/privacy_filter.py</span>
                    <span class="rv-arch-desc">Haar cascades, YCrCb skin verification, ANPR plate masking &amp; CLAHE road enhancement.</span>
                </div>
                <div class="rv-arch-node">
                    <span class="rv-arch-step">STAGE 03 &rarr;</span>
                    <span class="rv-arch-title">YOLOv8 Detection</span>
                    <span class="rv-arch-file">modules/detector.py</span>
                    <span class="rv-arch-desc">CUDA-accelerated YOLOv8 inference localizing potholes, longitudinal, transverse &amp; alligator cracks.</span>
                </div>
                <div class="rv-arch-node">
                    <span class="rv-arch-step">STAGE 04 &rarr;</span>
                    <span class="rv-arch-title">HPI Scoring Engine</span>
                    <span class="rv-arch-file">modules/hpi_engine.py</span>
                    <span class="rv-arch-desc">Multi-factor 0&ndash;100 composite risk index weighting defect footprint, class severity &amp; traffic density.</span>
                </div>
                <div class="rv-arch-node">
                    <span class="rv-arch-step">STAGE 05 ✓</span>
                    <span class="rv-arch-title">Geospatial Dashboard</span>
                    <span class="rv-arch-file">modules/geo_mapper.py</span>
                    <span class="rv-arch-desc">Interactive Folium command GIS, risk heatmaps, SLA triage queue &amp; municipal CSV reporting.</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.container(border=True):
        st.markdown(
            "<div class='rv-section-head'><span class='rv-section-title'>Hazard Priority Index (HPI) Mathematical Specification</span></div>",
            unsafe_allow_html=True,
        )
        m_left, m_right = st.columns([0.52, 0.48], gap="medium")
        with m_left:
            st.caption("Normalized Defect Footprint & Composite HPI Equations")
            st.latex(
                r"A_{\text{rel}} = \frac{w_{\text{box}} \times h_{\text{box}}}{W_{\text{frame}} \times H_{\text{frame}}}, \qquad S_{\text{area}} = \min\left(1.0,\; \sqrt{\frac{A_{\text{rel}}}{0.12}}\right)"
            )
            st.latex(
                r"\text{HPI} = \min\left(100,\; 100 \cdot \left[\hat{\alpha}\left(0.44 W_c + 0.38 S_{\text{area}} + 0.19 C\right) + \hat{\beta} D_t\right] \cdot M_{\text{density}}\right)"
            )
            st.latex(
                r"\hat{\alpha} = \frac{\alpha}{\alpha + \beta}, \qquad \hat{\beta} = \frac{\beta}{\alpha + \beta}, \qquad M_{\text{density}} = \min\left(1.25,\; 1 + 0.06(N - 1)\right)"
            )
        with m_right:
            legend_df = pd.DataFrame(
                [
                    {"Parameter": "W_c (Class Weight)", "Specification": "Pothole: 1.00 | Alligator: 0.82 | Transverse: 0.62 | Longitudinal: 0.55"},
                    {"Parameter": "D_t (Traffic Density)", "Specification": "Highway: 1.00 | Campus/Hospital: 0.90 | Arterial: 0.85 | Collector: 0.60"},
                    {"Parameter": "α / β Balance", "Specification": "Default α = 0.80 (Structural Severity), β = 0.20 (Traffic Exposure)"},
                    {"Parameter": "Critical Tier", "Specification": "HPI ≥ 70.0 — Immediate Municipal Dispatch (< 24 Hours)"},
                    {"Parameter": "Moderate Tier", "Specification": "40.0 ≤ HPI < 70.0 — Priority Repair (48 – 72 Hours)"},
                    {"Parameter": "Low Tier", "Specification": "0.0 < HPI < 40.0 — Routine Maintenance (14 Days)"},
                ]
            )
            st.dataframe(legend_df, width="stretch", hide_index=True)

    st.write("")
    team_cols = st.columns(4, gap="medium")
    for col, member in zip(team_cols, TEAM_MEMBERS):
        with col:
            st.markdown(
                f"""
                <div class="rv-team-card">
                    <div>
                        <div class="rv-team-name">{html.escape(member['name'])}</div>
                        <div class="rv-team-id">Roll No. {html.escape(member['roll_no'])} &bull; PRN {html.escape(member['prn'])}</div>
                        <div class="rv-team-role">{html.escape(member['domain'])}</div>
                    </div>
                    <div class="rv-team-module">{html.escape(member['modules'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        f"""
        <div class="rv-footer-banner">
            <strong>MIT Academy of Engineering (MITAOE)</strong> &bull;
            Department of Information Technology (SY B.Tech) &bull;
            <strong>Guide: {html.escape(PROJECT_METADATA['guide'])}</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_design_system()
    privacy_filter = load_privacy_engine()
    hpi_engine = HPIEngine(DATA_CSV)
    geo_mapper = GeoMapper()

    with st.sidebar:
        brand_slot = st.container()
        nav_slot = st.container()
        settings_slot = st.container()
        footer_slot = st.container()

    with settings_slot:
        with st.expander("Detection & HPI Settings", expanded=False):
            custom_weights_path = st.text_input(
                "YOLOv8 Weights Path (.pt)",
                value="models/best.pt",
            )
            conf_threshold = st.slider(
                "Confidence Threshold",
                min_value=0.15,
                max_value=0.90,
                value=0.25,
                step=0.05,
            )
            tiled_ensemble = st.toggle(
                "High-Accuracy Tiled Ensemble Mode",
                value=True,
            )
            enable_privacy = st.toggle("Privacy Masking (Faces & Plates)", value=True)
            enable_clahe = st.toggle("CLAHE Contrast Enhancement (Night)", value=False)
            alpha_weight = st.slider(
                "Alpha Weight (Structural α)",
                min_value=0.10,
                max_value=0.95,
                value=0.80,
                step=0.05,
            )
            beta_weight = st.slider(
                "Beta Weight (Traffic β)",
                min_value=0.05,
                max_value=0.90,
                value=0.20,
                step=0.05,
            )

    detector = load_detector_engine(custom_weights_path)
    accel_tag = "CUDA" if torch.cuda.is_available() else "CPU"
    if tiled_ensemble and len(detector.models) >= 2:
        engine_tag = f"YOLOv8 Ensemble ({accel_tag})"
    else:
        engine_tag = f"YOLOv8m ({accel_tag})"
    shield_tag = "Active" if enable_privacy else "Bypassed"
    shield_dot = "rv-dot-green" if enable_privacy else "rv-dot-red"

    with brand_slot:
        st.markdown(
            f"""
            <div class="rv-brand-box">
                <div class="rv-brand-row">
                    <div class="rv-logo-mark">RV</div>
                    <div>
                        <div class="rv-brand-title">R.V AI</div>
                        <div class="rv-brand-sub">Road Vision Command</div>
                    </div>
                </div>
                <div class="rv-sidebar-pills">
                    <span class="rv-status-chip"><span class="rv-dot-green"></span>{engine_tag}</span>
                    <span class="rv-status-chip"><span class="{shield_dot}"></span>Privacy Shield: {shield_tag}</span>
                </div>
            </div>
            <div class="rv-nav-caption">Workspaces</div>
            """,
            unsafe_allow_html=True,
        )

    with nav_slot:
        active_workspace = st.radio(
            "Workspace Navigation",
            options=WORKSPACES,
            index=0,
            label_visibility="collapsed",
        )
        st.write("")

    with footer_slot:
        st.markdown(
            """
            <div class="rv-sidebar-footer">
                <strong>MITAOE</strong> &bull; SY B.Tech IT<br/>
                Guide: <strong>Mr. Dushyant Potdar</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

    incidents_df = hpi_engine.load_incidents()
    summary = hpi_engine.compute_summary_metrics(incidents_df)
    gpu_mode_text = (
        f"Local GPU: {torch.cuda.get_device_name(0)}"
        if torch.cuda.is_available()
        else "Local Software-Only Mode"
    )

    render_top_header(active_workspace, summary, gpu_mode_text)

    if active_workspace == "Command Overview":
        render_command_overview(incidents_df, summary, geo_mapper)
    elif active_workspace == "Road Inspector Studio":
        render_inspector_studio(
            privacy_filter=privacy_filter,
            detector=detector,
            hpi_engine=hpi_engine,
            conf_threshold=conf_threshold,
            tiled_ensemble=tiled_ensemble,
            enable_privacy=enable_privacy,
            enable_clahe=enable_clahe,
            alpha_weight=alpha_weight,
            beta_weight=beta_weight,
        )
    elif active_workspace == "Municipal Dispatch Queue":
        render_dispatch_queue(incidents_df, hpi_engine)
    else:
        render_architecture_and_team()


if __name__ == "__main__":
    main()
