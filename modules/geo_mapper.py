import html
from branca.element import Element
import folium
from folium.plugins import HeatMap, MarkerCluster
import pandas as pd


class GeoMapper:
    SEVERITY_MARKER_COLORS: dict[str, str] = {
        "Critical": "red",
        "High": "orange",
        "Moderate": "orange",
        "Low": "green",
    }

    SEVERITY_BADGE_RGB: dict[str, str] = {
        "Critical": "rgb(239, 68, 68)",
        "High": "rgb(245, 158, 11)",
        "Moderate": "rgb(245, 158, 11)",
        "Low": "rgb(16, 185, 129)",
    }

    MAP_THEMES: dict[str, str] = {
        "Dark Command GIS": "OpenStreetMap",
        "Satellite Ortho": "Esri.WorldImagery",
        "Urban Street GIS": "Esri.WorldStreetMap",
        "Topographic Terrain": "OpenTopoMap",
    }

    def __init__(self, default_lat: float = 18.6758, default_lon: float = 73.8931) -> None:
        self.default_lat = default_lat
        self.default_lon = default_lon

    @classmethod
    def _build_popup_html(cls, row: pd.Series) -> str:
        incident_id = html.escape(str(row.get("incident_id", "N/A")))
        location = html.escape(str(row.get("location_name", "Unknown Road")))
        hazard = html.escape(str(row.get("hazard_type", "Pothole")))
        severity = html.escape(str(row.get("severity", "Moderate")))
        road_zone = html.escape(str(row.get("road_zone", "Urban Arterial Road")))
        sla = html.escape(str(row.get("repair_sla", "Priority Repair")))
        status = html.escape(str(row.get("status", "Pending")))
        timestamp = html.escape(str(row.get("timestamp", "")))
        hpi_score = float(row.get("hpi_score", 0.0))
        lat = float(row.get("latitude", 0.0))
        lon = float(row.get("longitude", 0.0))
        badge_rgb = cls.SEVERITY_BADGE_RGB.get(str(row.get("severity", "Moderate")), "rgb(100, 116, 139)")

        return (
            "<div style='font-family:Inter,Segoe UI,sans-serif;width:270px;font-size:12.5px;"
            "color:rgb(15, 23, 42);line-height:1.48;'>"
            f"<div style='display:flex;justify-content:space-between;align-items:center;"
            f"margin-bottom:6px;border-bottom:1px solid rgb(226, 232, 240);padding-bottom:5px;'>"
            f"<strong style='font-family:monospace;font-size:13px;'>{incident_id}</strong>"
            f"<span style='background:{badge_rgb};color:white;padding:2px 8px;border-radius:999px;"
            f"font-weight:700;font-size:11px;'>{severity.upper()} {hpi_score:.2f}</span>"
            "</div>"
            f"<div><strong>Corridor:</strong> {location}</div>"
            f"<div><strong>Defect:</strong> {hazard}</div>"
            f"<div><strong>Zone:</strong> {road_zone}</div>"
            f"<div><strong>Dispatch:</strong> {status} &bull; {sla}</div>"
            f"<div style='font-family:monospace;font-size:11.5px;margin-top:3px;'>"
            f"{lat:.5f}, {lon:.5f}</div>"
            f"<div style='color:rgb(100, 116, 139);font-size:11px;margin-top:3px;'>Logged: {timestamp}</div>"
            "</div>"
        )

    def create_hazard_map(
        self,
        df: pd.DataFrame,
        center_lat: float | None = None,
        center_lon: float | None = None,
        zoom_start: int = 12,
        show_heatmap: bool = True,
        cluster_markers: bool = False,
        map_theme: str = "Dark Command GIS",
    ) -> folium.Map:
        if center_lat is None or center_lon is None:
            if not df.empty and "latitude" in df.columns and "longitude" in df.columns:
                lat_val = float(pd.to_numeric(df["latitude"], errors="coerce").dropna().mean())
                lon_val = float(pd.to_numeric(df["longitude"], errors="coerce").dropna().mean())
            else:
                lat_val = self.default_lat
                lon_val = self.default_lon
        else:
            lat_val = float(center_lat)
            lon_val = float(center_lon)

        selected_tile = self.MAP_THEMES.get(map_theme, "OpenStreetMap")
        fmap = folium.Map(
            location=[lat_val, lon_val],
            zoom_start=zoom_start,
            tiles=selected_tile,
            control_scale=True,
        )

        if map_theme == "Dark Command GIS":
            dark_css = (
                "<style>"
                ".leaflet-container { background: rgb(6, 11, 22); }"
                ".leaflet-tile-pane { filter: invert(100%) hue-rotate(180deg) brightness(92%) contrast(90%); }"
                "</style>"
            )
            fmap.get_root().header.add_child(Element(dark_css))

        if df.empty:
            return fmap

        marker_group = folium.FeatureGroup(name="Road Hazard Incidents", show=True)
        target_container = (
            MarkerCluster(name="Clustered Incidents").add_to(marker_group)
            if cluster_markers
            else marker_group
        )

        heat_points: list[list[float]] = []
        for _, row in df.iterrows():
            try:
                lat = float(row["latitude"])
                lon = float(row["longitude"])
                hpi = float(row["hpi_score"])
            except (TypeError, ValueError, KeyError):
                continue

            severity = str(row.get("severity", "Moderate"))
            color = self.SEVERITY_MARKER_COLORS.get(severity, "orange")
            popup_html = self._build_popup_html(row)
            tooltip_text = (
                f"{row.get('incident_id', '')} | {row.get('hazard_type', '')} | "
                f"HPI: {hpi:.2f} ({severity})"
            )

            folium.Marker(
                location=[lat, lon],
                popup=folium.Popup(popup_html, max_width=295),
                tooltip=tooltip_text,
                icon=folium.Icon(color=color, icon="exclamation-sign", prefix="glyphicon"),
            ).add_to(target_container)

            heat_points.append([lat, lon, max(0.15, min(1.0, hpi / 100.0))])

        marker_group.add_to(fmap)

        if show_heatmap and heat_points:
            heatmap_layer = folium.FeatureGroup(name="HPI Risk Heatmap", show=True)
            HeatMap(
                heat_points,
                radius=24,
                blur=16,
                min_opacity=0.35,
                max_zoom=16,
            ).add_to(heatmap_layer)
            heatmap_layer.add_to(fmap)

        return fmap
