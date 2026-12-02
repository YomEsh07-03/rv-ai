import { useEffect, useRef } from "react";
import L from "leaflet";
import type { HazardIncident } from "../types";

interface HazardMapProps {
  incidents: HazardIncident[];
}

function markerFill(severity: HazardIncident["severity"]): string {
  if (severity === "CRITICAL") return "#F06522";
  if (severity === "MODERATE") return "#F4C13D";
  return "#F29BB8";
}

function escapeHtml(raw: string): string {
  return String(raw)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function HazardMap({ incidents }: HazardMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const layerRef = useRef<L.LayerGroup | null>(null);

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;

    const map = L.map(containerRef.current, {
      center: [18.662, 73.882],
      zoom: 12,
      scrollWheelZoom: false,
    });

    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "OPENSTREETMAP · ALANDI PUNE",
      maxZoom: 19,
    }).addTo(map);

    const group = L.layerGroup().addTo(map);
    mapRef.current = map;
    layerRef.current = group;

    return () => {
      map.remove();
      mapRef.current = null;
      layerRef.current = null;
    };
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    const group = layerRef.current;
    if (!map || !group) return;

    group.clearLayers();
    const bounds: L.LatLngTuple[] = [];

    incidents.forEach((item) => {
      const fill = markerFill(item.severity);
      const radius = Math.max(8, Math.min(20, Math.round(7 + item.hpi * 13)));
      const marker = L.circleMarker([item.latitude, item.longitude], {
        radius,
        color: "#0D0D0D",
        weight: 2,
        fillColor: fill,
        fillOpacity: 0.94,
      });

      const popupHtml = `
        <div style="min-width:220px;font-family:'Archivo',sans-serif;color:#F1ECE2;">
          <div style="display:inline-block;background:${fill};color:#0D0D0D;font-family:'JetBrains Mono',monospace;font-size:14px;font-weight:500;padding:3px 8px;text-transform:uppercase;letter-spacing:0.04em;margin-bottom:8px;">
            ${escapeHtml(item.severity)} · HPI ${item.hpi.toFixed(2)}
          </div>
          <div style="font-weight:700;font-size:17px;line-height:1.25;margin-bottom:4px;">
            ${escapeHtml(item.defect_class)}
          </div>
          <div style="font-size:15px;color:#F1ECE2;margin-bottom:8px;">
            ${escapeHtml(item.corridor)}
          </div>
          <div style="font-family:'JetBrains Mono',monospace;font-size:14px;color:#A7A29A;text-transform:uppercase;letter-spacing:0.04em;">
            <div>${escapeHtml(item.display_id)} · AREA ${item.area_pct.toFixed(1)}%</div>
            <div>${escapeHtml(item.timestamp_label)}</div>
          </div>
        </div>
      `;

      marker.bindPopup(popupHtml, { closeButton: true });
      marker.addTo(group);
      bounds.push([item.latitude, item.longitude]);
    });

    if (bounds.length > 1) {
      map.fitBounds(bounds, { padding: [36, 36], maxZoom: 14 });
    } else if (bounds.length === 1) {
      map.setView(bounds[0], 14);
    }
  }, [incidents]);

  return (
    <div
      ref={containerRef}
      className="h-[480px] w-full border border-line bg-paper"
      aria-label="Alandi Pune municipal road hazard map"
    />
  );
}
