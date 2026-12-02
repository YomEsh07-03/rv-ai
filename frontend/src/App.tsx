import {
  type ChangeEvent,
  type DragEvent,
  type KeyboardEvent,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import clsx from "clsx";
import { motion, useReducedMotion } from "motion/react";
import {
  appendCloudIncident,
  downloadIncidentsCsvClient,
  getCloudIncidentsState,
  loadDemoBundle,
  renderSampleScanTriplet,
  runBrowserCanvasScan,
  updateCloudIncidentStatus,
} from "./cloudFallback";
import { CalibrationDisc } from "./components/CalibrationDisc";
import { HazardMap } from "./components/HazardMap";
import type {
  BreakdownCategory,
  CorridorPreset,
  DispatchStatus,
  HazardIncident,
  SamplePreset,
  ScanResponse,
  ScannerTabKey,
  SeverityTier,
} from "./types";

const ENV_API = (import.meta as unknown as { env?: Record<string, string> }).env
  ?.VITE_API_URL;
const IS_LOCAL_HOST =
  typeof window !== "undefined" &&
  (window.location.hostname === "localhost" ||
    window.location.hostname === "127.0.0.1");
const API_BASE = ENV_API ?? (IS_LOCAL_HOST ? "http://localhost:8000" : "");

async function prepareImageForUpload(file: File): Promise<File> {
  if (file.size <= 2_500_000) return file;
  const bitmap = await createImageBitmap(file);
  const maxDim = 1440;
  const scale =
    Math.max(bitmap.width, bitmap.height) > maxDim
      ? maxDim / Math.max(bitmap.width, bitmap.height)
      : 1;
  const cw = Math.max(120, Math.round(bitmap.width * scale));
  const ch = Math.max(90, Math.round(bitmap.height * scale));
  const canvas = document.createElement("canvas");
  canvas.width = cw;
  canvas.height = ch;
  canvas.getContext("2d")!.drawImage(bitmap, 0, 0, cw, ch);
  const blob: Blob = await new Promise((resolve, reject) => {
    canvas.toBlob(
      (b) => (b ? resolve(b) : reject(new Error("Image encode failed"))),
      "image/jpeg",
      0.9
    );
  });
  return new File([blob], file.name.replace(/\.[^.]+$/, ".jpg"), {
    type: "image/jpeg",
  });
}

const DEFAULT_CORRIDORS: CorridorPreset[] = [
  {
    name: "Moshi Alandi Highway Junction",
    latitude: 18.6789,
    longitude: 73.8542,
    road_zone: "National / State Highway",
    traffic_density: 0.95,
  },
  {
    name: "Pune Nashik Highway Bhosari",
    latitude: 18.6298,
    longitude: 73.8475,
    road_zone: "National / State Highway",
    traffic_density: 0.95,
  },
  {
    name: "Dighi Vishrantwadi Stretch",
    latitude: 18.6185,
    longitude: 73.8764,
    road_zone: "National / State Highway",
    traffic_density: 0.90,
  },
  {
    name: "MITAOE Main Gate Road Alandi",
    latitude: 18.6752,
    longitude: 73.8925,
    road_zone: "School / Hospital / Campus Zone",
    traffic_density: 0.85,
  },
  {
    name: "Alandi Dehu Phata Road",
    latitude: 18.6815,
    longitude: 73.8840,
    road_zone: "Urban Arterial Road",
    traffic_density: 0.85,
  },
  {
    name: "Indrayani River Bridge Approach Alandi",
    latitude: 18.6773,
    longitude: 73.8974,
    road_zone: "Urban Arterial Road",
    traffic_density: 0.80,
  },
  {
    name: "Charholi Budruk Collector Street",
    latitude: 18.6513,
    longitude: 73.9081,
    road_zone: "Residential / Collector Street",
    traffic_density: 0.60,
  },
];

const DEFAULT_SAMPLES: SamplePreset[] = [
  {
    key: "highway_pothole",
    label: "Highway Pothole",
    corridor: "Moshi Alandi Highway Junction",
  },
  {
    key: "cracked_street",
    label: "Cracked Street",
    corridor: "Alandi Dehu Phata Road",
  },
  {
    key: "dashcam_plate",
    label: "Dashcam Plate",
    corridor: "MITAOE Main Gate Road Alandi",
  },
];

const INITIAL_BREAKDOWN: BreakdownCategory[] = [
  { key: "POTHOLES", defect: "Pothole", weight: 1.0, tone: "orange", count: 0 },
  { key: "ALLIGATOR CRACKS", defect: "Alligator Crack", weight: 0.85, tone: "yellow", count: 0 },
  { key: "TRANSVERSE CRACKS", defect: "Transverse Crack", weight: 0.6, tone: "blue", count: 0 },
  { key: "LONGITUDINAL CRACKS", defect: "Longitudinal Crack", weight: 0.6, tone: "pink", count: 0 },
  { key: "SURFACE WEAR", defect: "Surface Wear", weight: 0.3, tone: "ink", count: 0 },
];

const NAV_ITEMS = [
  { label: "Scan Road", href: "#scanner" },
  { label: "Hazard Log", href: "#hazards" },
  { label: "Breakdown", href: "#breakdown" },
  { label: "Hazard Map", href: "#map" },
  { label: "Method", href: "#method" },
  { label: "Team", href: "#team" },
];

const TEAM_ROSTER = [
  {
    name: "Shrawani Kale",
    roll: "Roll 201",
    prn: "PRN 202501080176",
    role: "OpenCV Image Processing and Privacy Filter",
    modulePath: "modules/privacy_filter.py",
  },
  {
    name: "Asisa Singh",
    roll: "Roll 202",
    prn: "PRN 202501080181",
    role: "YOLOv8 Model Training and Detection Engine",
    modulePath: "modules/detector.py · train_model.py",
  },
  {
    name: "Yomesh Nitin Raut",
    roll: "Roll 203",
    prn: "PRN 202501080186",
    role: "Hazard Priority Index Algorithm",
    modulePath: "modules/hpi_engine.py",
  },
  {
    name: "Pranv Balokar",
    roll: "Roll 188",
    prn: "PRN 202501080114",
    role: "Web Interface and Geospatial Mapping",
    modulePath: "api.py · frontend · modules/geo_mapper.py",
  },
];

const TAB_DEFS: { key: ScannerTabKey; label: string }[] = [
  { key: "detected", label: "DETECTED" },
  { key: "privacy_masked", label: "PRIVACY MASKED" },
  { key: "original", label: "ORIGINAL" },
];

function cleanCopy(raw: string): string {
  return String(raw || "")
    .replace(/[-\u2010-\u2015]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function classifyUnitScore(score: number): SeverityTier {
  if (score >= 0.38) return "CRITICAL";
  if (score >= 0.24) return "MODERATE";
  return "LOW";
}

function severityBgClass(sev: SeverityTier): string {
  if (sev === "CRITICAL") return "bg-labelOrange text-onLabel";
  if (sev === "MODERATE") return "bg-labelYellow text-onLabel";
  return "bg-labelPink text-onLabel";
}

function barBgClass(tone: BreakdownCategory["tone"]): string {
  if (tone === "orange") return "bg-labelOrange text-onLabel";
  if (tone === "yellow") return "bg-labelYellow text-onLabel";
  if (tone === "blue") return "bg-labelBlue text-onLabel";
  if (tone === "pink") return "bg-labelPink text-onLabel";
  return "bg-ink text-onLabel";
}

function nextDispatchStatus(current: DispatchStatus): DispatchStatus {
  if (current === "PENDING") return "DISPATCHED";
  if (current === "DISPATCHED") return "FIXED";
  return "PENDING";
}

function statusPillClasses(status: DispatchStatus): string {
  if (status === "FIXED") return "bg-labelBlue text-onLabel";
  if (status === "DISPATCHED") return "bg-labelYellow text-onLabel";
  return "bg-surface text-ink border border-line hover:bg-labelPink hover:text-onLabel";
}

export default function App() {
  const prefersReducedMotion = useReducedMotion();
  const mobileDialogRef = useRef<HTMLDialogElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const tabRefs = useRef<Record<ScannerTabKey, HTMLButtonElement | null>>({
    detected: null,
    privacy_masked: null,
    original: null,
  });

  const backendOnlineRef = useRef<boolean>(true);
  const [cudaOnline, setCudaOnline] = useState(true);
  const [corridors, setCorridors] = useState<CorridorPreset[]>(DEFAULT_CORRIDORS);
  const [samples, setSamples] = useState<SamplePreset[]>(DEFAULT_SAMPLES);

  const [selectedCorridor, setSelectedCorridor] = useState<string>(
    DEFAULT_CORRIDORS[0].name
  );
  const [activeTab, setActiveTab] = useState<ScannerTabKey>("detected");
  const [activeSampleKey, setActiveSampleKey] = useState<string>("highway_pothole");
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [dragActive, setDragActive] = useState(false);

  const [confThreshold, setConfThreshold] = useState<number>(0.25);
  const [alphaWeight, setAlphaWeight] = useState<number>(0.7);
  const [trafficOverride, setTrafficOverride] = useState<number>(0.95);
  const [settingsOpen, setSettingsOpen] = useState<boolean>(false);

  const [scanning, setScanning] = useState<boolean>(false);
  const [scanResult, setScanResult] = useState<ScanResponse | null>(null);
  const [scanNotice, setScanNotice] = useState<string>("");

  const [incidents, setIncidents] = useState<HazardIncident[]>([]);
  const [breakdown, setBreakdown] = useState<BreakdownCategory[]>(INITIAL_BREAKDOWN);
  const [selectedCategory, setSelectedCategory] = useState<string | null>(null);
  const [mapSeverityFilter, setMapSeverityFilter] = useState<"ALL" | SeverityTier>("ALL");
  const [loggingHazard, setLoggingHazard] = useState<boolean>(false);

  const fetchIncidents = useCallback(async () => {
    if (backendOnlineRef.current) {
      try {
        const resp = await fetch(`${API_BASE}/api/incidents`);
        if (resp.ok) {
          const data = await resp.json();
          if (Array.isArray(data.incidents)) setIncidents(data.incidents);
          if (Array.isArray(data.breakdown)) setBreakdown(data.breakdown);
          return;
        }
      } catch {
        backendOnlineRef.current = false;
      }
    }
    const cloud = await getCloudIncidentsState();
    setIncidents(cloud.incidents);
    setBreakdown(cloud.breakdown);
  }, []);

  const executeScan = useCallback(
    async (opts: {
      sampleKey?: string;
      file?: File | null;
      corridorName?: string;
      conf?: number;
      alpha?: number;
      traffic?: number;
    }) => {
      setScanning(true);
      setScanNotice("");
      const targetCorridor = opts.corridorName ?? selectedCorridor;
      const preset =
        corridors.find((c) => c.name === targetCorridor) ?? corridors[0];
      const td = opts.traffic ?? trafficOverride ?? preset.traffic_density;
      const aVal = opts.alpha ?? alphaWeight;
      const cVal = opts.conf ?? confThreshold;

      try {
        if (backendOnlineRef.current) {
          const form = new FormData();
          form.append("corridor", targetCorridor);
          form.append("conf", String(cVal));
          form.append("alpha", String(aVal));
          form.append("traffic_density", String(td));

          if (opts.file) {
            const safeFile = await prepareImageForUpload(opts.file);
            form.append("file", safeFile);
          } else {
            const chosenKey =
              opts.sampleKey || activeSampleKey || "highway_pothole";
            form.append("sample_key", chosenKey);
            if (!IS_LOCAL_HOST) {
              const sResp = await fetch(`/scans/${chosenKey}.webp`);
              if (sResp.ok) {
                const sBlob = await sResp.blob();
                form.append("file", sBlob, `${chosenKey}.webp`);
              }
            }
          }

          const resp = await fetch(`${API_BASE}/api/scan`, {
            method: "POST",
            body: form,
          });
          if (resp.ok) {
            const data: ScanResponse = await resp.json();
            setScanResult(data);
            setActiveTab("detected");
            return;
          }
          backendOnlineRef.current = false;
        }

        if (opts.file) {
          const edgeRes = await runBrowserCanvasScan({
            file: opts.file,
            corridor: preset,
            alpha: aVal,
            traffic: td,
            conf: cVal,
          });
          setScanResult(edgeRes);
          setActiveTab("detected");
          return;
        }

        const bundle = await loadDemoBundle();
        const key = opts.sampleKey || activeSampleKey || "highway_pothole";
        const precomputed =
          bundle.sample_scans[key] || bundle.sample_scans.highway_pothole;
        if (precomputed) {
          const rendered = await renderSampleScanTriplet({
            seed: precomputed,
            corridor: preset,
            alpha: aVal,
            traffic: td,
            conf: cVal,
          });
          setScanResult(rendered);
          setActiveTab("detected");
        }
      } catch {
        setScanNotice("COULD NOT PROCESS ROAD PHOTO");
      } finally {
        setScanning(false);
      }
    },
    [
      activeSampleKey,
      alphaWeight,
      confThreshold,
      corridors,
      selectedCorridor,
      trafficOverride,
    ]
  );

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const healthResp = await fetch(`${API_BASE}/api/health`);
        if (healthResp.ok && active) {
          backendOnlineRef.current = true;
          const hData = await healthResp.json();
          setCudaOnline(Boolean(hData.cuda_available));
          if (Array.isArray(hData.corridors) && hData.corridors.length > 0) {
            setCorridors(hData.corridors);
          }
          if (Array.isArray(hData.samples) && hData.samples.length > 0) {
            setSamples(hData.samples);
          }
        } else {
          backendOnlineRef.current = false;
        }
      } catch {
        backendOnlineRef.current = false;
      }

      if (!backendOnlineRef.current && active) {
        try {
          const bundle = await loadDemoBundle();
          if (bundle.corridors.length > 0) setCorridors(bundle.corridors);
          if (bundle.samples.length > 0) setSamples(bundle.samples);
          setCudaOnline(true);
        } catch {
          setCudaOnline(false);
        }
      }

      if (!active) return;
      await fetchIncidents();
      await executeScan({
        sampleKey: "highway_pothole",
        corridorName: "Moshi Alandi Highway Junction",
        conf: 0.25,
        alpha: 0.7,
        traffic: 0.95,
      });
    })();
    return () => {
      active = false;
    };
  }, []);

  const liveMetrics = useMemo(() => {
    const beta = Number((1 - alphaWeight).toFixed(2));
    if (!scanResult || scanResult.hazards_count === 0) {
      return {
        hpi: 0,
        severity: "LOW" as SeverityTier,
        beta,
        areaRatio: 0,
        classWeight: 0.3,
        equation: `HPI = (${alphaWeight.toFixed(2)} x 0.000 x 0.30) + (${beta.toFixed(2)} x ${trafficOverride.toFixed(2)}) = 0.00`,
      };
    }
    const areaR = scanResult.relative_area;
    const sArea = Math.min(1, Math.sqrt(Math.max(0, areaR) / 0.12));
    const wC = scanResult.class_weight;
    const rawHpi = alphaWeight * sArea * wC + beta * trafficOverride;
    const clampedHpi = Number(Math.min(1, Math.max(0, rawHpi)).toFixed(2));
    const sev = classifyUnitScore(clampedHpi);
    return {
      hpi: clampedHpi,
      severity: sev,
      beta,
      areaRatio: areaR,
      classWeight: wC,
      equation: `HPI = (${alphaWeight.toFixed(2)} x ${sArea.toFixed(3)} x ${wC.toFixed(2)}) + (${beta.toFixed(2)} x ${trafficOverride.toFixed(2)}) = ${clampedHpi.toFixed(2)}`,
    };
  }, [alphaWeight, scanResult, trafficOverride]);

  const filteredIncidents = useMemo(() => {
    return incidents.filter((row) => {
      if (selectedCategory && row.category_key !== selectedCategory) return false;
      if (mapSeverityFilter !== "ALL" && row.severity !== mapSeverityFilter) {
        return false;
      }
      return true;
    });
  }, [incidents, mapSeverityFilter, selectedCategory]);

  const handleSamplePick = async (sample: SamplePreset) => {
    setUploadedFile(null);
    setActiveSampleKey(sample.key);
    setSelectedCorridor(sample.corridor);
    const matched =
      corridors.find((c) => c.name === sample.corridor) ?? corridors[0];
    setTrafficOverride(matched.traffic_density);
    await executeScan({
      sampleKey: sample.key,
      file: null,
      corridorName: sample.corridor,
      traffic: matched.traffic_density,
    });
  };

  const handleFileChosen = async (file: File | undefined) => {
    if (!file) return;
    setUploadedFile(file);
    setActiveSampleKey("");
    await executeScan({
      file,
      corridorName: selectedCorridor,
      traffic: trafficOverride,
    });
  };

  const handleFileInput = async (e: ChangeEvent<HTMLInputElement>) => {
    const chosen = e.target.files?.[0];
    await handleFileChosen(chosen);
  };

  const handleDrop = async (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragActive(false);
    const dropped = e.dataTransfer.files?.[0];
    await handleFileChosen(dropped);
  };

  const handleCorridorChange = (e: ChangeEvent<HTMLSelectElement>) => {
    const nextName = e.target.value;
    setSelectedCorridor(nextName);
    const matched = corridors.find((c) => c.name === nextName);
    if (matched) {
      setTrafficOverride(matched.traffic_density);
    }
  };

  const handleLogToHazardMap = async () => {
    if (!scanResult || scanResult.hazards_count === 0 || loggingHazard) return;
    setLoggingHazard(true);
    setScanNotice("");
    try {
      const matched =
        corridors.find((c) => c.name === selectedCorridor) ?? corridors[0];
      const useExif = scanResult.exif_gps_used;
      const lat = useExif ? scanResult.latitude : matched.latitude;
      const lon = useExif ? scanResult.longitude : matched.longitude;

      if (backendOnlineRef.current) {
        const resp = await fetch(`${API_BASE}/api/incidents`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            corridor: selectedCorridor,
            latitude: lat,
            longitude: lon,
            road_zone: matched.road_zone,
            defect_class: scanResult.dominant_defect,
            hazards_count: scanResult.hazards_count,
            confidence: scanResult.mean_confidence,
            relative_area: scanResult.relative_area,
            hpi: liveMetrics.hpi,
            severity: liveMetrics.severity,
            privacy_blurs: scanResult.privacy_blurs,
          }),
        });
        if (resp.ok) {
          const data = await resp.json();
          if (Array.isArray(data.incidents)) setIncidents(data.incidents);
          if (Array.isArray(data.breakdown)) setBreakdown(data.breakdown);
          const dispId = data.created?.display_id
            ? cleanCopy(data.created.display_id)
            : "NEW RECORD";
          setScanNotice(`LOGGED ${dispId} TO HAZARD MAP AND CSV`);
          return;
        }
        backendOnlineRef.current = false;
      }

      const cloudRes = await appendCloudIncident({
        currentRows: incidents,
        corridor: selectedCorridor,
        latitude: lat,
        longitude: lon,
        road_zone: matched.road_zone,
        defect_class: scanResult.dominant_defect,
        hazards_count: scanResult.hazards_count,
        confidence: scanResult.mean_confidence,
        relative_area: scanResult.relative_area,
        hpi: liveMetrics.hpi,
        severity: liveMetrics.severity,
        privacy_blurs: scanResult.privacy_blurs,
      });
      setIncidents(cloudRes.incidents);
      setBreakdown(cloudRes.breakdown);
      setScanNotice(
        `LOGGED ${cleanCopy(cloudRes.created.display_id)} TO HAZARD MAP`
      );
    } catch {
      setScanNotice("COULD NOT WRITE TO INCIDENTS LOG");
    } finally {
      setLoggingHazard(false);
    }
  };

  const handleToggleRowStatus = async (item: HazardIncident) => {
    const nextSt = nextDispatchStatus(item.status);
    try {
      if (backendOnlineRef.current) {
        const resp = await fetch(
          `${API_BASE}/api/incidents/${encodeURIComponent(item.id)}`,
          {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ status: nextSt }),
          }
        );
        if (resp.ok) {
          const data = await resp.json();
          if (Array.isArray(data.incidents)) setIncidents(data.incidents);
          if (Array.isArray(data.breakdown)) setBreakdown(data.breakdown);
          return;
        }
        backendOnlineRef.current = false;
      }
      const next = updateCloudIncidentStatus(incidents, item.id, nextSt);
      setIncidents(next.incidents);
      setBreakdown(next.breakdown);
    } catch {
      return;
    }
  };

  const handleExportCsv = () => {
    if (backendOnlineRef.current) {
      window.location.href = `${API_BASE}/api/incidents/export`;
      return;
    }
    downloadIncidentsCsvClient(incidents);
  };

  const handleTabKeyDown = (
    e: KeyboardEvent<HTMLButtonElement>,
    idx: number
  ) => {
    let targetIdx: number | null = null;
    if (e.key === "ArrowRight") targetIdx = (idx + 1) % TAB_DEFS.length;
    if (e.key === "ArrowLeft")
      targetIdx = (idx - 1 + TAB_DEFS.length) % TAB_DEFS.length;
    if (e.key === "Home") targetIdx = 0;
    if (e.key === "End") targetIdx = TAB_DEFS.length - 1;
    if (targetIdx !== null) {
      e.preventDefault();
      const nextKey = TAB_DEFS[targetIdx].key;
      setActiveTab(nextKey);
      tabRefs.current[nextKey]?.focus();
    }
  };

  const scrollToScannerAndSample = async () => {
    document.getElementById("scanner")?.scrollIntoView({
      behavior: prefersReducedMotion ? "auto" : "smooth",
    });
    const sample = samples[0] ?? DEFAULT_SAMPLES[0];
    await handleSamplePick(sample);
  };

  const openMobileMenu = () => {
    const dlg = mobileDialogRef.current;
    if (dlg && !dlg.open) {
      dlg.showModal();
    }
  };

  const closeMobileMenu = () => {
    const dlg = mobileDialogRef.current;
    if (dlg && dlg.open) {
      dlg.close();
    }
  };

  const heroWords = ["DETECT", "SCORE", "REPAIR"];

  return (
    <div className="min-h-full bg-paper text-ink">
      <div className="flex min-h-[40px] w-full items-center bg-labelYellow px-4 py-2 text-onLabel">
        <div className="container-board mono-spec font-medium">
          {cudaOnline
            ? "LOCAL CUDA ENGINE ACTIVE · ZERO CLOUD COST · ALANDI PUNE ROAD NETWORK"
            : "LOCAL SOFTWARE ENGINE ACTIVE · ZERO CLOUD COST · ALANDI PUNE ROAD NETWORK"}
        </div>
      </div>

      <header className="sticky top-0 z-50 h-[72px] w-full border-b border-line bg-paper">
        <div className="container-board flex h-full items-center justify-between gap-6">
          <a
            href="#top"
            className="font-display text-[32px] uppercase leading-none tracking-tight text-ink no-underline"
          >
            R.V AI
          </a>

          <nav
            aria-label="Primary sections"
            className="hidden items-center gap-7 md:flex"
          >
            {NAV_ITEMS.map((item) => (
              <a
                key={item.href}
                href={item.href}
                className="font-sans text-[16px] font-medium text-ink no-underline hover:text-labelYellow"
              >
                {item.label}
              </a>
            ))}
          </nav>

          <div className="hidden items-center md:flex">
            <button
              type="button"
              onClick={handleExportCsv}
              className="btn-secondary"
            >
              Export CSV
            </button>
          </div>

          <button
            type="button"
            onClick={openMobileMenu}
            className="btn-secondary md:hidden"
            aria-controls="mobile-site-menu"
          >
            Menu
          </button>
        </div>
      </header>

      <dialog
        id="mobile-site-menu"
        ref={mobileDialogRef}
        aria-labelledby="mobile-menu-title"
        className="mobile-nav-dialog"
      >
        <div className="flex min-h-full flex-col justify-between bg-paper p-6 text-ink">
          <div className="flex items-center justify-between border-b border-line pb-5">
            <h1
              id="mobile-menu-title"
              className="font-display text-[32px] uppercase leading-none"
            >
              R.V AI
            </h1>
            <form method="dialog">
              <button type="submit" className="btn-secondary" autoFocus>
                Close
              </button>
            </form>
          </div>

          <nav aria-label="Mobile sections" className="my-8 flex flex-col gap-4">
            {NAV_ITEMS.map((item) => (
              <a
                key={item.href}
                href={item.href}
                onClick={closeMobileMenu}
                className="font-display text-[48px] uppercase leading-[0.95] text-ink no-underline hover:text-labelOrange"
              >
                {item.label}
              </a>
            ))}
          </nav>

          <div className="border-t border-line pt-6">
            <button
              type="button"
              onClick={() => {
                closeMobileMenu();
                handleExportCsv();
              }}
              className="btn-primary w-full"
            >
              Export CSV
            </button>
          </div>
        </div>
      </dialog>

      <main id="top">
        <section
          className="w-full border-b border-line bg-paper py-10 md:py-12"
          style={{ minHeight: "clamp(560px, 58vw, 740px)" }}
        >
          <div className="container-board flex flex-col justify-between">
            <div className="relative flex flex-col">
              <motion.div
                className="display-poster text-ink"
                initial={prefersReducedMotion ? false : { x: -48, opacity: 0 }}
                animate={{ x: 0, opacity: 1 }}
                transition={
                  prefersReducedMotion
                    ? { duration: 0 }
                    : { duration: 0.5, delay: 0, ease: [0.22, 1, 0.36, 1] }
                }
              >
                {heroWords[0]}
              </motion.div>

              <motion.div
                className="display-poster text-ink"
                initial={prefersReducedMotion ? false : { x: -48, opacity: 0 }}
                animate={{ x: 0, opacity: 1 }}
                transition={
                  prefersReducedMotion
                    ? { duration: 0 }
                    : { duration: 0.5, delay: 0.08, ease: [0.22, 1, 0.36, 1] }
                }
              >
                {heroWords[1]}
              </motion.div>

              <motion.div
                className="display-poster text-ink"
                initial={prefersReducedMotion ? false : { x: -48, opacity: 0 }}
                animate={{ x: 0, opacity: 1 }}
                transition={
                  prefersReducedMotion
                    ? { duration: 0 }
                    : { duration: 0.5, delay: 0.16, ease: [0.22, 1, 0.36, 1] }
                }
              >
                {heroWords[2]}
              </motion.div>

              <div className="pointer-events-auto z-10 hidden md:absolute md:right-2 md:top-[64%] md:flex md:-translate-y-1/2">
                <CalibrationDisc size={220} />
              </div>

              <div className="mt-6 flex justify-start md:hidden">
                <CalibrationDisc size={140} />
              </div>
            </div>

            <div className="mt-8 flex flex-col items-start justify-between gap-6 border-t border-line pt-6 lg:flex-row lg:items-end">
              <p className="max-w-[740px] text-[17px] leading-[1.55] text-ink">
                Automated road defect detection for urban municipalities. Every
                dashcam frame is privacy masked, scanned with YOLOv8 and ranked
                by hazard priority before crews roll out.
              </p>
              <a href="#scanner" className="btn-primary shrink-0">
                Scan a road photo
              </a>
            </div>
          </div>
        </section>

        <section
          id="scanner"
          className="section-pad w-full border-b border-line bg-surface"
        >
          <div className="container-board grid grid-cols-1 gap-10 lg:grid-cols-12 lg:items-start">
            <div className="lg:col-span-7">
              <div
                role="tablist"
                aria-label="Road scan inspection view"
                className="flex overflow-x-auto"
                {...({
                  focusgroup: "tablist nomemory",
                } as Record<string, string>)}
              >
                {TAB_DEFS.map((tab, idx) => {
                  const selected = activeTab === tab.key;
                  return (
                    <button
                      key={tab.key}
                      ref={(el) => {
                        tabRefs.current[tab.key] = el;
                      }}
                      type="button"
                      role="tab"
                      id={`scan-tab-${tab.key}`}
                      aria-selected={selected}
                      tabIndex={selected ? 0 : -1}
                      onClick={() => setActiveTab(tab.key)}
                      onKeyDown={(e) => handleTabKeyDown(e, idx)}
                      className="scanner-tab"
                      {...(selected
                        ? ({ focusgroupstart: "" } as Record<string, string>)
                        : {})}
                    >
                      {tab.label}
                    </button>
                  );
                })}
              </div>

              <div className="scanner-panels">
                {TAB_DEFS.map((tab) => {
                  const selected = activeTab === tab.key;
                  const imgSrc = scanResult?.images?.[tab.key] || "";
                  return (
                    <div
                      key={tab.key}
                      role="tabpanel"
                      aria-labelledby={`scan-tab-${tab.key}`}
                      hidden={!selected}
                      tabIndex={selected ? 0 : undefined}
                    >
                      <div className="relative flex aspect-[4/3] w-full items-center justify-center border border-line bg-paper">
                        {scanning ? (
                          <div className="mono-spec px-6 text-center text-labelYellow">
                            RUNNING LOCAL OPENCV PRIVACY SHIELD AND YOLOV8 PASS
                          </div>
                        ) : imgSrc ? (
                          <img
                            src={imgSrc}
                            alt={`${tab.label} street scan result`}
                            className="h-full w-full object-contain"
                          />
                        ) : (
                          <p className="px-6 text-center text-[17px] text-muted">
                            Drop a street or dashcam image here, or pick a
                            sample below.
                          </p>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>

              <div className="mt-4 flex flex-col gap-3">
                <div
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragActive(true);
                  }}
                  onDragLeave={() => setDragActive(false)}
                  onDrop={handleDrop}
                  onClick={() => fileInputRef.current?.click()}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      fileInputRef.current?.click();
                    }
                  }}
                  role="button"
                  tabIndex={0}
                  aria-label="Upload street or dashcam photo"
                  className={clsx(
                    "flex cursor-pointer flex-col justify-between gap-2 border p-4 sm:flex-row sm:items-center",
                    dragActive
                      ? "border-labelYellow bg-paper"
                      : "border-line bg-paper hover:border-ink"
                  )}
                >
                  <span className="text-[16px] text-ink">
                    {uploadedFile
                      ? `Loaded photo: ${cleanCopy(uploadedFile.name)}`
                      : "Drop a street or dashcam image here, or pick a sample below."}
                  </span>
                  <span className="mono-spec shrink-0 bg-ink px-3 py-1.5 font-medium text-onLabel">
                    CHOOSE PHOTO
                  </span>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="image/jpeg,image/png,image/webp"
                    onChange={handleFileInput}
                    className="sr-only"
                  />
                </div>

                <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                  {samples.map((sample) => {
                    const isCurrent =
                      !uploadedFile && activeSampleKey === sample.key;
                    return (
                      <button
                        key={sample.key}
                        type="button"
                        onClick={() => handleSamplePick(sample)}
                        disabled={scanning}
                        className={clsx(
                          "border px-4 py-3 text-left font-sans text-[15px] font-bold uppercase tracking-[0.06em]",
                          isCurrent
                            ? "border-labelYellow bg-labelYellow text-onLabel"
                            : "border-line bg-paper text-ink hover:bg-labelPink hover:text-onLabel"
                        )}
                      >
                        {sample.label}
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>

            <div className="flex flex-col gap-5 lg:col-span-5">
              <h2 className="section-heading text-ink">SCAN A ROAD</h2>

              <div className="flex flex-col gap-2">
                <label
                  htmlFor="corridor-select"
                  className="mono-spec text-muted"
                >
                  SURVEY CORRIDOR{" "}
                  {scanResult?.exif_gps_used ? "· EXIF GPS LOCKED" : ""}
                </label>
                <select
                  id="corridor-select"
                  value={selectedCorridor}
                  onChange={handleCorridorChange}
                  className="h-[50px] w-full border border-line bg-paper px-4 font-sans text-[16px] font-medium text-ink"
                >
                  {corridors.map((c) => (
                    <option key={c.name} value={c.name}>
                      {cleanCopy(c.name)}
                    </option>
                  ))}
                </select>
              </div>

              <div
                className={clsx(
                  "flex items-center justify-between px-5 py-4",
                  severityBgClass(liveMetrics.severity)
                )}
              >
                <span className="font-display text-[36px] uppercase leading-none">
                  {liveMetrics.severity}
                </span>
                <span className="mono-spec font-medium text-onLabel">
                  {scanResult && scanResult.hazards_count > 0
                    ? `${cleanCopy(scanResult.dominant_defect)} · AREA ${scanResult.area_pct.toFixed(1)}%`
                    : "CLEAR SURFACE"}
                </span>
              </div>

              <div className="divide-y divide-line border border-line bg-paper">
                <div className="flex items-center justify-between gap-4 px-4 py-3">
                  <span className="mono-spec text-muted">Hazards detected</span>
                  <span className="mono-spec font-medium text-ink">
                    {scanResult
                      ? `${scanResult.hazards_count} FOUND`
                      : "0 FOUND"}
                  </span>
                </div>
                <div className="flex items-center justify-between gap-4 px-4 py-3">
                  <span className="mono-spec text-muted">Top HPI score</span>
                  <span className="mono-spec font-medium text-ink">
                    {liveMetrics.hpi.toFixed(2)}
                  </span>
                </div>
                <div className="flex items-center justify-between gap-4 px-4 py-3">
                  <span className="mono-spec text-muted">Privacy shield</span>
                  <span className="mono-spec font-medium text-ink">
                    {scanResult
                      ? `${scanResult.privacy_blurs} BLURS (${scanResult.faces_blurred} FACE · ${scanResult.plates_blurred} PLATE)`
                      : "ACTIVE"}
                  </span>
                </div>
                <div className="flex items-center justify-between gap-4 px-4 py-3">
                  <span className="mono-spec text-muted">Active engine</span>
                  <span className="mono-spec font-medium text-ink">
                    {scanResult
                      ? `${cleanCopy(scanResult.active_engine)} · ${Math.round(scanResult.inference_ms)} MS`
                      : cudaOnline
                        ? "YOLOV8 CUDA READY"
                        : "YOLOV8 CPU READY"}
                  </span>
                </div>
              </div>

              <div className="flex flex-col gap-3 sm:flex-row">
                <button
                  type="button"
                  onClick={handleLogToHazardMap}
                  disabled={
                    !scanResult ||
                    scanResult.hazards_count === 0 ||
                    scanning ||
                    loggingHazard
                  }
                  className="btn-primary flex-1"
                >
                  {loggingHazard ? "Saving record" : "Log to hazard map"}
                </button>

                <button
                  type="button"
                  aria-expanded={settingsOpen}
                  aria-controls="scanner-settings-panel"
                  onClick={() => setSettingsOpen((prev) => !prev)}
                  className="btn-secondary"
                >
                  Settings and formula
                </button>
              </div>

              {scanNotice ? (
                <div
                  role="status"
                  className="mono-spec border border-line bg-paper px-4 py-2.5 text-labelYellow"
                >
                  {cleanCopy(scanNotice)}
                </div>
              ) : null}

              {settingsOpen ? (
                <div
                  id="scanner-settings-panel"
                  className="flex flex-col gap-4 border border-line bg-paper p-4"
                >
                  <div className="flex flex-col gap-1.5">
                    <label
                      htmlFor="conf-slider"
                      className="mono-spec flex justify-between text-ink"
                    >
                      <span>CONFIDENCE THRESHOLD</span>
                      <span>{confThreshold.toFixed(2)}</span>
                    </label>
                    <input
                      id="conf-slider"
                      type="range"
                      min="0.15"
                      max="0.70"
                      step="0.05"
                      value={confThreshold}
                      onChange={(e) => setConfThreshold(Number(e.target.value))}
                      onMouseUp={() =>
                        executeScan({
                          file: uploadedFile,
                          sampleKey: activeSampleKey,
                          conf: confThreshold,
                        })
                      }
                      onTouchEnd={() =>
                        executeScan({
                          file: uploadedFile,
                          sampleKey: activeSampleKey,
                          conf: confThreshold,
                        })
                      }
                      className="w-full"
                    />
                  </div>

                  <div className="flex flex-col gap-1.5">
                    <label
                      htmlFor="alpha-slider"
                      className="mono-spec flex justify-between text-ink"
                    >
                      <span>ALPHA STRUCTURAL WEIGHT</span>
                      <span>{alphaWeight.toFixed(2)}</span>
                    </label>
                    <input
                      id="alpha-slider"
                      type="range"
                      min="0.20"
                      max="0.90"
                      step="0.05"
                      value={alphaWeight}
                      onChange={(e) => setAlphaWeight(Number(e.target.value))}
                      className="w-full"
                    />
                  </div>

                  <div className="flex flex-col gap-1.5">
                    <label
                      htmlFor="traffic-slider"
                      className="mono-spec flex justify-between text-ink"
                    >
                      <span>TRAFFIC DENSITY OVERRIDE</span>
                      <span>{trafficOverride.toFixed(2)}</span>
                    </label>
                    <input
                      id="traffic-slider"
                      type="range"
                      min="0.20"
                      max="1.00"
                      step="0.05"
                      value={trafficOverride}
                      onChange={(e) =>
                        setTrafficOverride(Number(e.target.value))
                      }
                      className="w-full"
                    />
                  </div>

                  <div className="bg-labelBlue p-3.5 text-onLabel">
                    <div className="mono-spec font-medium text-onLabel">
                      {liveMetrics.equation}
                    </div>
                  </div>
                </div>
              ) : null}
            </div>
          </div>
        </section>

        <section
          id="hazards"
          className="section-pad w-full border-b border-line bg-paper"
        >
          <div className="container-board">
            <div className="mb-8 flex flex-col justify-between gap-4 border-b border-line pb-6 md:flex-row md:items-end">
              <h2 className="section-heading text-ink">LOGGED HAZARDS</h2>
              <div className="flex flex-wrap items-center gap-4">
                <span className="mono-spec text-muted">
                  ALANDI PUNE CORRIDOR LOG · {filteredIncidents.length} OF{" "}
                  {incidents.length} RECORDS
                </span>
                {(selectedCategory || mapSeverityFilter !== "ALL") && (
                  <button
                    type="button"
                    onClick={() => {
                      setSelectedCategory(null);
                      setMapSeverityFilter("ALL");
                    }}
                    className="mono-spec bg-labelYellow px-3 py-1.5 font-medium text-onLabel"
                  >
                    CLEAR FILTER
                  </button>
                )}
              </div>
            </div>

            <div className="border-t border-line">
              {filteredIncidents.length === 0 ? (
                <div className="border-b border-line py-10 text-[17px] text-muted">
                  No logged road hazards match the active filter.
                </div>
              ) : (
                filteredIncidents.map((item, idx) => (
                  <motion.div
                    key={item.id}
                    data-sev={item.severity}
                    className="hazard-row flex flex-col gap-4 py-4 md:flex-row md:items-center md:justify-between"
                    initial={
                      prefersReducedMotion ? false : { opacity: 0, y: 12 }
                    }
                    animate={{ opacity: 1, y: 0 }}
                    transition={
                      prefersReducedMotion
                        ? { duration: 0 }
                        : {
                            duration: 0.28,
                            delay: Math.min(idx, 14) * 0.04,
                            ease: "easeOut",
                          }
                    }
                  >
                    <div className="flex items-start gap-4 md:items-center">
                      <div
                        className={clsx(
                          "flex h-[72px] w-[72px] shrink-0 flex-col items-center justify-center",
                          severityBgClass(item.severity)
                        )}
                      >
                        <span className="mono-spec font-medium leading-none text-onLabel">
                          HPI
                        </span>
                        <span className="font-mono text-[20px] font-medium leading-tight text-onLabel">
                          {item.hpi.toFixed(2)}
                        </span>
                      </div>

                      <div className="flex flex-col gap-1">
                        <div className="font-sans text-[18px] font-bold leading-snug text-ink">
                          {cleanCopy(item.corridor)} ·{" "}
                          {cleanCopy(item.defect_class)}
                        </div>
                        <div className="mono-spec text-muted">
                          {cleanCopy(item.display_id)} ·{" "}
                          {cleanCopy(item.gps_text)}
                        </div>
                      </div>
                    </div>

                    <div className="flex flex-wrap items-center gap-4 pl-0 md:pl-4">
                      <span className="mono-spec text-ink">
                        AREA {item.area_pct.toFixed(1)}%
                      </span>
                      <span className="mono-spec text-muted">
                        CONF {item.conf_pct.toFixed(1)}%
                      </span>
                      <button
                        type="button"
                        onClick={() => handleToggleRowStatus(item)}
                        className={clsx(
                          "mono-spec min-w-[126px] px-3.5 py-2 font-medium",
                          statusPillClasses(item.status)
                        )}
                        aria-label={`Change dispatch status for ${cleanCopy(item.display_id)}, currently ${item.status}`}
                      >
                        {item.status}
                      </button>
                    </div>
                  </motion.div>
                ))
              )}
            </div>

            <div className="mt-8">
              <a
                href="#map"
                className="mono-spec inline-block border-b border-labelYellow pb-1 font-medium text-ink no-underline hover:text-labelYellow"
              >
                Jump to full hazard map
              </a>
            </div>
          </div>
        </section>

        <section
          id="breakdown"
          className="w-full border-b border-line bg-paper pt-16"
        >
          <div className="container-board mb-8 flex flex-col justify-between gap-3 md:flex-row md:items-end">
            <h2 className="section-heading text-ink">DEFECT BREAKDOWN</h2>
            <p className="mono-spec text-muted">
              SELECT ANY BAR TO FILTER LOGGED HAZARDS AND LIVE MAP
            </p>
          </div>

          <div className="flex w-full flex-col border-t border-onLabel">
            {breakdown.map((bar) => {
              const active = selectedCategory === bar.key;
              return (
                <button
                  key={bar.key}
                  type="button"
                  aria-pressed={active}
                  onClick={() =>
                    setSelectedCategory((prev) =>
                      prev === bar.key ? null : bar.key
                    )
                  }
                  className={clsx(
                    "breakdown-bar w-full cursor-pointer border-b border-onLabel py-7 text-left",
                    barBgClass(bar.tone)
                  )}
                >
                  <div className="container-board breakdown-bar-inner flex flex-col justify-between gap-3 md:flex-row md:items-center">
                    <span className="breakdown-title">{bar.key}</span>
                    <span className="mono-spec font-medium text-onLabel">
                      WEIGHT {bar.weight.toFixed(2)} · {bar.count} LOGGED
                      {active ? " · FILTER ACTIVE" : ""}
                    </span>
                  </div>
                </button>
              );
            })}
          </div>
        </section>

        <section
          id="map"
          className="section-pad w-full border-b border-line bg-paper"
        >
          <div className="container-board">
            <div className="mb-6 flex flex-col justify-between gap-4 lg:flex-row lg:items-end">
              <div>
                <h2 className="section-heading text-ink">HAZARD MAP</h2>
                <p className="mono-spec mt-3 text-muted">
                  Every logged road defect plotted by GPS and sized by its live
                  Hazard Priority Index.
                </p>
              </div>

              <div
                role="group"
                aria-label="Filter hazard map by severity"
                className="flex flex-wrap gap-2"
              >
                {(["ALL", "CRITICAL", "MODERATE", "LOW"] as const).map(
                  (tier) => {
                    const pressed = mapSeverityFilter === tier;
                    return (
                      <button
                        key={tier}
                        type="button"
                        aria-pressed={pressed}
                        onClick={() => setMapSeverityFilter(tier)}
                        className={clsx(
                          "mono-spec border px-4 py-2.5 font-medium",
                          pressed
                            ? tier === "CRITICAL"
                              ? "border-labelOrange bg-labelOrange text-onLabel"
                              : tier === "MODERATE"
                                ? "border-labelYellow bg-labelYellow text-onLabel"
                                : tier === "LOW"
                                  ? "border-labelPink bg-labelPink text-onLabel"
                                  : "border-ink bg-ink text-onLabel"
                            : "border-line bg-surface text-ink hover:border-ink"
                        )}
                      >
                        {tier}
                      </button>
                    );
                  }
                )}
              </div>
            </div>

            <HazardMap incidents={filteredIncidents} />

            <div className="mt-6 flex flex-wrap items-center justify-between gap-4">
              <span className="mono-spec text-muted">
                PLOTTING {filteredIncidents.length} GPS PINS ACROSS ALANDI PUNE
              </span>
              <button
                type="button"
                onClick={handleExportCsv}
                className="btn-secondary"
              >
                Export municipal CSV
              </button>
            </div>
          </div>
        </section>

        <section
          id="method"
          className="section-pad w-full border-b border-onLabel bg-labelBlue text-onLabel"
        >
          <div className="container-board">
            <h2 className="section-heading text-onLabel">
              HAZARD PRIORITY INDEX
            </h2>

            <p className="mt-6 max-w-[820px] text-[18px] font-medium leading-[1.55] text-onLabel">
              Detection counts alone tell a city nothing about urgency. R.V AI
              scores every defect from zero to one by combining its relative
              frame area, structural severity weight and local traffic density
              so repair budgets hit dangerous corridors first.
            </p>

            <div className="mt-8 border-2 border-onLabel bg-ink px-5 py-4 text-onLabel">
              <div className="mono-spec font-medium text-onLabel">
                HPI = (0.70 x RELATIVE AREA x CLASS WEIGHT) + (0.30 x TRAFFIC
                DENSITY)
              </div>
            </div>

            <div className="mt-10 grid grid-cols-1 gap-6 border-t-2 border-onLabel pt-8 md:grid-cols-3">
              <div className="flex flex-col gap-2">
                <span className="font-display text-[44px] leading-none text-onLabel">
                  01
                </span>
                <p className="text-[17px] font-medium leading-[1.5] text-onLabel">
                  OpenCV blurs every detected human face and license plate
                  before analysis.
                </p>
              </div>

              <div className="flex flex-col gap-2">
                <span className="font-display text-[44px] leading-none text-onLabel">
                  02
                </span>
                <p className="text-[17px] font-medium leading-[1.5] text-onLabel">
                  Local YOLOv8 weights locate potholes and cracks at full road
                  resolution.
                </p>
              </div>

              <div className="flex flex-col gap-2">
                <span className="font-display text-[44px] leading-none text-onLabel">
                  03
                </span>
                <p className="text-[17px] font-medium leading-[1.5] text-onLabel">
                  HPI ranks every defect and logs its GPS pin straight to the
                  dispatch map.
                </p>
              </div>
            </div>

            <div className="mt-10">
              <button
                type="button"
                onClick={scrollToScannerAndSample}
                className="btn-primary"
              >
                Run sample scan
              </button>
            </div>
          </div>
        </section>

        <section
          id="team"
          className="section-pad w-full border-b border-line bg-surface"
        >
          <div className="container-board">
            <h2 className="section-heading mb-10 text-ink">
              PROJECT TEAM AND SPECS
            </h2>

            <div className="grid grid-cols-1 gap-10 md:grid-cols-12">
              <div className="flex flex-col justify-between gap-4 border border-line bg-paper p-6 md:col-span-5">
                <div className="flex flex-col gap-3">
                  <div className="font-sans text-[20px] font-bold text-ink">
                    MIT Academy of Engineering, Alandi, Pune
                  </div>
                  <div className="text-[17px] text-ink">
                    Department of Information Technology · Guide: Mr. Dushyant
                    Potdar
                  </div>
                  <div className="text-[17px] text-muted">
                    Local stack: Python, PyTorch, YOLOv8, OpenCV, FastAPI,
                    React, Leaflet
                  </div>
                  <div className="text-[17px] text-labelYellow">
                    Deployment cost: zero rupees on local RTX GPU hardware
                  </div>
                </div>
              </div>

              <div className="divide-y divide-line border border-line bg-paper md:col-span-7">
                {TEAM_ROSTER.map((member) => (
                  <div key={member.prn} className="flex flex-col gap-1 p-5">
                    <div className="font-sans text-[18px] font-bold text-ink">
                      {member.name} · {member.role}
                    </div>
                    <div className="mono-spec text-muted">
                      {member.roll} · {member.prn} · {member.modulePath}
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="mono-spec mt-8 border-t border-line pt-5 text-muted">
              100% SOFTWARE PIPELINE · PRIVACY BY DESIGN · ZERO CLOUD COST
            </div>
          </div>
        </section>
      </main>

      <footer className="w-full bg-paper py-10">
        <div className="container-board flex flex-col gap-2 text-[15px] text-muted">
          <div>R.V AI, MIT Academy of Engineering, Alandi, Pune</div>
          <div className="flex flex-wrap gap-5">
            <a
              href="#scanner"
              className="text-ink no-underline hover:text-labelYellow"
            >
              Scan Road
            </a>
            <a
              href="#map"
              className="text-ink no-underline hover:text-labelYellow"
            >
              Hazard Map
            </a>
            <a
              href="#method"
              className="text-ink no-underline hover:text-labelYellow"
            >
              Method
            </a>
          </div>
          <div>SY B.Tech Information Technology, AY 2025 to 2026</div>
        </div>
      </footer>
    </div>
  );
}
