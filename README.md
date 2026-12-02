# R.V AI (Road Vision AI) — Geo-Spatial Computer Vision for Urban Infrastructure Monitoring

**Institution:** MIT Academy of Engineering (MITAOE), Department of Information Technology (SY B.Tech)  
**Project Guide:** Mr. Dushyant Potdar  
**Live Cloud Deployment (Vercel):** https://rv-ai-pi.vercel.app  
**Execution Architecture:** Dual-Mode Web Platform — 100% Local CUDA GPU Pipeline (`api.py` + `frontend/`) with Cloud Demo Bundle on Vercel

---

## 1. Project Overview

**R.V AI (Road Vision AI)** is an end-to-end computer vision, privacy-preserving image processing, data science prioritization, and geo-spatial decision-support platform designed for automated urban road infrastructure monitoring.

Given dashcam or street-level road imagery, R.V AI executes four integrated stages locally:

1. **Automated Visual Privacy Anonymization (`modules/privacy_filter.py`):** Detects and anonymizes human faces and vehicle license plates using OpenCV Haar Cascade classifiers combined with high-contrast morphological plate detection and dual-stage pixelation + Gaussian blur. Also provides optional LAB-space CLAHE road contrast enhancement.
2. **GPU-Accelerated YOLOv8 Road Hazard Detection (`modules/detector.py`, `train_model.py`):** Runs Ultralytics YOLOv8 on local NVIDIA RTX CUDA hardware to detect and localize four structural road damage classes:
   - `Pothole`
   - `Longitudinal Crack`
   - `Transverse Crack`
   - `Alligator Crack`
3. **Hazard Priority Index (HPI) Engine (`modules/hpi_engine.py`):** Computes an objective `0–100` municipal repair priority score combining defect structural weight, normalized frame surface area ratio, road functional zone criticality, detection confidence, and multi-defect cluster density, mapping each incident to an actionable repair SLA.
4. **Interactive Geo-Spatial Dashboard (`app.py`, `modules/geo_mapper.py`):** Visualizes geo-tagged road defects across the Alandi–Pune corridor using Streamlit, Folium multi-layer GIS maps, HPI risk heatmaps, marker clustering, and Plotly analytics.

---

## 2. Team Members & Strict Module Ownership

| Sr. | Student Name | Roll No. | PRN | Engineering Responsibility | Owned Source Files |
| :--- | :--- | :---: | :---: | :--- | :--- |
| 1 | **Shrawani Kale** | 201 | `202501080176` | Image Processing & OpenCV Privacy Filter | `modules/privacy_filter.py` |
| 2 | **Asisa Singh** | 202 | `202501080181` | YOLOv8 ML Training & Detection Engine | `modules/detector.py`, `train_model.py` |
| 3 | **Yomesh Nitin Raut** | 203 | `202501080186` | Data Science & Hazard Priority Index Engine | `modules/hpi_engine.py` |
| 4 | **Pranv Balokar** | 188 | `202501080114` | Web Dashboard, FastAPI Bridge & Geospatial Mapping | `frontend/`, `api.py`, `app.py`, `modules/geo_mapper.py` |

---

## 3. Directory Structure

```text
RV_AI_Project/
├── app.py
├── train_model.py
├── dataset.yaml
├── requirements.txt
├── run_app.bat
├── README.md
├── modules/
│   ├── __init__.py
│   ├── privacy_filter.py
│   ├── detector.py
│   ├── hpi_engine.py
│   └── geo_mapper.py
├── models/
│   ├── best.pt
│   └── yolov8n.pt
├── data/
│   └── incidents.csv
└── sample_images/
    ├── 01_alandi_highway_pothole.jpg
    ├── 02_urban_street_cracks.jpg
    └── 03_dashcam_privacy_pothole.jpg
```

---

## 4. Hazard Priority Index (HPI) Formulation

For each detected defect, the **Hazard Priority Index** ($\text{HPI} \in [0, 100]$) is computed as:

$$\text{HPI} = \min\left(100,\; 100 \times \left(0.35 S_{\text{type}} + 0.30 S_{\text{area}} + 0.20 S_{\text{zone}} + 0.15 C_{\text{conf}}\right) \times M_{\text{density}}\right)$$

where:
- $S_{\text{type}} \in \{1.00, 0.82, 0.62, 0.55\}$ represents structural severity weights for `Pothole`, `Alligator Crack`, `Transverse Crack`, and `Longitudinal Crack`.
- $S_{\text{area}} = \min\left(1.0, \sqrt{\frac{A_{\text{bbox}} / A_{\text{frame}}}{0.12}}\right)$ normalizes the defect's relative surface footprint.
- $S_{\text{zone}} \in [0.45, 1.00]$ weights road traffic criticality (`National / State Highway`, `School / Hospital / Campus Zone`, `Urban Arterial Road`, `Residential / Collector Street`, `Rural / Service Lane`).
- $C_{\text{conf}} \in [0, 1]$ is the YOLOv8 detection confidence.
- $M_{\text{density}} = \min(1.25, 1 + 0.06(N - 1))$ scales priority when $N$ defects co-occur in the same roadway frame.

| HPI Range | Severity Tier | Municipal Repair SLA |
| :--- | :--- | :--- |
| `75.0 – 100.0` | **Critical** | Immediate Dispatch (< 24 Hours) |
| `55.0 – 74.99` | **High** | Priority Repair (48 – 72 Hours) |
| `35.0 – 54.99` | **Moderate** | Scheduled Maintenance (7 – 14 Days) |
| `0.01 – 34.99` | **Low** | Routine Inspection (30 Days) |

---

## 5. Local Environment Setup (Windows 11 + NVIDIA RTX CUDA)

```powershell
cd RV_AI_Project
python -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\venv\Scripts\pip.exe install -r requirements.txt
```

---

## 6. Running the Application & Model Training

### One-Click Launch (Windows — FastAPI GPU Backend + React Vite Frontend)
Double-click `run_app.bat` or run:
```powershell
.\run_app.bat
```
Starts `api.py` on `http://localhost:8000` (CUDA YOLOv8 ensemble + OpenCV privacy filter) and the React + Vite frontend on `http://localhost:5173`.

### Manual CLI Launch
```powershell
.\venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
cd frontend
npm run dev
```

### Training / Re-Training Custom YOLOv8 Weights (`models/best.pt`)
```powershell
.\venv\Scripts\python.exe train_model.py --data dataset.yaml --epochs 20 --batch 16 --prepare-dataset
```
