from modules.privacy_filter import PrivacyFilter
from modules.detector import RoadDefectDetector, RoadHazardDetector
from modules.hpi_engine import HPIEngine
from modules.geo_mapper import GeoMapper

PROJECT_METADATA = {
    "title": "R.V AI (Road Vision AI) — Geo-Spatial Computer Vision for Urban Infrastructure Monitoring",
    "short_title": "R.V AI (Road Vision AI)",
    "institution": "MIT Academy of Engineering (MITAOE), Department of Information Technology (SY B.Tech)",
    "guide": "Mr. Dushyant Potdar",
}

TEAM_MEMBERS = [
    {
        "name": "Shrawani Kale",
        "roll_no": "201",
        "prn": "202501080176",
        "domain": "Image Processing & OpenCV Privacy Filter",
        "modules": "modules/privacy_filter.py",
    },
    {
        "name": "Asisa Singh",
        "roll_no": "202",
        "prn": "202501080181",
        "domain": "YOLOv8 ML Training & Detection Engine",
        "modules": "modules/detector.py, train_model.py",
    },
    {
        "name": "Yomesh Nitin Raut",
        "roll_no": "203",
        "prn": "202501080186",
        "domain": "Data Science & Hazard Priority Index Engine",
        "modules": "modules/hpi_engine.py",
    },
    {
        "name": "Pranv Balokar",
        "roll_no": "188",
        "prn": "202501080114",
        "domain": "Streamlit Web Dashboard & Folium Geospatial Mapping",
        "modules": "app.py, modules/geo_mapper.py",
    },
]

__all__ = [
    "PrivacyFilter",
    "RoadDefectDetector",
    "RoadHazardDetector",
    "HPIEngine",
    "GeoMapper",
    "PROJECT_METADATA",
    "TEAM_MEMBERS",
]
