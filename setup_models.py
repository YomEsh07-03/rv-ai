import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


MODEL_SPECS = [
    {
        "label": "Primary Multi-Class Road Anomaly Model",
        "repo_id": "Logesshhh/road-anomaly-pothole-yolov8m",
        "filename": "pothole_yolov8.pt",
        "target": "pothole_yolov8m.pt",
    },
    {
        "label": "Secondary RDD Multi-Class Distress Model",
        "repo_id": "vinothvikas1987/pothole-detection-yolov8",
        "filename": "best.pt",
        "target": "rdd_yolov8s.pt",
    },
    {
        "label": "Specialist Pothole Backup Model",
        "repo_id": "Samdutse/pothole-yolov8",
        "filename": "best.pt",
        "target": "pothole_specialist.pt",
    },
]


def ensure_huggingface_hub() -> None:
    if importlib.util.find_spec("huggingface_hub") is None:
        print("Installing missing dependency: huggingface_hub...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "huggingface_hub"])


def resolve_and_download(repo_id: str, preferred_file: str, dest_path: Path) -> bool:
    from huggingface_hub import HfApi, hf_hub_download

    try:
        cached = hf_hub_download(repo_id=repo_id, filename=preferred_file)
        shutil.copy2(cached, dest_path)
        return True
    except Exception as primary_err:
        print(f"Direct download of {preferred_file} from {repo_id} reported: {primary_err}")
        try:
            api = HfApi()
            repo_files = api.list_repo_files(repo_id=repo_id)
            pt_candidates = [f for f in repo_files if f.lower().endswith(".pt")]
            if not pt_candidates:
                print(f"No .pt weights found in repository {repo_id}.")
                return False
            chosen_file = pt_candidates[0]
            for cand in pt_candidates:
                if Path(cand).name == preferred_file:
                    chosen_file = cand
                    break
            print(f"Falling back to discovered weight file '{chosen_file}' in {repo_id}...")
            cached = hf_hub_download(repo_id=repo_id, filename=chosen_file)
            shutil.copy2(cached, dest_path)
            return True
        except Exception as fallback_err:
            print(f"Skipping {repo_id}: {fallback_err}")
            return False


def verify_yolo_checkpoint(weight_path: Path) -> tuple[bool, dict]:
    from ultralytics import YOLO

    try:
        if not weight_path.exists() or weight_path.stat().st_size < 1024:
            return (False, {})
        model = YOLO(str(weight_path))
        names = getattr(model, "names", {})
        return (True, dict(names) if isinstance(names, dict) else {})
    except Exception as err:
        print(f"Verification failed for {weight_path.name}: {err}")
        return (False, {})


def setup_models() -> list[Path]:
    ensure_huggingface_hub()

    root_dir = Path(__file__).resolve().parent
    models_dir = root_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    existing_best = models_dir / "best.pt"
    local_backup = models_dir / "rv_ai_local_backup.pt"
    if existing_best.exists() and not local_backup.exists():
        shutil.copy2(existing_best, local_backup)

    verified_paths: list[Path] = []

    for spec in MODEL_SPECS:
        target_path = models_dir / spec["target"]
        print(f"\n[{spec['label']}] {spec['repo_id']} -> models/{spec['target']}")

        if target_path.exists() and target_path.stat().st_size > 100_000:
            ok, names = verify_yolo_checkpoint(target_path)
            if ok:
                size_mb = target_path.stat().st_size / float(1024 * 1024)
                print(f"  Already present & verified ({size_mb:.2f} MB) | Classes: {names}")
                verified_paths.append(target_path)
                continue

        downloaded = resolve_and_download(spec["repo_id"], spec["filename"], target_path)
        if not downloaded:
            continue

        ok, names = verify_yolo_checkpoint(target_path)
        if ok:
            size_mb = target_path.stat().st_size / float(1024 * 1024)
            print(f"  Verified {target_path.name} ({size_mb:.2f} MB) | Classes: {names}")
            verified_paths.append(target_path)
        else:
            target_path.unlink(missing_ok=True)

    if verified_paths:
        primary = verified_paths[0]
        shutil.copy2(primary, existing_best)
        print(f"\nActive primary weights saved to: {existing_best} (from {primary.name})")
    elif existing_best.exists():
        print(f"\nRetaining existing weights at: {existing_best}")
    else:
        print("\nWarning: No pretrained models were downloaded and models/best.pt was not found.")

    return verified_paths


if __name__ == "__main__":
    setup_models()
