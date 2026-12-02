import argparse
from pathlib import Path
import random
import shutil
import cv2
import numpy as np
import torch
from ultralytics import YOLO


def get_compute_device() -> tuple[str, str]:
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        return ("0", f"CUDA GPU ({gpu_name})")
    return ("cpu", "CPU")


def _draw_road_background(rng: np.random.Generator, width: int = 640, height: int = 480) -> tuple[np.ndarray, int]:
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    horizon_y = int(rng.integers(130, 185))

    sky_top = np.array([rng.integers(195, 240), rng.integers(170, 210), rng.integers(135, 185)], dtype=np.float32)
    sky_bot = np.array([rng.integers(215, 250), rng.integers(205, 235), rng.integers(190, 225)], dtype=np.float32)
    for y in range(horizon_y):
        alpha = float(y) / float(max(horizon_y, 1))
        color = (1.0 - alpha) * sky_top + alpha * sky_bot
        canvas[y, :] = color.astype(np.uint8)

    base_gray = int(rng.integers(68, 118))
    road_h = height - horizon_y
    asphalt = np.full((road_h, width, 3), base_gray, dtype=np.int16)
    grain = rng.normal(0.0, rng.uniform(7.0, 15.0), size=(road_h, width, 1)).astype(np.int16)
    for row in range(road_h):
        depth_shade = int((float(row) / float(max(road_h, 1)) - 0.5) * 22.0)
        asphalt[row, :] += depth_shade
    asphalt = np.clip(asphalt + grain, 28, 175).astype(np.uint8)
    asphalt = cv2.GaussianBlur(asphalt, (3, 3), 0)
    canvas[horizon_y:, :] = asphalt

    vanish_x = int(width * rng.uniform(0.42, 0.58))
    left_edge_bot = int(width * rng.uniform(-0.08, 0.08))
    right_edge_bot = int(width * rng.uniform(0.92, 1.08))
    cv2.line(canvas, (vanish_x - 35, horizon_y), (left_edge_bot, height), (195, 198, 200), 3, cv2.LINE_AA)
    cv2.line(canvas, (vanish_x + 35, horizon_y), (right_edge_bot, height), (195, 198, 200), 3, cv2.LINE_AA)

    for seg in range(5):
        t1 = (seg * 0.2) + 0.04
        t2 = t1 + 0.10
        y1 = int(horizon_y + road_h * (t1 ** 1.35))
        y2 = int(horizon_y + road_h * (t2 ** 1.35))
        x1 = int(vanish_x + (int(width / 2) - vanish_x) * t1)
        x2 = int(vanish_x + (int(width / 2) - vanish_x) * t2)
        thickness = max(2, int(2 + 5 * t2))
        cv2.line(canvas, (x1, y1), (x2, y2), (215, 220, 225), thickness, cv2.LINE_AA)

    for _ in range(int(rng.integers(3, 8))):
        bx = int(rng.integers(10, width - 70))
        bw = int(rng.integers(35, 85))
        bh = int(rng.integers(30, 85))
        by = max(8, horizon_y - bh)
        bcol = (int(rng.integers(95, 155)), int(rng.integers(100, 155)), int(rng.integers(105, 165)))
        cv2.rectangle(canvas, (bx, by), (bx + bw, horizon_y), bcol, -1)

    if rng.random() < 0.35:
        dash_y = int(height * rng.uniform(0.87, 0.93))
        cv2.rectangle(canvas, (0, dash_y), (width, height), (34, 36, 38), -1)

    return canvas, horizon_y


def _stamp_pothole(
    canvas: np.ndarray, rng: np.random.Generator, cx: int, cy: int, rx: int, ry: int
) -> tuple[int, int, int, int]:
    angles = np.linspace(0.0, 2.0 * np.pi, 26, endpoint=False)
    radii_scale = rng.uniform(0.76, 1.18, size=len(angles))
    pts = []
    for ang, scale in zip(angles, radii_scale):
        px = int(round(cx + rx * scale * np.cos(ang)))
        py = int(round(cy + ry * scale * np.sin(ang)))
        pts.append([px, py])
    poly = np.array(pts, dtype=np.int32)

    rim_poly = np.array(
        [[int(cx + (p[0] - cx) * 1.14), int(cy + (p[1] - cy) * 1.14)] for p in pts],
        dtype=np.int32,
    )
    cv2.fillPoly(canvas, [rim_poly], (118, 118, 122), cv2.LINE_AA)
    dark_val = int(rng.integers(18, 42))
    cv2.fillPoly(canvas, [poly], (dark_val, dark_val + 2, dark_val + 4), cv2.LINE_AA)

    inner_pts = np.array(
        [[int(cx + (p[0] - cx) * 0.68), int(cy + (p[1] - cy) * 0.65) + 3] for p in pts],
        dtype=np.int32,
    )
    if rng.random() < 0.48:
        cv2.fillPoly(canvas, [inner_pts], (105, 122, 134), cv2.LINE_AA)
    else:
        cv2.fillPoly(canvas, [inner_pts], (15, 16, 18), cv2.LINE_AA)

    cv2.polylines(canvas, [poly], True, (45, 45, 48), 2, cv2.LINE_AA)

    x, y, w, h = cv2.boundingRect(rim_poly)
    img_h, img_w = canvas.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(img_w, x + w)
    y2 = min(img_h, y + h)
    return (x1, y1, x2, y2)


def _stamp_crack(
    canvas: np.ndarray,
    rng: np.random.Generator,
    crack_class: int,
    horizon_y: int,
) -> tuple[int, int, int, int]:
    img_h, img_w = canvas.shape[:2]
    max_y = int(img_h * 0.86)
    all_pts: list[tuple[int, int]] = []

    if crack_class == 1:
        start_x = int(rng.integers(int(img_w * 0.2), int(img_w * 0.8)))
        start_y = int(rng.integers(horizon_y + 45, int(img_h * 0.56)))
        length_y = int(rng.integers(95, 165))
        steps = 12
        cur_x, cur_y = start_x, start_y
        all_pts.append((cur_x, cur_y))
        for i in range(1, steps + 1):
            nxt_x = int(np.clip(cur_x + rng.integers(-11, 12), 15, img_w - 15))
            nxt_y = int(np.clip(start_y + int(length_y * i / steps), horizon_y + 20, max_y))
            cv2.line(canvas, (cur_x, cur_y), (nxt_x, nxt_y), (22, 22, 24), int(rng.integers(2, 5)), cv2.LINE_AA)
            cur_x, cur_y = nxt_x, nxt_y
            all_pts.append((cur_x, cur_y))

    elif crack_class == 2:
        start_x = int(rng.integers(int(img_w * 0.12), int(img_w * 0.45)))
        start_y = int(rng.integers(horizon_y + 65, max_y - 25))
        length_x = int(rng.integers(140, 270))
        steps = 12
        cur_x, cur_y = start_x, start_y
        all_pts.append((cur_x, cur_y))
        for i in range(1, steps + 1):
            nxt_x = int(np.clip(start_x + int(length_x * i / steps), 12, img_w - 12))
            nxt_y = int(np.clip(cur_y + rng.integers(-8, 9), horizon_y + 30, max_y))
            cv2.line(canvas, (cur_x, cur_y), (nxt_x, nxt_y), (20, 20, 22), int(rng.integers(2, 5)), cv2.LINE_AA)
            cur_x, cur_y = nxt_x, nxt_y
            all_pts.append((cur_x, cur_y))

    else:
        cx = int(rng.integers(int(img_w * 0.22), int(img_w * 0.78)))
        cy = int(rng.integers(horizon_y + 75, max_y - 45))
        span_w = int(rng.integers(110, 200))
        span_h = int(rng.integers(70, 120))
        cols = 5
        rows = 4
        grid: list[list[tuple[int, int]]] = []
        for r in range(rows + 1):
            row_pts: list[tuple[int, int]] = []
            for c in range(cols + 1):
                gx = int(cx - int(span_w / 2) + c * int(span_w / cols) + rng.integers(-9, 10))
                gy = int(cy - int(span_h / 2) + r * int(span_h / rows) + rng.integers(-7, 8))
                gx = int(np.clip(gx, 10, img_w - 10))
                gy = int(np.clip(gy, horizon_y + 25, max_y))
                row_pts.append((gx, gy))
                all_pts.append((gx, gy))
            grid.append(row_pts)
        for r in range(rows + 1):
            for c in range(cols):
                cv2.line(canvas, grid[r][c], grid[r][c + 1], (24, 24, 26), 2, cv2.LINE_AA)
        for r in range(rows):
            for c in range(cols + 1):
                cv2.line(canvas, grid[r][c], grid[r + 1][c], (24, 24, 26), 2, cv2.LINE_AA)

    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    x1 = max(0, min(xs) - 6)
    y1 = max(0, min(ys) - 6)
    x2 = min(img_w, max(xs) + 6)
    y2 = min(img_h, max(ys) + 6)
    return (x1, y1, x2, y2)


def _augment_real_samples(
    sample_dir: Path, dataset_dir: Path, rng: np.random.Generator
) -> None:
    real_specs: dict[str, list[tuple[int, float, float, float, float]]] = {
        "01_alandi_highway_pothole.jpg": [
            (0, 0.436, 0.672, 0.368, 0.158),
        ],
        "02_urban_street_cracks.jpg": [
            (3, 0.315, 0.695, 0.460, 0.510),
            (1, 0.638, 0.670, 0.220, 0.610),
            (2, 0.795, 0.535, 0.245, 0.140),
        ],
        "03_dashcam_privacy_pothole.jpg": [
            (0, 0.236, 0.816, 0.268, 0.145),
        ],
    }

    for fname, boxes in real_specs.items():
        fpath = sample_dir / fname
        if not fpath.exists():
            continue
        base_img = cv2.imread(str(fpath))
        if base_img is None:
            continue
        base_img = cv2.resize(base_img, (640, 480), interpolation=cv2.INTER_AREA)

        for idx in range(28):
            split = "val" if idx >= 22 else "train"
            aug = base_img.copy()
            cur_boxes = list(boxes)

            if rng.random() < 0.5:
                aug = cv2.flip(aug, 1)
                cur_boxes = [(cid, 1.0 - xc, yc, bw, bh) for cid, xc, yc, bw, bh in cur_boxes]

            alpha = float(rng.uniform(0.82, 1.18))
            beta = float(rng.uniform(-18.0, 18.0))
            aug = np.clip(aug.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

            if rng.random() < 0.35:
                aug = cv2.GaussianBlur(aug, (3, 3), 0)

            img_out = dataset_dir / "images" / split / f"real_{fpath.stem}_{idx:03d}.jpg"
            lbl_out = dataset_dir / "labels" / split / f"real_{fpath.stem}_{idx:03d}.txt"
            cv2.imwrite(str(img_out), aug, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            lines = [f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for cid, xc, yc, bw, bh in cur_boxes]
            lbl_out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_synthetic_road_dataset(
    dataset_dir: Path,
    sample_dir: Path | None = None,
    train_count: int = 140,
    val_count: int = 36,
) -> None:
    rng = np.random.default_rng(2026)
    random.seed(2026)

    for split, count in [("train", train_count), ("val", val_count)]:
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(count):
            width, height = 640, 480
            canvas, horizon_y = _draw_road_background(rng, width=width, height=height)
            labels: list[str] = []
            defect_count = int(rng.integers(1, 4))

            for _ in range(defect_count):
                cls_id = int(rng.choice([0, 0, 1, 2, 3]))
                if cls_id == 0:
                    cy = int(rng.integers(horizon_y + 55, int(height * 0.84)))
                    depth_scale = float(cy - horizon_y) / float(max(height - horizon_y, 1))
                    rx = int(rng.integers(26, 68) * (0.55 + 0.65 * depth_scale))
                    ry = max(14, int(rx * rng.uniform(0.42, 0.68)))
                    cx = int(rng.integers(rx + 25, width - rx - 25))
                    x1, y1, x2, y2 = _stamp_pothole(canvas, rng, cx, cy, rx, ry)
                else:
                    x1, y1, x2, y2 = _stamp_crack(canvas, rng, cls_id, horizon_y)

                bw = float(max(x2 - x1, 4)) / float(width)
                bh = float(max(y2 - y1, 4)) / float(height)
                xc = (float(x1) + float(x2)) / (2.0 * float(width))
                yc = (float(y1) + float(y2)) / (2.0 * float(height))
                labels.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

            stem = f"road_{split}_{idx:04d}"
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            (lbl_dir / f"{stem}.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")

    if sample_dir is not None and sample_dir.exists():
        _augment_real_samples(sample_dir, dataset_dir, rng)


def train_road_hazard_model(
    data_yaml: Path,
    base_weights: Path,
    output_best: Path,
    epochs: int = 20,
    batch_size: int = 16,
    imgsz: int = 640,
    prepare_dataset: bool = False,
) -> Path:
    root_dir = Path(__file__).resolve().parent
    dataset_dir = root_dir / "dataset"
    sample_dir = root_dir / "sample_images"

    if prepare_dataset or not (dataset_dir / "images" / "train").exists():
        print("Preparing local road hazard training dataset...")
        generate_synthetic_road_dataset(dataset_dir, sample_dir=sample_dir)

    base_weights.parent.mkdir(parents=True, exist_ok=True)
    device, device_desc = get_compute_device()
    print(f"Training R.V AI YOLOv8 model on {device_desc}...")

    model = YOLO(str(base_weights))
    runs_dir = root_dir / "models" / "runs"
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        device=device,
        project=str(runs_dir),
        name="rv_ai_detector",
        exist_ok=True,
        workers=0,
        verbose=True,
    )

    trained_best = runs_dir / "rv_ai_detector" / "weights" / "best.pt"
    if trained_best.exists():
        output_best.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(trained_best, output_best)
        print(f"Exported custom road hazard weights to: {output_best}")
    return output_best


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="R.V AI YOLOv8 Training Pipeline")
    parser.add_argument("--data", type=str, default="dataset.yaml")
    parser.add_argument("--weights", type=str, default="models/yolov8n.pt")
    parser.add_argument("--output", type=str, default="models/best.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--prepare-dataset", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    train_road_hazard_model(
        data_yaml=project_root / args.data,
        base_weights=project_root / args.weights,
        output_best=project_root / args.output,
        epochs=args.epochs,
        batch_size=args.batch,
        imgsz=args.imgsz,
        prepare_dataset=args.prepare_dataset,
    )
