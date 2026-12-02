from pathlib import Path
from typing import Any
import cv2
import numpy as np


class PrivacyFilter:
    def __init__(self) -> None:
        self.has_cascades = hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data")
        if self.has_cascades:
            cascade_root = Path(cv2.data.haarcascades)
            self.frontal_face_cascade = cv2.CascadeClassifier(
                str(cascade_root / "haarcascade_frontalface_default.xml")
            )
            self.profile_face_cascade = cv2.CascadeClassifier(
                str(cascade_root / "haarcascade_profileface.xml")
            )
            self.plate_cascade = cv2.CascadeClassifier(
                str(cascade_root / "haarcascade_russian_plate_number.xml")
            )
        else:
            self.frontal_face_cascade = None
            self.profile_face_cascade = None
            self.plate_cascade = None

    @staticmethod
    def _compute_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
        ax, ay, aw, ah = box_a
        bx, by, bw, bh = box_b
        x1 = max(ax, bx)
        y1 = max(ay, by)
        x2 = min(ax + aw, bx + bw)
        y2 = min(ay + ah, by + bh)
        inter_w = max(0, x2 - x1)
        inter_h = max(0, y2 - y1)
        inter_area = float(inter_w * inter_h)
        if inter_area <= 0.0:
            return 0.0
        union_area = float(aw * ah + bw * bh) - inter_area
        return inter_area / max(union_area, 1.0)

    def _deduplicate_boxes(
        self, boxes: list[tuple[int, int, int, int]], iou_threshold: float = 0.25
    ) -> list[tuple[int, int, int, int]]:
        if not boxes:
            return []
        sorted_boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
        kept: list[tuple[int, int, int, int]] = []
        for candidate in sorted_boxes:
            cx, cy, cw, ch = candidate
            inside_existing = any(
                cx >= ex - 6 and cy >= ey - 6 and cx + cw <= ex + ew + 6 and cy + ch <= ey + eh + 6
                for ex, ey, ew, eh in kept
            )
            if inside_existing:
                continue
            if all(self._compute_iou(candidate, existing) < iou_threshold for existing in kept):
                kept.append(candidate)
        return kept

    @staticmethod
    def _is_plausible_face(patch_bgr: np.ndarray) -> bool:
        if patch_bgr.size == 0:
            return False
        ph, pw = patch_bgr.shape[:2]
        cy1, cy2 = int(ph * 0.15), max(int(ph * 0.15) + 1, int(ph * 0.85))
        cx1, cx2 = int(pw * 0.18), max(int(pw * 0.18) + 1, int(pw * 0.82))
        core = patch_bgr[cy1:cy2, cx1:cx2]
        if core.size == 0:
            return False

        ycrcb = cv2.cvtColor(core, cv2.COLOR_BGR2YCrCb)
        cr = ycrcb[:, :, 1]
        cb = ycrcb[:, :, 2]
        skin_mask = (cr >= 135) & (cr <= 178) & (cb >= 77) & (cb <= 126)
        skin_ratio = float(np.mean(skin_mask))

        gray_core = cv2.cvtColor(core, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray_core, cv2.CV_64F).var())
        contrast_std = float(np.std(gray_core))

        return skin_ratio >= 0.42 and sharpness >= 320.0 and contrast_std >= 22.0

    def _detect_faces(
        self, image_bgr: np.ndarray, gray_eq: np.ndarray
    ) -> list[tuple[int, int, int, int]]:
        img_h, img_w = gray_eq.shape[:2]
        upper_limit_h = int(img_h * 0.80)
        roi = gray_eq[:upper_limit_h, :]
        candidates: list[tuple[int, int, int, int]] = []

        if self.frontal_face_cascade is not None and not self.frontal_face_cascade.empty():
            frontal = self.frontal_face_cascade.detectMultiScale(
                roi,
                scaleFactor=1.08,
                minNeighbors=6,
                minSize=(28, 28),
                maxSize=(int(img_w * 0.28), int(img_h * 0.38)),
            )
            for x, y, w, h in frontal:
                patch = image_bgr[int(y) : int(y + h), int(x) : int(x + w)]
                if self._is_plausible_face(patch):
                    candidates.append((int(x), int(y), int(w), int(h)))

        if self.profile_face_cascade is not None and not self.profile_face_cascade.empty():
            profile = self.profile_face_cascade.detectMultiScale(
                roi,
                scaleFactor=1.10,
                minNeighbors=7,
                minSize=(30, 30),
                maxSize=(int(img_w * 0.28), int(img_h * 0.38)),
            )
            for x, y, w, h in profile:
                patch = image_bgr[int(y) : int(y + h), int(x) : int(x + w)]
                if self._is_plausible_face(patch):
                    candidates.append((int(x), int(y), int(w), int(h)))

        return self._deduplicate_boxes(candidates, iou_threshold=0.25)

    @staticmethod
    def _detect_anpr_character_bands(
        image_bgr: np.ndarray, gray: np.ndarray
    ) -> list[tuple[int, int, int, int]]:
        img_h, img_w = gray.shape[:2]
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]

        bh_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 7))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, bh_kernel)

        grad_x = cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=3)
        grad_x = np.absolute(grad_x)
        max_val = float(np.max(grad_x))
        if max_val <= 1.0:
            return []
        grad_u8 = np.clip((grad_x / max_val) * 255.0, 0, 255).astype(np.uint8)
        grad_u8 = cv2.GaussianBlur(grad_u8, (5, 5), 0)

        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 5))
        closed = cv2.morphologyEx(grad_u8, cv2.MORPH_CLOSE, close_kernel)
        _, thresh = cv2.threshold(closed, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        thresh = cv2.erode(thresh, None, iterations=1)
        thresh = cv2.dilate(thresh, None, iterations=2)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        found: list[tuple[int, int, int, int]] = []

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w < 46 or h < 13 or w > int(img_w * 0.32) or h > int(img_h * 0.11):
                continue
            if y < int(img_h * 0.22) or y + h > int(img_h * 0.78):
                continue
            aspect = float(w) / float(max(h, 1))
            if aspect < 2.5 or aspect > 6.5:
                continue

            patch_gray = gray[y : y + h, x : x + w]
            patch_sat = sat[y : y + h, x : x + w]
            p80 = float(np.percentile(patch_gray, 80))
            p15 = float(np.percentile(patch_gray, 15))
            mean_sat = float(np.mean(patch_sat))

            transitions = np.mean(np.abs(np.diff(patch_gray.astype(np.float32), axis=1)) > 28.0)
            if p80 >= 145.0 and p15 <= 92.0 and mean_sat <= 95.0 and transitions >= 0.12:
                pad_w = max(4, int(w * 0.06))
                pad_h = max(3, int(h * 0.14))
                px = max(0, x - pad_w)
                py = max(0, y - pad_h)
                pw = min(img_w - px, w + 2 * pad_w)
                ph = min(img_h - py, h + 2 * pad_h)
                found.append((int(px), int(py), int(pw), int(ph)))

        return found

    def _detect_plates(
        self, image_bgr: np.ndarray, gray: np.ndarray, gray_eq: np.ndarray
    ) -> list[tuple[int, int, int, int]]:
        img_h, img_w = gray.shape[:2]
        candidates: list[tuple[int, int, int, int]] = []
        if self.plate_cascade is not None and not self.plate_cascade.empty():
            plates = self.plate_cascade.detectMultiScale(
                gray_eq,
                scaleFactor=1.06,
                minNeighbors=4,
                minSize=(42, 13),
                maxSize=(int(img_w * 0.35), int(img_h * 0.14)),
            )
            for x, y, w, h in plates:
                if int(img_h * 0.18) <= y <= int(img_h * 0.82):
                    candidates.append((int(x), int(y), int(w), int(h)))

        candidates.extend(self._detect_anpr_character_bands(image_bgr, gray))
        return self._deduplicate_boxes(candidates, iou_threshold=0.25)

    @staticmethod
    def _blur_region(
        canvas: np.ndarray,
        box: tuple[int, int, int, int],
        label: str,
        draw_badges: bool = True,
    ) -> tuple[int, int, int, int]:
        img_h, img_w = canvas.shape[:2]
        x, y, w, h = box
        pad_x = max(4, int(w * 0.08))
        pad_y = max(4, int(h * 0.08))
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(img_w, x + w + pad_x)
        y2 = min(img_h, y + h + pad_y)

        roi = canvas[y1:y2, x1:x2]
        if roi.size == 0:
            return (x1, y1, x2 - x1, y2 - y1)

        small_w = max(6, int((x2 - x1) / 8))
        small_h = max(4, int((y2 - y1) / 8))
        pixelated = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
        pixelated = cv2.resize(pixelated, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)

        kx = max(31, int((x2 - x1) / 2) | 1)
        ky = max(31, int((y2 - y1) / 2) | 1)
        blurred = cv2.GaussianBlur(pixelated, (kx, ky), 0)
        canvas[y1:y2, x1:x2] = blurred

        if draw_badges:
            border_color = (120, 220, 80)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), border_color, 2)
            tag_text = f"PRIVACY: {label.upper()}"
            font_scale = 0.48
            thickness = 1
            (tw, th), _ = cv2.getTextSize(tag_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            tag_y1 = max(0, y1 - th - 8)
            tag_y2 = tag_y1 + th + 6
            tag_x2 = min(img_w, x1 + tw + 10)
            cv2.rectangle(canvas, (x1, tag_y1), (tag_x2, tag_y2), (28, 52, 24), -1)
            cv2.putText(
                canvas,
                tag_text,
                (x1 + 5, tag_y2 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (220, 255, 220),
                thickness,
                cv2.LINE_AA,
            )

        return (x1, y1, x2 - x1, y2 - y1)

    def apply_privacy_filter(
        self, image_bgr: np.ndarray, draw_badges: bool = True
    ) -> dict[str, Any]:
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty or invalid.")

        output = image_bgr.copy()
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        gray_eq = cv2.equalizeHist(gray)

        face_boxes = self._detect_faces(image_bgr, gray_eq)
        plate_boxes = self._detect_plates(image_bgr, gray, gray_eq)

        filtered_plates = [
            p_box
            for p_box in plate_boxes
            if all(self._compute_iou(p_box, f_box) < 0.25 for f_box in face_boxes)
        ]

        regions: list[dict[str, Any]] = []
        for box in face_boxes:
            final_box = self._blur_region(output, box, "Face", draw_badges=draw_badges)
            regions.append({"type": "Face", "bbox": list(final_box)})

        for box in filtered_plates:
            final_box = self._blur_region(output, box, "Plate", draw_badges=draw_badges)
            regions.append({"type": "License Plate", "bbox": list(final_box)})

        return {
            "anonymized_image": output,
            "faces_blurred": len(face_boxes),
            "plates_blurred": len(filtered_plates),
            "total_redactions": len(face_boxes) + len(filtered_plates),
            "regions": regions,
        }

    @staticmethod
    def enhance_road_contrast(image_bgr: np.ndarray) -> np.ndarray:
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty or invalid.")
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        enhanced_l = clahe.apply(l_channel)
        merged = cv2.merge((enhanced_l, a_channel, b_channel))
        contrasted = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        return cv2.bilateralFilter(contrasted, d=5, sigmaColor=35, sigmaSpace=35)
