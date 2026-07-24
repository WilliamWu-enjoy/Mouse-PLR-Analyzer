from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Config:
    width: int = 1280
    height: int = 1024
    fps: float = 28.0
    roi: tuple[int, int, int, int] | None = None
    clahe_clip: float = 2.0
    clahe_grid: int = 8
    gaussian: int = 5
    reflection_threshold: int = 235
    reflection_dilate: int = 5
    adaptive_block: int = 61
    adaptive_c: int = 7
    morph_open: int = 3
    morph_close: int = 9
    min_area: float = 800.0
    max_area: float = 80000.0
    min_circularity: float = 0.12
    min_solidity: float = 0.72
    min_aspect: float = 0.20

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Config":
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("roi") is not None:
            data["roi"] = tuple(data["roi"])
        return cls(**data)


def odd(value: int, minimum: int = 1) -> int:
    value = max(minimum, int(value))
    return value if value % 2 else value + 1


def read_raw_frame(path: Path, cfg: Config, index: int) -> np.ndarray:
    frame_bytes = cfg.width * cfg.height
    file_size = path.stat().st_size
    frame_count, remainder = divmod(file_size, frame_bytes)
    if remainder:
        raise ValueError(f"RAW 文件剩余 {remainder} 字节，不是连续无帧头 Mono8")
    if not 0 <= index < frame_count:
        raise IndexError(f"帧号应在 0~{frame_count - 1} 之间")
    with path.open("rb") as file:
        file.seek(index * frame_bytes)
        data = file.read(frame_bytes)
    if len(data) != frame_bytes:
        raise IOError("帧读取不完整")
    return np.frombuffer(data, dtype=np.uint8).reshape(cfg.height, cfg.width).copy()


def select_roi(frame: np.ndarray) -> tuple[int, int, int, int]:
    scale = min(1.0, 1200 / frame.shape[1])
    display = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
    x, y, w, h = cv2.selectROI("Select eye ROI", display, False, True)
    cv2.destroyWindow("Select eye ROI")
    if w <= 0 or h <= 0:
        raise RuntimeError("未选择 ROI")
    return tuple(int(round(v / scale)) for v in (x, y, w, h))


def preprocess(roi: np.ndarray, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    clahe = cv2.createCLAHE(
        clipLimit=max(0.1, cfg.clahe_clip),
        tileGridSize=(max(2, cfg.clahe_grid), max(2, cfg.clahe_grid)),
    )
    enhanced = clahe.apply(roi)
    k = odd(cfg.gaussian)
    if k > 1:
        enhanced = cv2.GaussianBlur(enhanced, (k, k), 0)

    reflection = np.where(roi >= cfg.reflection_threshold, 255, 0).astype(np.uint8)
    if cfg.reflection_dilate > 0:
        k = odd(cfg.reflection_dilate)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        reflection = cv2.dilate(reflection, kernel)
    return enhanced, reflection


def build_mask(enhanced: np.ndarray, reflection: np.ndarray, cfg: Config) -> np.ndarray:
    block = odd(cfg.adaptive_block, 3)
    binary = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, block, cfg.adaptive_c,
    )
    binary[reflection > 0] = 0

    if cfg.morph_open > 0:
        k = odd(cfg.morph_open)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    if cfg.morph_close > 0:
        k = odd(cfg.morph_close)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    return binary


def detect(roi: np.ndarray, enhanced: np.ndarray, binary: np.ndarray, reflection: np.ndarray, cfg: Config) -> dict:
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = roi.shape
    candidates = []

    for contour in contours:
        if len(contour) < 5:
            continue
        area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, True))
        if area <= 0 or perimeter <= 0:
            continue

        ellipse = cv2.fitEllipse(contour)
        (cx, cy), (a, b), _ = ellipse
        major, minor = max(a, b), min(a, b)
        if major <= 0:
            continue

        ellipse_area = np.pi * major * minor / 4.0
        circularity = 4.0 * np.pi * area / (perimeter * perimeter)
        hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
        solidity = area / hull_area if hull_area > 0 else 0.0
        aspect = minor / major

        if not cfg.min_area <= ellipse_area <= cfg.max_area:
            continue
        if circularity < cfg.min_circularity or solidity < cfg.min_solidity or aspect < cfg.min_aspect:
            continue
        if cx < 3 or cy < 3 or cx >= w - 3 or cy >= h - 3:
            continue

        inner = np.zeros_like(roi)
        cv2.ellipse(inner, ellipse, 255, -1)
        outer = cv2.dilate(inner, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        ring = cv2.subtract(outer, inner)
        inner_valid = (inner > 0) & (reflection == 0)
        ring_valid = (ring > 0) & (reflection == 0)
        inner_mean = float(enhanced[inner_valid].mean()) if np.any(inner_valid) else 255.0
        ring_mean = float(enhanced[ring_valid].mean()) if np.any(ring_valid) else inner_mean
        contrast = max(0.0, ring_mean - inner_mean) / 255.0
        center_penalty = np.hypot(cx - w / 2, cy - h / 2) / max(np.hypot(w, h), 1)
        score = 1.5 * contrast + 0.35 * circularity + 0.35 * solidity + 0.3 * aspect - 0.3 * center_penalty
        candidates.append({"ellipse": ellipse, "ellipse_area": ellipse_area, "score": score, "contrast": contrast})

    if not candidates:
        return {"valid": False}
    best = max(candidates, key=lambda item: item["score"])
    best["valid"] = True
    return best


def noop(_: int) -> None:
    pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Mouse PLR Analyzer V1.1 单帧调参工具")
    parser.add_argument("raw_file", type=Path)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()

    cfg = Config.load(args.config) if args.config and args.config.exists() else Config()
    frame = read_raw_frame(args.raw_file, cfg, args.frame)
    if cfg.roi is None:
        cfg.roi = select_roi(frame)
    x, y, w, h = cfg.roi
    roi = frame[y:y+h, x:x+w]

    window = "Mouse PLR Analyzer V1.1"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1500, 650)
    cv2.createTrackbar("block", window, cfg.adaptive_block, 201, noop)
    cv2.createTrackbar("C+30", window, cfg.adaptive_c + 30, 60, noop)
    cv2.createTrackbar("open", window, cfg.morph_open, 21, noop)
    cv2.createTrackbar("close", window, cfg.morph_close, 31, noop)
    cv2.createTrackbar("reflect", window, cfg.reflection_threshold, 255, noop)
    cv2.createTrackbar("min_area/100", window, int(cfg.min_area / 100), 500, noop)

    while True:
        cfg.adaptive_block = odd(cv2.getTrackbarPos("block", window), 3)
        cfg.adaptive_c = cv2.getTrackbarPos("C+30", window) - 30
        cfg.morph_open = cv2.getTrackbarPos("open", window)
        cfg.morph_close = cv2.getTrackbarPos("close", window)
        cfg.reflection_threshold = cv2.getTrackbarPos("reflect", window)
        cfg.min_area = max(100.0, cv2.getTrackbarPos("min_area/100", window) * 100.0)

        enhanced, reflection = preprocess(roi, cfg)
        binary = build_mask(enhanced, reflection, cfg)
        result = detect(roi, enhanced, binary, reflection, cfg)

        annotated = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
        if result["valid"]:
            cv2.ellipse(annotated, result["ellipse"], (0, 255, 0), 2)
            label = f"VALID area={result['ellipse_area']:.0f} score={result['score']:.3f}"
            color = (0, 255, 0)
        else:
            label, color = "INVALID", (0, 0, 255)
        cv2.putText(annotated, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        panels = []
        for image, name in [(annotated, "ellipse"), (enhanced, "enhanced"), (binary, "adaptive mask"), (reflection, "reflection")]:
            panel = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            panel = cv2.resize(panel, (360, 420))
            cv2.putText(panel, name, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            panels.append(panel)
        cv2.imshow(window, cv2.hconcat(panels))

        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            out = args.config or args.raw_file.with_name(args.raw_file.stem + "_v11_config.json")
            cfg.save(out)
            print(f"配置已保存：{out}")

    cv2.destroyAllWindows()
    out = args.config or args.raw_file.with_name(args.raw_file.stem + "_v11_config.json")
    cfg.save(out)
    print(f"配置已保存：{out}")


if __name__ == "__main__":
    main()
