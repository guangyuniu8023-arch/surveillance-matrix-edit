#!/usr/bin/env python3
"""Pure-code local computer vision analysis for surveillance-matrix-edit.

Provides:
- Multi-target detection (NanoDet-Plus ONNX 3.8MB Apache-2.0 + pure-OpenCV motion/saliency/HOG fallback)
- Hero & foreground silhouette matting (U2-Net-P ONNX 4.5MB Apache-2.0 with crop-localized precision + OpenCV fallback)
- Monocular depth estimation (Depth Anything V2 Small ONNX when cached/available + pure-OpenCV perspective-saliency fallback)
- Smooth multi-object tracking + adaptive surveillance target enrichment for single-subject photos & landscapes
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.request import urlopen

import cv2
import numpy as np

try:
    import onnxruntime as ort
except Exception:
    ort = None  # type: ignore


SKILL_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = SKILL_DIR / "assets"

DEPTH_MODEL_URL = (
    "https://huggingface.co/onnx-community/depth-anything-v2-small/"
    "resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model.onnx"
)
DEPTH_MODEL_SHA256 = "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c"
BUNDLED_DEPTH_FP16_SHA256 = "9fbdc0ba8a0eeef6642dac9f73dd613096572852f67c6363e39182e7f2230b22"

# COCO classes prioritized for urban/portrait/pet surveillance
PRIORITY_CLASSES = {
    0: 1.50,   # person
    1: 1.15,   # bicycle
    2: 1.05,   # car
    3: 1.15,   # motorcycle
    14: 1.25,  # bird
    15: 1.35,  # cat
    16: 1.35,  # dog
    17: 1.25,  # horse
    24: 1.00,  # backpack
    26: 1.00,  # handbag
}


@dataclass
class Target:
    x1: float
    y1: float
    x2: float
    y2: float
    track_id: int
    score: float = 0.8
    class_id: int = 0
    is_hero: bool = False
    kind: str = "real"  # "real" | "sub" | "env"

    @property
    def w(self) -> float:
        return max(1.0, self.x2 - self.x1)

    @property
    def h(self) -> float:
        return max(1.0, self.y2 - self.y1)

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def area(self) -> float:
        return self.w * self.h

    def int_box(self, fw: int, fh: int) -> Tuple[int, int, int, int]:
        ix1 = max(0, min(fw - 2, int(round(self.x1))))
        iy1 = max(0, min(fh - 2, int(round(self.y1))))
        ix2 = max(ix1 + 2, min(fw, int(round(self.x2))))
        iy2 = max(iy1 + 2, min(fh, int(round(self.y2))))
        return ix1, iy1, ix2, iy2


@dataclass
class FrameAnalysis:
    targets: List[Target]
    hero_targets: List[Target]
    hero_mask: np.ndarray        # float32 (H, W) in [0, 1]
    fg_mask: np.ndarray          # float32 (H, W) in [0, 1]
    depth_map: Optional[np.ndarray] = None  # float32 (H, W) in [0, 1] (near=1, far=0)
    hero_anchor: Tuple[float, float] = (0.5, 0.55)  # normalized (x, y) feet/anchor of hero
    flow_uv: Optional[np.ndarray] = None    # optional (H, W, 2) optical flow
    motion_mask: Optional[np.ndarray] = None


class _OnnxRunner:
    """Unified ONNX inference backend: uses onnxruntime if installed, else falls back natively to cv2.dnn!"""

    def __init__(
        self,
        model_source: Path | bytes,
        threads: int = 4,
        allow_cv2_dnn: bool = True,
    ):
        self.backend: Optional[str] = None
        self.ort_sess = None
        self.in_name: str = ""
        self.out_names: List[str] = []
        self.fixed_hw: Optional[Tuple[int, int]] = None
        self.cv_net = None

        is_bytes = isinstance(model_source, (bytes, bytearray, memoryview))
        if not is_bytes and not Path(model_source).is_file():
            return

        if ort is not None:
            try:
                opts = ort.SessionOptions()
                opts.log_severity_level = 3
                opts.intra_op_num_threads = min(os.cpu_count() or 1, threads)
                src_arg = bytes(model_source) if is_bytes else str(model_source)
                self.ort_sess = ort.InferenceSession(src_arg, opts, providers=["CPUExecutionProvider"])
                inp = self.ort_sess.get_inputs()[0]
                self.in_name = inp.name
                self.out_names = [o.name for o in self.ort_sess.get_outputs()]
                if len(inp.shape) == 4 and isinstance(inp.shape[2], int) and isinstance(inp.shape[3], int):
                    self.fixed_hw = (int(inp.shape[2]), int(inp.shape[3]))
                self.backend = "ort"
                return
            except Exception:
                self.ort_sess = None

        if allow_cv2_dnn:
            try:
                weights = np.frombuffer(model_source, dtype=np.uint8) if is_bytes else np.fromfile(Path(model_source), dtype=np.uint8)
                net = cv2.dnn.readNetFromONNX(weights)
                self.cv_net = net
                self.out_names = list(net.getUnconnectedOutLayersNames())
                self.backend = "cv2"
            except Exception:
                self.cv_net = None

    @property
    def available(self) -> bool:
        return self.backend is not None

    def run(self, tensor: np.ndarray) -> List[np.ndarray]:
        arr = np.ascontiguousarray(tensor, dtype=np.float32)
        if self.backend == "ort" and self.ort_sess is not None:
            return list(self.ort_sess.run(self.out_names, {self.in_name: arr}))
        if self.backend == "cv2" and self.cv_net is not None:
            self.cv_net.setInput(arr)
            if len(self.out_names) > 1:
                outs = self.cv_net.forward(self.out_names)
                return list(outs) if isinstance(outs, (list, tuple)) else [outs]
            return [self.cv_net.forward()]
        return []


def _make_ort_session(model_path: Path, threads: int = 4):
    if ort is None or not model_path.is_file():
        return None
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = min(os.cpu_count() or 1, threads)
    return ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])


def _box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    ua = max(1.0, (a[2] - a[0]) * (a[3] - a[1])) + max(1.0, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / max(1.0, ua)


def _guided_refine(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    radius = max(2, max(gray.shape) // 220)
    k = (2 * radius + 1, 2 * radius + 1)
    mean_g = cv2.blur(gray, k)
    mean_m = cv2.blur(mask, k)
    mean_gm = cv2.blur(gray * mask, k)
    mean_gg = cv2.blur(gray * gray, k)
    slope = (mean_gm - mean_g * mean_m) / (mean_gg - mean_g * mean_g + 0.002)
    matte = cv2.blur(slope, k) * gray + cv2.blur(mean_m - slope * mean_g, k)
    return np.clip((matte - 0.16) / 0.68, 0.0, 1.0).astype(np.float32)


class NanoDetDetector:
    """Fast CPU 80-class COCO detector using NanoDet-Plus ONNX (3.8 MB, works with ORT OR pure cv2.dnn!)."""

    def __init__(self, model_path: Optional[Path] = None):
        path = model_path or (ASSETS_DIR / "nanodet.onnx")
        self.runner = _OnnxRunner(path, threads=4, allow_cv2_dnn=True)
        self._reg_bins = np.arange(8, dtype=np.float32)

    @property
    def available(self) -> bool:
        return self.runner.available

    def _run_raw(self, bgr: np.ndarray, score_thresh: float = 0.24) -> List[Tuple[float, float, float, float, float, int]]:
        if not self.runner.available:
            return []
        h, w = bgr.shape[:2]
        scale = min(416.0 / w, 416.0 / h)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        pad = np.zeros((416, 416, 3), dtype=np.float32)
        pad[:nh, :nw] = resized.astype(np.float32)
        mean = np.array([103.53, 116.28, 123.675], dtype=np.float32)
        std = np.array([57.375, 57.12, 58.395], dtype=np.float32)
        inp = ((pad - mean) / std).transpose(2, 0, 1)[None]
        outs = self.runner.run(inp)
        # Match cls (80ch) and reg (32ch) heads robustly by shape (independent of ORT vs cv2.dnn output order)
        cls_by_n: Dict[int, np.ndarray] = {}
        reg_by_n: Dict[int, np.ndarray] = {}
        for o in outs:
            if o.ndim == 3 and o.shape[2] == 80:
                cls_by_n[int(o.shape[1])] = o
            elif o.ndim == 3 and o.shape[2] == 32:
                reg_by_n[int(o.shape[1])] = o
        strides = (8, 16, 32)
        expected_n = (2704, 676, 169)
        boxes: List[List[float]] = []
        scores: List[float] = []
        cids: List[int] = []
        for n_cells, stride in zip(expected_n, strides):
            if n_cells not in cls_by_n or n_cells not in reg_by_n:
                continue
            cls_p = cls_by_n[n_cells][0]
            if cls_p.max() > 1.0 or cls_p.min() < 0.0:
                cls_p = 1.0 / (1.0 + np.exp(-np.clip(cls_p, -20.0, 20.0)))
            reg_p = reg_by_n[n_cells][0]
            max_scores = cls_p.max(axis=1)
            max_cids = cls_p.argmax(axis=1)
            keep = np.where(max_scores >= score_thresh)[0]
            if keep.size == 0:
                continue
            fw = 416 // stride
            for idx in keep:
                cy_i, cx_i = divmod(int(idx), fw)
                cx = (cx_i + 0.5) * stride
                cy = (cy_i + 0.5) * stride
                dfl = reg_p[idx].reshape(4, 8)
                dfl = np.exp(dfl - dfl.max(axis=1, keepdims=True))
                dfl /= np.maximum(dfl.sum(axis=1, keepdims=True), 1e-6)
                dist = (dfl * self._reg_bins[None, :]).sum(axis=1) * stride
                x1 = max(0.0, (cx - dist[0]) / scale)
                y1 = max(0.0, (cy - dist[1]) / scale)
                x2 = min(float(w), (cx + dist[2]) / scale)
                y2 = min(float(h), (cy + dist[3]) / scale)
                if x2 > x1 + 6 and y2 > y1 + 8:
                    boxes.append([x1, y1, x2 - x1, y2 - y1])
                    scores.append(float(max_scores[idx]))
                    cids.append(int(max_cids[idx]))
        if not boxes:
            return []
        keep_idx = cv2.dnn.NMSBoxes(boxes, scores, score_thresh, 0.45)
        res: List[Tuple[float, float, float, float, float, int]] = []
        if len(keep_idx) > 0:
            for k in np.asarray(keep_idx).flatten():
                x, y, bw, bh = boxes[k]
                res.append((x, y, x + bw, y + bh, scores[k], cids[k]))
        return res

    def detect(self, rgb: np.ndarray, score_thresh: float = 0.24) -> List[Tuple[float, float, float, float, float, int]]:
        if not self.runner.available:
            return []
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        dets = self._run_raw(bgr, score_thresh=score_thresh)
        # Filter out giant whole-frame false positives (>82% of entire frame unless only detection)
        h, w = rgb.shape[:2]
        frame_area = float(w * h)
        filtered = []
        for x1, y1, x2, y2, sc, cid in dets:
            area_frac = ((x2 - x1) * (y2 - y1)) / max(1.0, frame_area)
            if area_frac > 0.85 and len(dets) > 1:
                continue
            if area_frac < 0.00055:
                continue
            boost = PRIORITY_CLASSES.get(cid, 0.78)
            adj_sc = sc * boost
            if adj_sc >= score_thresh * 0.92:
                filtered.append((x1, y1, x2, y2, float(min(1.0, adj_sc)), cid))
        return filtered


class PPHumanSegmenter:
    """Studio-clean human portrait/body matte using Apache-2.0 PP-HumanSeg V2 (6.1 MB, works with ORT OR pure cv2.dnn!)."""

    def __init__(self, model_path: Optional[Path] = None):
        path = model_path or (ASSETS_DIR / "pphumanseg.onnx")
        self.runner = _OnnxRunner(path, threads=4, allow_cv2_dnn=True)

    @property
    def available(self) -> bool:
        return self.runner.available

    def predict(self, rgb: np.ndarray, refine: bool = True) -> np.ndarray:
        h, w = rgb.shape[:2]
        if not self.runner.available:
            return np.zeros((h, w), dtype=np.float32)
        small = cv2.resize(rgb, (192, 192), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        inp = ((small - 0.5) / 0.5).transpose(2, 0, 1)[None]
        outs = self.runner.run(inp)
        if not outs:
            return np.zeros((h, w), dtype=np.float32)
        out = outs[0][0]  # (2, 192, 192)
        if out.min() >= -0.02 and out.max() <= 1.02:
            prob = out[1]
        else:
            logits = out - out.max(axis=0, keepdims=True)
            ex = np.exp(logits)
            prob = ex[1] / np.maximum(ex.sum(axis=0), 1e-6)
        mask = cv2.resize(prob.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        mask = np.clip(mask, 0.0, 1.0)
        if refine:
            mask = _guided_refine(rgb, mask)
        # Crisp studio alpha curve to eliminate outer dark-bg halo while keeping soft hair edge
        mask = np.clip((mask - 0.24) / 0.54, 0.0, 1.0).astype(np.float32)
        return mask


class U2NetSegmenter:
    """Fast CPU salient foreground matte using U2-Net-P ONNX (4.5 MB, works with ORT OR pure cv2.dnn!)."""

    def __init__(self, model_path: Optional[Path] = None):
        path = model_path or (ASSETS_DIR / "u2netp.onnx")
        self.runner = _OnnxRunner(path, threads=4, allow_cv2_dnn=True)

    @property
    def available(self) -> bool:
        return self.runner.available

    def predict(self, rgb: np.ndarray, refine: bool = True) -> np.ndarray:
        h, w = rgb.shape[:2]
        if not self.runner.available:
            return self._fallback_saliency(rgb)
        scale = 320.0 / float(max(w, h))
        sw, sh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        reduced = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
        pad_x, pad_y = 320 - sw, 320 - sh
        left, top = pad_x // 2, pad_y // 2
        reduced = cv2.copyMakeBorder(reduced, top, pad_y - top, left, pad_x - left, cv2.BORDER_REFLECT)
        reduced /= max(1.0, float(reduced.max()))
        reduced -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
        reduced /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensor = reduced.transpose(2, 0, 1)[None]
        outs = self.runner.run(tensor)
        if not outs:
            return self._fallback_saliency(rgb)
        raw = outs[0][0, 0]
        raw = raw[top : top + sh, left : left + sw]
        lo, hi = float(raw.min()), float(raw.max())
        if hi - lo < 1e-4:
            return np.zeros((h, w), dtype=np.float32)
        norm = (raw - lo) / (hi - lo)
        mask = cv2.resize(norm, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        if refine:
            mask = _guided_refine(rgb, mask)
        return np.clip(mask, 0.0, 1.0)

    def predict_crop(self, rgb: np.ndarray, box: Tuple[float, float, float, float], pad_ratio: float = 0.28) -> np.ndarray:
        """Run U2-Net-P on a padded crop around a specific hero box for crisp small-subject isolation."""
        h, w = rgb.shape[:2]
        x1, y1, x2, y2 = box
        bw, bh = max(8.0, x2 - x1), max(8.0, y2 - y1)
        px = bw * pad_ratio
        py = bh * pad_ratio
        cx1 = max(0, int(math.floor(x1 - px)))
        cy1 = max(0, int(math.floor(y1 - py)))
        cx2 = min(w, int(math.ceil(x2 + px)))
        cy2 = min(h, int(math.ceil(y2 + py)))
        if cx2 - cx1 < 12 or cy2 - cy1 < 12:
            return np.zeros((h, w), dtype=np.float32)
        crop = rgb[cy1:cy2, cx1:cx2]
        local_mask = self.predict(crop, refine=True)

        # Restrict softly to interior of original box (+6% margin) to exclude adjacent pedestrians
        out = np.zeros((h, w), dtype=np.float32)
        out[cy1:cy2, cx1:cx2] = local_mask
        mx = bw * 0.06
        my = bh * 0.05
        bx1 = max(0, int(round(x1 - mx)))
        by1 = max(0, int(round(y1 - my)))
        bx2 = min(w, int(round(x2 + mx)))
        by2 = min(h, int(round(y2 + my)))
        gate = np.zeros((h, w), dtype=np.float32)
        gate[by1:by2, bx1:bx2] = 1.0
        gate = cv2.GaussianBlur(gate, (0, 0), sigmaX=max(1.5, bw * 0.025))
        out *= gate

        # Fallback if U2-Net missed a tiny low-contrast figure: contrast-vs-border silhouette inside box
        if (out > 0.35).sum() < 0.08 * bw * bh:
            gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
            border_vals = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
            bg_med = float(np.median(border_vals))
            diff = np.abs(gray - bg_med)
            p85 = max(18.0, float(np.percentile(diff, 85)))
            sil = np.clip((diff - p85 * 0.28) / (p85 * 0.72), 0.0, 1.0)
            sil = cv2.GaussianBlur(sil, (3, 3), 0)
            fb = np.zeros((h, w), dtype=np.float32)
            fb[cy1:cy2, cx1:cx2] = sil
            out = np.maximum(out, fb * gate)
        return np.clip(out, 0.0, 1.0)

    @staticmethod
    def _fallback_saliency(rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        border = np.concatenate([lab[0, :, :], lab[-1, :, :], lab[:, 0, :], lab[:, -1, :]], axis=0)
        bg = np.median(border, axis=0)
        dist = np.linalg.norm(lab - bg[None, None, :], axis=2)
        lo, hi = np.percentile(dist, [25, 95])
        sal = np.clip((dist - lo) / max(hi - lo, 1e-4), 0.0, 1.0)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        center_prior = np.exp(-(((xx / w - 0.5) / 0.42) ** 2 + ((yy / h - 0.5) / 0.45) ** 2))
        sal = cv2.GaussianBlur(sal * (0.45 + 0.55 * center_prior), (0, 0), max(3.0, min(w, h) * 0.008))
        sal = np.clip((sal - 0.22) / 0.58, 0.0, 1.0)
        # Fill enclosed interior holes (prevents dark eyes/pupils from punching white holes!)
        bw = (sal > 0.35).astype(np.uint8)
        ff = bw.copy()
        m_ff = np.zeros((h + 2, w + 2), np.uint8)
        for x in range(0, w, 2):
            if ff[0, x] == 0:
                cv2.floodFill(ff, m_ff, (x, 0), 2)
            if ff[h - 1, x] == 0:
                cv2.floodFill(ff, m_ff, (x, h - 1), 2)
        for y in range(0, h, 2):
            if ff[y, 0] == 0:
                cv2.floodFill(ff, m_ff, (0, y), 2)
            if ff[y, w - 1] == 0:
                cv2.floodFill(ff, m_ff, (w - 1, y), 2)
        filled = (ff != 2).astype(np.float32)
        filled = cv2.GaussianBlur(filled, (5, 5), 0)
        return np.maximum(sal, filled * 0.95).astype(np.float32)


class DepthEstimator:
    """Monocular depth map via bundled FP16 Depth Anything V2 Small ONNX (ORT or cv2.dnn) + volumetric fallback."""

    def __init__(self, allow_download: bool = False):
        self.runner: Optional[_OnnxRunner] = None
        self.fixed_hw: Optional[Tuple[int, int]] = None
        raw_bundled = self._load_bundled_shards()
        if raw_bundled is not None:
            self.runner = _OnnxRunner(raw_bundled, threads=6, allow_cv2_dnn=True)
            if self.runner.available:
                self.fixed_hw = self.runner.fixed_hw or (560, 420)
                return

        path = self._locate_model(allow_download=allow_download)
        if path is not None:
            self.runner = _OnnxRunner(path, threads=6, allow_cv2_dnn=True)
            if self.runner.available:
                if self.runner.fixed_hw is not None:
                    self.fixed_hw = self.runner.fixed_hw
                elif path.stat().st_size < 65_000_000:
                    # FP16-quantized model uses fixed (H=560, W=420) input
                    self.fixed_hw = (560, 420)

    @staticmethod
    def _load_bundled_shards() -> Optional[bytes]:
        """Reassemble bundled FP16 ONNX shards purely in memory (zero disk writes, works on read-only containers)."""
        parts = sorted(ASSETS_DIR.glob("depth-anything-v2-small.onnx.part*"))
        if not parts:
            return None
        try:
            raw = b"".join(p.read_bytes() for p in parts)
            if hashlib.sha256(raw).hexdigest() == BUNDLED_DEPTH_FP16_SHA256:
                return raw
        except Exception:
            pass
        return None

    @property
    def available(self) -> bool:
        return self.runner is not None and self.runner.available

    @staticmethod
    def _locate_model(allow_download: bool) -> Optional[Path]:
        candidates = [
            ASSETS_DIR / "depth-anything-v2-small.onnx",
            Path.home() / ".cache" / "instant-photo-parallax" / "depth-anything-v2-small.onnx",
            Path.home() / ".cache" / "surveillance-matrix-edit" / "depth-anything-v2-small.onnx",
        ]
        for c in candidates:
            if c.is_file() and c.stat().st_size > 10_000_000:
                return c
        if not allow_download:
            return None
        target = candidates[-1]
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as tmp_dir:
                tmp_file = Path(tmp_dir) / target.name
                with urlopen(DEPTH_MODEL_URL, timeout=90) as remote, tmp_file.open("wb") as out:
                    shutil.copyfileobj(remote, out)
                with tmp_file.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if digest != DEPTH_MODEL_SHA256:
                    return None
                tmp_file.replace(target)
            return target
        except Exception:
            return None

    def predict(self, rgb: np.ndarray, fg_mask: Optional[np.ndarray] = None) -> np.ndarray:
        h, w = rgb.shape[:2]
        depth: Optional[np.ndarray] = None
        if self.runner is not None and self.runner.available:
            try:
                if self.fixed_hw is not None:
                    target_h, target_w = self.fixed_hw
                else:
                    # Fast inference size divisible by 14 (Depth Anything V2 ViT patch=14)
                    target_w = 392
                    target_h = max(14, 14 * int(round((target_w / 14.0) * (h / float(w)))))
                    target_h = min(560, target_h)
                small = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                pixels = (small - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
                outs = self.runner.run(pixels.transpose(2, 0, 1)[None])
                if outs:
                    pred = outs[0].squeeze().astype(np.float32)
                    if pred.ndim == 2 and np.isfinite(pred).all():
                        d_full = cv2.resize(pred, (w, h), interpolation=cv2.INTER_CUBIC)
                        lo, hi = np.percentile(d_full, [3, 98.5])
                        depth = np.clip((d_full - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
            except Exception:
                depth = None
        if depth is None:
            depth = self._fallback_depth(rgb, fg_mask)

        # Cinematic reference styling: crush far sky/buildings to deep black, keep near ground & figures luminous mist
        styled = np.power(np.clip(depth, 0.0, 1.0), 1.38)
        if fg_mask is not None and fg_mask.shape == (h, w):
            # Gently lift foreground silhouettes so subjects remain readable inside depth mist
            styled = np.clip(styled + fg_mask * 0.12 * (0.35 + 0.65 * styled), 0.0, 1.0)
        styled = cv2.GaussianBlur(styled, (0, 0), sigmaX=max(1.0, min(w, h) * 0.0022))
        return np.clip(styled, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _fallback_depth(rgb: np.ndarray, fg_mask: Optional[np.ndarray]) -> np.ndarray:
        """Volumetric 3D-relief depth fallback when Depth Anything V2 ONNX is not cached."""
        h, w = rgb.shape[:2]
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        # Subtle dark-to-mist atmospheric ground plane (far sky pitch black, near bottom gentle silver mist)
        bg_depth = np.broadcast_to(np.power(np.clip((yy - 0.22) / 0.78, 0.0, 1.0), 1.85) * 0.42, (h, w)).copy()
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        bg_struct = cv2.GaussianBlur(gray, (0, 0), sigmaX=max(8.0, min(w, h) * 0.022)) * 0.14 * np.clip((yy - 0.12) / 0.4, 0.0, 1.0)
        base = bg_depth + bg_struct

        if fg_mask is not None and fg_mask.shape == (h, w) and float((fg_mask > 0.35).mean()) > 0.015:
            # Sculpt foreground silhouette with smooth 3D interior distance-transform relief shading!
            fg_bin = (fg_mask > 0.38).astype(np.uint8)
            dist = cv2.distanceTransform(fg_bin, cv2.DIST_L2, 5)
            d_max = max(1.0, float(np.percentile(dist[fg_bin > 0], 96))) if (fg_bin > 0).any() else 1.0
            relief = np.sqrt(np.clip(dist / d_max, 0.0, 1.0))
            fg_depth = fg_mask * (0.56 + 0.26 * relief + 0.14 * yy)
            base = np.maximum(base, fg_depth)

        base = cv2.GaussianBlur(base, (0, 0), sigmaX=max(2.5, min(w, h) * 0.0055))
        return np.clip(base, 0.0, 1.0).astype(np.float32)


def _detect_cv_fallback(rgb: np.ndarray, fg_mask: Optional[np.ndarray] = None) -> List[Tuple[float, float, float, float, float, int]]:
    """Pure OpenCV fallback detector (HOG people + high-contrast dark/salient blobs)."""
    h, w = rgb.shape[:2]
    results: List[Tuple[float, float, float, float, float, int]] = []

    # 1. OpenCV default HOG people detector on downscaled image
    scale = min(1.0, 640.0 / float(max(w, h)))
    sw, sh = max(64, int(round(w * scale))), max(128, int(round(h * scale)))
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    try:
        hog = cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        rects, weights = hog.detectMultiScale(
            cv2.cvtColor(small, cv2.COLOR_RGB2BGR),
            winStride=(8, 8),
            padding=(8, 8),
            scale=1.06,
        )
        for (rx, ry, rw, rh), wt in zip(rects, weights):
            if float(wt) >= 0.45:
                results.append((rx / scale, ry / scale, (rx + rw) / scale, (ry + rh) / scale, min(0.95, float(wt)), 0))
    except Exception:
        pass

    # 2. Foreground connected components if fg_mask present
    if fg_mask is not None:
        bw_bin = (fg_mask > 0.38).astype(np.uint8)
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(bw_bin)
        for i in range(1, n_cc):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < w * h * 0.002:
                continue
            x = float(stats[i, cv2.CC_STAT_LEFT])
            y = float(stats[i, cv2.CC_STAT_TOP])
            bw = float(stats[i, cv2.CC_STAT_WIDTH])
            bh = float(stats[i, cv2.CC_STAT_HEIGHT])
            results.append((x, y, x + bw, y + bh, 0.72, 0))
    return results


def _generate_enriched_targets(
    rgb: np.ndarray,
    existing: List[Target],
    fg_mask: np.ndarray,
    depth_map: Optional[np.ndarray],
    target_min: int,
    next_id_start: int,
) -> List[Target]:
    """Ensure single-subject photos, pets, and landscapes still get rich surveillance cards/nodes."""
    h, w = rgb.shape[:2]
    min_dim = float(min(w, h))
    out = list(existing)
    if len(out) >= target_min:
        return out

    next_id = next_id_start
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # 1. If we have a prominent hero (occupying >6% of frame), add crisp anatomical/detail focus boxes
    heroes = [t for t in out if t.is_hero]
    if heroes:
        hx1 = min(t.x1 for t in heroes)
        hy1 = min(t.y1 for t in heroes)
        hx2 = max(t.x2 for t in heroes)
        hy2 = max(t.y2 for t in heroes)
        hw, hh = hx2 - hx1, hy2 - hy1
        hero_frac = (hw * hh) / float(w * h)
        if hero_frac > 0.06:
            # Well-spaced editorial vertical surveillance focus boxes across the subject (no huge swallowing boxes!)
            if hero_frac > 0.24:
                sub_specs = [
                    (0.32, 0.04, 0.64, 0.28, 0.90),  # face / eyes
                    (0.14, 0.16, 0.36, 0.42, 0.82),  # left profile / collar
                    (0.62, 0.18, 0.86, 0.44, 0.82),  # right shoulder / hair
                    (0.40, 0.30, 0.66, 0.56, 0.84),  # chest / neckline
                    (0.08, 0.44, 0.34, 0.74, 0.78),  # left sleeve / jacket
                    (0.66, 0.46, 0.92, 0.76, 0.78),  # right sleeve / coat
                    (0.36, 0.58, 0.62, 0.86, 0.76),  # torso / waist
                    (0.18, 0.74, 0.44, 0.96, 0.74),  # lower left
                    (0.56, 0.72, 0.82, 0.95, 0.74),  # lower right
                ]
            else:
                sub_specs = [
                    (0.24, 0.02, 0.76, 0.36, 0.85),  # head / face
                    (0.08, 0.28, 0.48, 0.66, 0.78),  # left torso
                    (0.52, 0.28, 0.92, 0.66, 0.78),  # right torso
                    (0.22, 0.56, 0.72, 0.96, 0.74),  # lower stance
                ]
            is_person_hero = any(t.class_id == 0 for t in heroes)
            has_fg = float(fg_mask.max()) > 0.05
            for idx_s, (sx1, sy1, sx2, sy2, sc) in enumerate(sub_specs):
                if len(out) >= target_min + 2:
                    break
                bx1 = max(0.0, hx1 + hw * sx1)
                by1 = max(0.0, hy1 + hh * sy1)
                bx2 = min(float(w), hx1 + hw * sx2)
                by2 = min(float(h), hy1 + hh * sy2)
                ix1, iy1, ix2, iy2 = int(bx1), int(by1), max(int(bx1) + 2, int(bx2)), max(int(by1) + 2, int(by2))
                if has_fg and not (is_person_hero and idx_s == 0) and fg_mask[iy1:iy2, ix1:ix2].mean() < 0.16:
                    continue
                cand = (bx1, by1, bx2, by2)
                if all(_box_iou(cand, (t.x1, t.y1, t.x2, t.y2)) < 0.38 for t in out if t.kind != "real"):
                    out.append(Target(bx1, by1, bx2, by2, track_id=next_id, score=sc, class_id=-1, is_hero=False, kind="sub"))
                    next_id += 1

    # 2. Environmental / scene landmark surveillance nodes anchored on real high-corner/edge clusters
    needed = max(0, target_min - len(out))
    if needed > 0:
        # Compute corner + edge salience map across the lower 85% and mid-frame
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(grad_x, grad_y)
        mag = cv2.GaussianBlur(mag, (0, 0), sigmaX=max(4.0, min_dim * 0.012))
        if depth_map is not None:
            # Slight preference for midground & foreground landmarks over blank sky
            mag *= (0.35 + 0.65 * depth_map)

        corners = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=140,
            qualityLevel=0.015,
            minDistance=max(24.0, min_dim * 0.085),
        )
        candidates: List[Tuple[float, float, float]] = []
        if corners is not None:
            for pt in corners.reshape(-1, 2):
                cx, cy = float(pt[0]), float(pt[1])
                if cy < h * 0.14 or cy > h * 0.94 or cx < w * 0.05 or cx > w * 0.95:
                    continue
                sval = float(mag[int(cy), int(cx)])
                candidates.append((sval, cx, cy))
        # Also add deterministic grid fallbacks in case the image is very smooth/minimalist
        if len(candidates) < needed * 2:
            for gy in np.linspace(0.28, 0.86, 5):
                for gx in np.linspace(0.12, 0.88, 5):
                    cx, cy = float(gx * w), float(gy * h)
                    candidates.append((float(mag[int(cy), int(cx)]) * 0.5 + 1.0, cx, cy))

        candidates.sort(key=lambda item: -item[0])
        min_center_dist = min_dim * 0.135
        for _, cx, cy in candidates:
            if len(out) >= target_min:
                break
            # Keep clean spatial distribution across the frame
            if any(math.hypot(cx - t.cx, cy - t.cy) < min_center_dist for t in out):
                continue
            # Perspective-aware surveillance box size (larger near bottom, smaller near top)
            persp = 0.58 + 0.72 * (cy / float(h))
            bw = min_dim * (0.075 + 0.045 * ((next_id * 37) % 10) / 10.0) * persp
            bh = bw * (1.75 + 0.55 * ((next_id * 53) % 10) / 10.0)
            bx1 = max(2.0, cx - bw * 0.5)
            by1 = max(2.0, cy - bh * 0.5)
            bx2 = min(float(w - 2), cx + bw * 0.5)
            by2 = min(float(h - 2), cy + bh * 0.5)
            if (bx2 - bx1) < 18 or (by2 - by1) < 28:
                continue
            cand = (bx1, by1, bx2, by2)
            if any(_box_iou(cand, (t.x1, t.y1, t.x2, t.y2)) > 0.35 for t in out if t.kind == "env"):
                continue
            out.append(Target(bx1, by1, bx2, by2, track_id=next_id, score=0.62, class_id=-1, is_hero=False, kind="env"))
            next_id += 1

    return out


class MultiTargetTracker:
    """Lightweight IoU + centroid persistence tracker for smooth video bounding boxes."""

    def __init__(self, max_age: int = 4, ema_alpha: float = 0.58):
        self.max_age = max_age
        self.ema_alpha = ema_alpha
        self.next_id = 1
        self._tracks: Dict[int, dict] = {}

    def update(self, raw_dets: List[Tuple[float, float, float, float, float, int]], fw: int, fh: int) -> List[Target]:
        used_dets = set()
        updated_tracks: Dict[int, dict] = {}
        diag = math.hypot(fw, fh)

        # Match existing tracks greedily by IoU + normalized distance
        pairs: List[Tuple[float, int, int]] = []
        for tid, tr in self._tracks.items():
            tb = tr["box"]
            tcx, tcy = 0.5 * (tb[0] + tb[2]), 0.5 * (tb[1] + tb[3])
            for di, det in enumerate(raw_dets):
                db = det[:4]
                iou = _box_iou(tb, db)
                dcx, dcy = 0.5 * (db[0] + db[2]), 0.5 * (db[1] + db[3])
                dist = math.hypot(tcx - dcx, tcy - dcy) / max(1.0, diag)
                score = iou - 1.6 * dist
                if iou > 0.16 or dist < 0.055:
                    pairs.append((score, tid, di))
        pairs.sort(key=lambda x: -x[0])

        matched_tids = set()
        for _, tid, di in pairs:
            if tid in matched_tids or di in used_dets:
                continue
            matched_tids.add(tid)
            used_dets.add(di)
            old_b = self._tracks[tid]["box"]
            new_b = raw_dets[di][:4]
            a = self.ema_alpha
            sm_b = (
                old_b[0] * (1 - a) + new_b[0] * a,
                old_b[1] * (1 - a) + new_b[1] * a,
                old_b[2] * (1 - a) + new_b[2] * a,
                old_b[3] * (1 - a) + new_b[3] * a,
            )
            updated_tracks[tid] = {
                "box": sm_b,
                "score": raw_dets[di][4],
                "class_id": raw_dets[di][5],
                "age": 0,
            }

        # Keep recently unmatched tracks briefly to prevent flicker
        for tid, tr in self._tracks.items():
            if tid not in matched_tids and tr["age"] + 1 <= self.max_age:
                tr_copy = dict(tr)
                tr_copy["age"] = tr["age"] + 1
                updated_tracks[tid] = tr_copy

        # Create new tracks for unmatched detections
        for di, det in enumerate(raw_dets):
            if di in used_dets:
                continue
            tid = self.next_id
            self.next_id += 1
            updated_tracks[tid] = {
                "box": det[:4],
                "score": det[4],
                "class_id": det[5],
                "age": 0,
            }

        self._tracks = updated_tracks
        out: List[Target] = []
        for tid, tr in sorted(self._tracks.items()):
            b = tr["box"]
            out.append(Target(b[0], b[1], b[2], b[3], track_id=tid, score=tr["score"], class_id=tr["class_id"], kind="real"))
        return out


class SceneAnalyzer:
    """High-level scene analyzer supporting both single photos and live videos."""

    def __init__(
        self,
        detector_mode: str = "auto",
        density: float = 1.0,
        hero_box_norm: Optional[Tuple[float, float, float, float]] = None,
        allow_depth_download: bool = False,
    ):
        self.detector_mode = detector_mode
        self.density = float(np.clip(density, 0.35, 2.2))
        self.hero_box_norm = hero_box_norm

        use_onnx = detector_mode != "cv"
        self.nanodet = NanoDetDetector() if use_onnx else None
        self.human_seg = PPHumanSegmenter() if use_onnx else None
        self.u2net = U2NetSegmenter() if use_onnx else None
        self.depth_est = DepthEstimator(allow_download=allow_depth_download) if use_onnx else None

        self.tracker = MultiTargetTracker(max_age=4, ema_alpha=0.62)
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_analysis: Optional[FrameAnalysis] = None
        self._bg_median: Optional[np.ndarray] = None
        self._hero_track_ids: List[int] = []
        self._cached_depth: Optional[np.ndarray] = None
        self._cached_fg: Optional[np.ndarray] = None

    def set_background_median(self, bg_rgb: Optional[np.ndarray]) -> None:
        if bg_rgb is not None:
            self._bg_median = cv2.cvtColor(bg_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    def _detect_motion_boxes(self, gray: np.ndarray) -> Tuple[List[Tuple[float, float, float, float, float, int]], Optional[np.ndarray]]:
        if self._bg_median is None:
            return [], None
        h, w = gray.shape[:2]
        diff = np.abs(gray.astype(np.float32) - self._bg_median)
        motion_mask = np.clip((diff - 18.0) / 38.0, 0.0, 1.0).astype(np.float32)
        bw = (diff > 24.0).astype(np.uint8)
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 9))
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k_open)
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k_close)
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(bw)
        dets = []
        min_area = w * h * 0.0009
        max_area = w * h * 0.12
        max_box_area = w * h * 0.14
        for i in range(1, n_cc):
            area = float(stats[i, cv2.CC_STAT_AREA])
            if area < min_area or area > max_area:
                continue
            x = float(stats[i, cv2.CC_STAT_LEFT])
            y = float(stats[i, cv2.CC_STAT_TOP])
            bw_i = float(stats[i, cv2.CC_STAT_WIDTH])
            bh_i = float(stats[i, cv2.CC_STAT_HEIGHT])
            if bh_i < 18 or bw_i < 10:
                continue
            box_area = bw_i * bh_i
            if box_area > max_box_area or (area / max(1.0, box_area)) < 0.22:
                continue
            dets.append((x, y, x + bw_i, y + bh_i, 0.42, -1))
        return dets, motion_mask

    def _pick_heroes(self, targets: List[Target], fw: int, fh: int) -> List[Target]:
        if not targets:
            return []

        if self.hero_box_norm is not None:
            hx1 = self.hero_box_norm[0] * fw
            hy1 = self.hero_box_norm[1] * fh
            hx2 = self.hero_box_norm[2] * fw
            hy2 = self.hero_box_norm[3] * fh
            best = max(targets, key=lambda t: _box_iou((hx1, hy1, hx2, hy2), (t.x1, t.y1, t.x2, t.y2)))
            best.is_hero = True
            return [best]

        # Keep locked hero track IDs across video frames when still visible
        if self._hero_track_ids:
            matched = [t for t in targets if t.track_id in self._hero_track_ids]
            if matched:
                for t in matched:
                    t.is_hero = True
                return matched

        real_targets = [t for t in targets if t.kind == "real"]
        # Filter out weak edge-clinging non-person/non-pet false positives (common on pure landscapes/cityscapes)
        strong_real = []
        for t in real_targets:
            on_edge = t.x1 < fw * 0.03 or t.x2 > fw * 0.97 or t.y1 < fh * 0.03 or t.y2 > fh * 0.97
            is_living = t.class_id in (0, 14, 15, 16, 17)
            if on_edge and (not is_living) and t.score < 0.55 and (t.area / float(fw * fh)) < 0.08:
                continue
            strong_real.append(t)

        pool = strong_real if strong_real else targets
        if not pool:
            return []

        # Prefer prominent central subjects (especially persons/pets near vertical middle 0.35..0.68)
        def hero_rank(t: Target) -> float:
            dx = (t.cx / fw) - 0.50
            dy = (t.cy / fh) - 0.53
            dist = math.hypot(dx * 1.25, dy)
            center_w = math.exp(-(dist / 0.34) ** 2)
            area_w = math.sqrt(max(1.0, t.area) / float(fw * fh))
            cls_w = 1.45 if t.class_id in (0, 15, 16) else 1.0
            edge_pen = 0.35 if (t.x1 < fw * 0.02 or t.x2 > fw * 0.98) and (t.area / float(fw * fh)) < 0.06 else 1.0
            return center_w * (0.35 + area_w * 2.2) * cls_w * (0.6 + 0.4 * t.score) * edge_pen

        primary = max(pool, key=hero_rank)
        primary.is_hero = True
        heroes = [primary]

        # If in a crowd scene and another target stands right beside the primary hero (like two people shaking hands), pair them!
        if len(pool) >= 4:
            for other in pool:
                if other.track_id == primary.track_id:
                    continue
                same_y = abs(other.cy - primary.cy) < max(primary.h, other.h) * 0.35
                close_x = abs(other.cx - primary.cx) < max(primary.w, other.w) * 1.45
                similar_h = 0.65 < (other.h / max(1.0, primary.h)) < 1.55
                if same_y and close_x and similar_h:
                    other.is_hero = True
                    heroes.append(other)
                    break

        self._hero_track_ids = [t.track_id for t in heroes]
        return heroes

    def analyze_frame(
        self,
        rgb: np.ndarray,
        need_depth: bool = False,
        need_masks: bool = True,
        need_flow: bool = False,
        is_static: bool = False,
    ) -> FrameAnalysis:
        h, w = rgb.shape[:2]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        # 1. Optical flow if requested (video mode ink-smear trails)
        flow_uv: Optional[np.ndarray] = None
        if need_flow and self._prev_gray is not None:
            # Compute flow at half res for blazing speed
            sw, sh = max(64, w // 3), max(64, h // 3)
            g0 = cv2.resize(self._prev_gray, (sw, sh), interpolation=cv2.INTER_AREA)
            g1 = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
            fl = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 2, 13, 2, 5, 1.1, 0)
            flow_uv = cv2.resize(fl, (w, h), interpolation=cv2.INTER_LINEAR) * (w / float(sw))
        self._prev_gray = gray

        # 2. Object / person detection FIRST (NanoDet works in both ORT and pure cv2.dnn!)
        raw_dets: List[Tuple[float, float, float, float, float, int]] = []
        if self.nanodet is not None and self.nanodet.available:
            raw_dets = self.nanodet.detect(rgb, score_thresh=0.23)

        # 3. Full-frame foreground matte (PP-HumanSeg for portraits/humans -> 6.6ms studio-clean; U2NetP for pets/objects!)
        full_fg: Optional[np.ndarray] = None
        human_fg: Optional[np.ndarray] = None
        want_fg = need_masks or (need_depth and not (self.depth_est is not None and self.depth_est.available)) or (not raw_dets)
        if want_fg:
            has_prominent_person = any(
                (d[5] == 0) and (((d[2] - d[0]) * (d[3] - d[1])) / float(w * h) >= 0.08) for d in raw_dets
            )
            if self.human_seg is not None and self.human_seg.available and (has_prominent_person or not raw_dets):
                hm = self.human_seg.predict(rgb, refine=True)
                hm_frac = float((hm > 0.35).mean())
                if 0.035 < hm_frac < 0.86:
                    human_fg = hm
                    full_fg = hm
            if full_fg is None:
                if self.u2net is not None and self.u2net.available:
                    full_fg = self.u2net.predict(rgb, refine=True)
                else:
                    full_fg = U2NetSegmenter._fallback_saliency(rgb)
            if full_fg is not None:
                self._cached_fg = full_fg

        if not raw_dets and not (self.nanodet is not None and self.nanodet.available):
            raw_dets = _detect_cv_fallback(rgb, full_fg)

        # Only run static-camera background-diff motion boxes on wide-angle surveillance/crowd scenes
        # (never on close-up portrait/pet videos where head/body movement creates thin edge slivers!)
        has_closeup_subject = (human_fg is not None) or any(
            ((d[2] - d[0]) * (d[3] - d[1])) / float(w * h) >= 0.12 for d in raw_dets
        )
        if has_closeup_subject:
            motion_dets, motion_mask = [], None
        else:
            motion_dets, motion_mask = self._detect_motion_boxes(gray)
            if motion_dets:
                for md in motion_dets:
                    if all(_box_iou(md[:4], rd[:4]) < 0.35 for rd in raw_dets):
                        raw_dets.append(md)

        # Sort & cap raw detections by confidence & density
        max_real = max(8, int(round(28 * self.density)))
        raw_dets.sort(key=lambda d: -d[4])
        raw_dets = raw_dets[:max_real]

        # 4. Track detections smoothly across frames
        if is_static:
            targets = [
                Target(d[0], d[1], d[2], d[3], track_id=i + 1, score=d[4], class_id=d[5], kind="real")
                for i, d in enumerate(raw_dets)
            ]
        else:
            targets = self.tracker.update(raw_dets, w, h)

        # 5. Depth map (computed on demand or cached; never bias Depth Anything V2 with noisy U2Net!)
        depth_map = self._cached_depth
        if need_depth:
            if self.depth_est is not None and self.depth_est.available:
                depth_map = self.depth_est.predict(rgb, fg_mask=None)
            elif self.depth_est is not None:
                depth_map = self.depth_est.predict(rgb, fg_mask=full_fg)
            else:
                depth_map = DepthEstimator._fallback_depth(rgb, full_fg)
            self._cached_depth = depth_map

        # 5b. Check if Depth Anything V2 gives crisp bimodal foreground separation (portraits / pets / close-ups!)
        depth_fg_matte: Optional[np.ndarray] = None
        if depth_map is not None and self.depth_est is not None and self.depth_est.available:
            d_u8 = np.clip(depth_map * 255.0, 0, 255).astype(np.uint8)
            thr, d_bin = cv2.threshold(d_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            d_mask = (d_bin > 127).astype(np.float32)
            fg_frac = float(d_mask.mean())
            if 0.05 < fg_frac < 0.78:
                fg_vals = depth_map[d_mask > 0.5]
                bg_vals = depth_map[d_mask <= 0.5]
                sep = float(np.median(fg_vals) - np.median(bg_vals))
                if sep > 0.24:
                    soft_d = np.clip((depth_map - (thr / 255.0 - 0.045)) / 0.10, 0.0, 1.0)
                    depth_fg_matte = _guided_refine(rgb, soft_d)

        # 6. Pick Hero subject(s) — only lock on strong real subjects before enrichment; pure landscapes pick after enrichment!
        strong_real_before = [
            t for t in targets
            if t.kind == "real" and not (
                (t.x1 < w * 0.03 or t.x2 > w * 0.97) and t.class_id not in (0, 14, 15, 16, 17) and t.score < 0.55
            )
        ]
        hero_targets = self._pick_heroes(targets, w, h) if strong_real_before else []

        # 7. Adaptive surveillance enrichment if scene has few real discrete objects (e.g., portrait, pet, landscape)
        fg_for_enrich = (
            human_fg
            if human_fg is not None
            else (
                depth_fg_matte
                if depth_fg_matte is not None
                else (
                    full_fg
                    if full_fg is not None
                    else (
                        self._cached_fg
                        if (self._cached_fg is not None and self._cached_fg.shape == (h, w))
                        else np.zeros((h, w), dtype=np.float32)
                    )
                )
            )
        )
        target_min = max(8, int(round(14 * self.density)))
        if len(targets) < target_min:
            next_id = max([t.track_id for t in targets], default=0) + 100
            targets = _generate_enriched_targets(rgb, targets, fg_for_enrich, depth_map, target_min, next_id)
            if not hero_targets and targets:
                hero_targets = self._pick_heroes(targets, w, h)

        # 8. Build razor-sharp Hero Mask + Foreground Union Mask (PP-HumanSeg / Depth-fused!)
        hero_mask = np.zeros((h, w), dtype=np.float32)
        fg_mask = np.zeros((h, w), dtype=np.float32)
        if need_masks:
            if full_fg is not None:
                fg_mask = full_fg.copy()
            if motion_mask is not None:
                fg_mask = np.maximum(fg_mask, motion_mask * 0.85)

            if hero_targets:
                hx1 = min(t.x1 for t in hero_targets)
                hy1 = min(t.y1 for t in hero_targets)
                hx2 = max(t.x2 for t in hero_targets)
                hy2 = max(t.y2 for t in hero_targets)
                hero_area_frac = ((hx2 - hx1) * (hy2 - hy1)) / float(w * h)
                is_human_hero = any(t.class_id == 0 for t in hero_targets)
                if hero_targets[0].kind == "env":
                    ix1, iy1, ix2, iy2 = hero_targets[0].int_box(w, h)
                    hero_mask[iy1:iy2, ix1:ix2] = 1.0
                elif human_fg is not None and is_human_hero and hero_area_frac >= 0.08:
                    # Studio-clean PP-HumanSeg portrait/body matte (works with ZERO ORT & ZERO Depth model!)
                    if depth_fg_matte is not None:
                        hero_mask = np.clip(human_fg * 0.65 + depth_fg_matte * 0.35, 0.0, 1.0)
                    else:
                        hero_mask = human_fg.copy()
                    fg_mask = hero_mask.copy()
                elif hero_area_frac < 0.22 and self.u2net is not None and self.u2net.available:
                    hero_mask = self.u2net.predict_crop(rgb, (hx1, hy1, hx2, hy2), pad_ratio=0.30)
                elif depth_fg_matte is not None and hero_area_frac >= 0.16:
                    gate = np.zeros((h, w), dtype=np.float32)
                    pad_x, pad_y = (hx2 - hx1) * 0.12, (hy2 - hy1) * 0.12
                    gx1 = max(0, int(round(hx1 - pad_x)))
                    gy1 = max(0, int(round(hy1 - pad_y)))
                    gx2 = min(w, int(round(hx2 + pad_x)))
                    gy2 = min(h, int(round(hy2 + pad_y)))
                    gate[gy1:gy2, gx1:gx2] = 1.0
                    gate = cv2.GaussianBlur(gate, (0, 0), sigmaX=max(3.0, min(w, h) * 0.012))
                    hero_mask = depth_fg_matte * gate
                    fg_mask = depth_fg_matte.copy()
                elif full_fg is not None:
                    gate = np.zeros((h, w), dtype=np.float32)
                    pad_x, pad_y = (hx2 - hx1) * 0.14, (hy2 - hy1) * 0.10
                    gx1 = max(0, int(round(hx1 - pad_x)))
                    gy1 = max(0, int(round(hy1 - pad_y)))
                    gx2 = min(w, int(round(hx2 + pad_x)))
                    gy2 = min(h, int(round(hy2 + pad_y)))
                    gate[gy1:gy2, gx1:gx2] = 1.0
                    gate = cv2.GaussianBlur(gate, (0, 0), sigmaX=max(3.0, min(w, h) * 0.01))
                    hero_mask = full_fg * gate
                    if (hero_mask > 0.35).sum() < 0.12 * (hx2 - hx1) * (hy2 - hy1):
                        hero_mask = full_fg.copy()

                # Add soft elliptical local silhouettes ONLY in multi-person crowd scenes (never on close-up portraits!)
                real_count = sum(1 for t in targets if t.kind == "real" and t.class_id >= 0)
                if real_count >= 5 and human_fg is None:
                    for t in targets:
                        if t.kind == "real" and (t.area / float(w * h)) < 0.16:
                            ix1, iy1, ix2, iy2 = t.int_box(w, h)
                            patch = gray[iy1:iy2, ix1:ix2].astype(np.float32)
                            ph, pw = patch.shape
                            if patch.size >= 64:
                                bvals = np.concatenate([patch[0, :], patch[-1, :], patch[:, 0], patch[:, -1]])
                                bg_v = float(np.median(bvals))
                                diff = np.abs(patch - bg_v)
                                p82 = max(16.0, float(np.percentile(diff, 82)))
                                sil = np.clip((diff - p82 * 0.25) / (p82 * 0.75), 0.0, 1.0)
                                ell = np.zeros((ph, pw), dtype=np.float32)
                                cv2.ellipse(ell, (pw // 2, ph // 2), (max(1, int(pw * 0.48)), max(1, int(ph * 0.48))), 0, 0, 360, 1.0, -1)
                                ell = cv2.GaussianBlur(ell, (5, 5), 0)
                                fg_mask[iy1:iy2, ix1:ix2] = np.maximum(fg_mask[iy1:iy2, ix1:ix2], sil * ell * 0.90)
            elif human_fg is not None:
                hero_mask = human_fg.copy()
                fg_mask = human_fg.copy()
            elif depth_fg_matte is not None:
                hero_mask = depth_fg_matte.copy()
                fg_mask = depth_fg_matte.copy()
            elif full_fg is not None:
                hero_mask = full_fg.copy()

            fg_mask = np.maximum(fg_mask, hero_mask)

        # Hero ground anchor (bottom-center of hero)
        if hero_targets:
            ax = float(np.mean([t.cx for t in hero_targets])) / float(w)
            ay = float(max(t.y2 for t in hero_targets)) / float(h)
        else:
            ax, ay = 0.50, 0.58

        analysis = FrameAnalysis(
            targets=targets,
            hero_targets=hero_targets,
            hero_mask=hero_mask,
            fg_mask=fg_mask,
            depth_map=depth_map,
            hero_anchor=(float(np.clip(ax, 0.18, 0.82)), float(np.clip(ay, 0.25, 0.88))),
            flow_uv=flow_uv,
            motion_mask=motion_mask,
        )
        self._prev_analysis = analysis
        return analysis
