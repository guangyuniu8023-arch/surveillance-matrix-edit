#!/usr/bin/env python3
"""All 11 procedural TouchDesigner-style VFX renderers for surveillance-matrix-edit.

Zero generative AI models — 100% deterministic local NumPy, OpenCV, SciPy & Pillow VFX:
  1. HERO_WHITE / HERO_WHITE_CLEAN   - Pure gallery-white hero cutout + thin surveillance boxes
  2. HERO_GREEN_ASCII / SINGLE       - Pitch-black + glowing green Matrix ASCII hero silhouette
  3. TILE_EXPAND_WHITE               - Architectural perspective slab cutout reveal + 3D stand-up targets + CRT boxes
  4. FULL_GREEN_MATRIX               - Full-scene green phosphor monospace ASCII field with dark silhouette voids
  5. SUBJECTS_GREEN_ASCII            - Isolated foreground subjects in luminous green Matrix ASCII on pitch black
  6. INK_SMEAR_BW                    - Stark charcoal ink silhouettes + directional ribbed motion-smear feedback trails
  7. NETWORK_WEB_WHITE               - Pure white + drooping catenary node graph + glossy nodes + binary telemetry strings
  8. CONTOUR_WEB_WHITE               - Xerox stippled ink contours layered beneath catenary web & binary telemetry
  9. DEPTH_SILHOUETTE / DEPTH_CARDS  - Smooth monocular depth mist + full-color black-framed cards + white catenary wires
 10. FULL_SCENE_RGB_BOXES / BW_ASCII - Full real scene with strobing RED/GREEN/CYAN CRT scanline boxes + B&W ASCII glitch flashes
 11. WHITE_CARDS_WIRES / HERO_GHOST  - Pure white catenary card collage + ghostly dark hero silhouette pulse
 12. GREEN_CONSTELLATION (+ MATRIX)  - Delaunay glowing green keypoint wireframes + phosphor bloom + reverse diamond collapse
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from scipy.spatial import Delaunay as _ScipyDelaunay
except Exception:
    _ScipyDelaunay = None  # type: ignore

from vision import FrameAnalysis, Target


WHITE_BG = (250, 250, 250)


def _find_font_path(candidates: Sequence[str], fc_pattern: Optional[str] = None) -> Optional[str]:
    win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    search_dirs = [
        win_fonts,
        Path("/usr/share/fonts"),
        Path("/usr/local/share/fonts"),
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/truetype/liberation"),
        Path("/usr/share/fonts/truetype/noto"),
        Path("/usr/share/fonts/opentype/noto"),
        Path("/usr/share/fonts/noto-cjk"),
        Path("/usr/share/fonts/truetype/wqy"),
        Path("/usr/share/fonts/truetype/arphic"),
        Path("/System/Library/Fonts"),
        Path("/System/Library/Fonts/Supplemental"),
        Path("/Library/Fonts"),
    ]
    for name in candidates:
        p = Path(name)
        if p.is_file():
            return str(p)
        for d in search_dirs:
            fp = d / name
            if fp.is_file():
                return str(fp)
    # Recursive fallback scan inside standard Linux/macOS font roots for nested subdirs (e.g., noto-cjk)
    lower_names = {c.lower() for c in candidates}
    for root in (Path("/usr/share/fonts"), Path("/Library/Fonts")):
        if root.is_dir():
            for fp in root.rglob("*"):
                if fp.is_file() and fp.name.lower() in lower_names:
                    return str(fp)
    # Final fallback on Linux/macOS: query fontconfig (`fc-match`) if available
    if fc_pattern and os.name != "nt":
        try:
            import subprocess
            proc = subprocess.run(
                ["fc-match", "-f", "%{file}", fc_pattern],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=3,
            )
            out = proc.stdout.decode("utf-8", errors="ignore").strip()
            if out and Path(out).is_file():
                return out
        except Exception:
            pass
    return None


def _load_font(
    candidates: Sequence[str],
    size: int,
    fc_pattern: Optional[str] = None,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    fp = _find_font_path(candidates, fc_pattern=fc_pattern)
    if fp is not None:
        try:
            return ImageFont.truetype(fp, size=max(8, int(size)))
        except Exception:
            pass
    return ImageFont.load_default()


def _hash_u32(a: int, b: int = 0, c: int = 0) -> int:
    x = (a * 374761393 + b * 668265263 + c * 2147483647) & 0xFFFFFFFF
    x = ((x ^ (x >> 13)) * 1274126177) & 0xFFFFFFFF
    return x ^ (x >> 16)


def _glitch_tag(base_text: str, track_id: int, frame_idx: int, compact: bool = False) -> str:
    """Produce authentic corrupted surveillance tags like 'REPROGRAM', 'REP OGRAM', '$EPR?', '=PG', '#'."""
    text = (base_text or "REPROGRAM").strip().upper()
    if not text:
        text = "REPROGRAM"
    h = _hash_u32(track_id, frame_idx // 2, 19)
    if compact:
        mode = h % 6
        if mode == 0:
            return "#"
        if mode == 1:
            return "?"
        if mode == 2:
            return f"={text[:2]}"
        if mode == 3:
            return f"${text[1:4]}?" if len(text) >= 4 else f"${text}?"
        if mode == 4:
            return f"{text[0]}%"
        return text[: min(len(text), 6)]

    mode = h % 5
    if mode == 0:
        return text
    if mode == 1 and len(text) >= 5:
        cut = 2 + (h >> 4) % max(1, len(text) - 3)
        return text[:cut] + " " + text[cut + 1 :]
    if mode == 2 and len(text) >= 4:
        chars = list(text)
        idx = (h >> 8) % len(chars)
        chars[idx] = "_" if (h & 1) else "0"
        return "".join(chars)
    if mode == 3 and len(text) >= 4:
        return "$" + text[1 : min(len(text), 6)] + "?"
    return text[: max(3, len(text) - 2)]


def _binary_telemetry(node_idx: int, frame_idx: int) -> str:
    """Generate reference-style horizontal monospace binary strings like '0000000000010101 00000000 11011001 01010111'."""
    h1 = _hash_u32(node_idx + 11, frame_idx // 3, 101)
    h2 = _hash_u32(node_idx + 29, frame_idx // 2, 307)
    p1 = f"0000000000{(h1 & 0x3F):06b}"
    p2 = f"000000{(h1 >> 6 & 0x03):02b}"
    p3 = f"{(h2 & 0xFF):08b}"
    p4 = f"{((h2 >> 8) & 0xFF):08b}"
    return f"{p1} {p2} {p3} {p4}"


def _build_catenary_edges(points: Sequence[Tuple[float, float]], k_neighbors: int = 3) -> List[Tuple[int, int]]:
    """Build a connected MST + k-nearest-neighbor undirected edge list for graceful surveillance cables."""
    n = len(points)
    if n < 2:
        return []
    pts = np.asarray(points, dtype=np.float32)
    diff = pts[:, None, :] - pts[None, :, :]
    dist = np.hypot(diff[:, :, 0], diff[:, :, 1])

    edges = set()
    # 1. Prim's MST so the entire network is 100% connected
    in_tree = [False] * n
    in_tree[0] = True
    for _ in range(n - 1):
        best_d = 1e18
        best_u, best_v = -1, -1
        for u in range(n):
            if not in_tree[u]:
                continue
            for v in range(n):
                if in_tree[v]:
                    continue
                if dist[u, v] < best_d:
                    best_d = float(dist[u, v])
                    best_u, best_v = u, v
        if best_v >= 0:
            in_tree[best_v] = True
            edges.add((min(best_u, best_v), max(best_u, best_v)))

    # 2. Add k-nearest neighbors per node
    k = min(k_neighbors, n - 1)
    for i in range(n):
        order = np.argsort(dist[i])
        added = 0
        for j in order[1:]:
            j_int = int(j)
            e = (min(i, j_int), max(i, j_int))
            edges.add(e)
            added += 1
            if added >= k:
                break
    return sorted(edges)


def _draw_catenary_wires(
    canvas: np.ndarray,
    points: Sequence[Tuple[float, float]],
    edges: Sequence[Tuple[int, int]],
    color_rgb: Tuple[int, int, int],
    alpha: float = 0.45,
    thickness: int = 1,
    sag_ratio: float = 0.17,
    phase: float = 0.0,
) -> None:
    """Draw anti-aliased drooping quadratic Bezier catenary cables onto canvas in-place."""
    if not edges or len(points) < 2:
        return
    h, w = canvas.shape[:2]
    layer = np.zeros((h, w), dtype=np.uint8)
    ts = np.linspace(0.0, 1.0, 22, dtype=np.float32)[:, None]
    omt = 1.0 - ts

    for u, v in edges:
        ax, ay = points[u]
        bx, by = points[v]
        d = math.hypot(bx - ax, by - ay)
        if d < 4.0:
            continue
        hval = (_hash_u32(u + 3, v + 7, 13) % 100) / 100.0
        sway = math.sin(phase * 1.9 + hval * 6.283) * min(6.0, d * 0.02)
        sag = float(np.clip(d * sag_ratio * (0.78 + 0.44 * hval), 10.0, max(55.0, min(w, h) * 0.09))) + sway
        mx = 0.5 * (ax + bx)
        my = 0.5 * (ay + by) + sag
        p0 = np.array([[ax, ay]], dtype=np.float32)
        p1 = np.array([[mx, my]], dtype=np.float32)
        p2 = np.array([[bx, by]], dtype=np.float32)
        curve = (omt * omt) * p0 + (2.0 * omt * ts) * p1 + (ts * ts) * p2
        pts_i = np.rint(curve).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(layer, [pts_i], False, 255, thickness=thickness, lineType=cv2.LINE_AA)

    if layer.max() == 0:
        return
    a = (layer.astype(np.float32) / 255.0) * float(alpha)
    col = np.array(color_rgb, dtype=np.float32)[None, None, :]
    out = canvas.astype(np.float32) * (1.0 - a[:, :, None]) + col * a[:, :, None]
    canvas[:] = np.clip(out, 0, 255).astype(np.uint8)


class VFXEngine:
    """High-speed procedural renderer for all 11 surveillance-matrix-edit visual modes."""

    def __init__(
        self,
        width: int,
        height: int,
        tag_text: str = "REPROGRAM",
        intensity: str = "full",
        pace: str = "groove",
        box_change_beats: float = 0.5,
        ascii_step_frames: int = 5,
        camera_motion: bool = False,
    ):
        self.w = int(width)
        self.h = int(height)
        self.min_dim = float(min(width, height))
        self.tag_text = tag_text
        self.intensity = intensity
        self.pace = pace
        self.box_change_beats = max(0.1, float(box_change_beats))
        self.ascii_step_frames = max(1, int(ascii_step_frames))
        self.camera_motion = bool(camera_motion)
        self._cur_beat_pos: float = 0.0
        self._cur_beat_pulse: float = 0.0
        self._cur_box_tick: int = 0
        self._cur_seg_progress: float = 0.0
        self._last_ink_mode: bool = False
        self._prev_mode: str = ""
        self._seg_frame_age: int = 0
        self._prev_rendered: Optional[np.ndarray] = None
        self._cam_M: Optional[np.ndarray] = None
        self._base_constellation_ready: bool = False

        # Monospace cell dimensions scaled to resolution (~6x8 at 1080p)
        self.cell_w = max(5, int(round(self.min_dim / 172.0)))
        self.cell_h = max(7, int(round(self.cell_w * 1.33)))
        self.grid_cols = (self.w + self.cell_w - 1) // self.cell_w
        self.grid_rows = (self.h + self.cell_h - 1) // self.cell_h
        self.glyph_atlas = self._build_glyph_atlas(self.cell_w, self.cell_h)

        # Fonts for labels, binary telemetry, micro-code, and optional subtitles (Windows / Linux / macOS)
        mono_candidates = [
            "consolab.ttf", "courbd.ttf", "lucon.ttf",
            "DejaVuSansMono-Bold.ttf", "LiberationMono-Bold.ttf", "Menlo.ttc", "Courier.ttc",
        ]
        sub_en_candidates = [
            "arialbi.ttf", "seguisbi.ttf", "ariali.ttf",
            "DejaVuSans-BoldOblique.ttf", "LiberationSans-BoldItalic.ttf", "Helvetica.ttc", "DejaVuSans-Bold.ttf",
        ]
        sub_zh_candidates = [
            "msyhbd.ttc", "msyh.ttc", "simhei.ttf",
            "NotoSansCJK-Bold.ttc", "NotoSansCJKsc-Bold.otf", "NotoSansSC-Bold.otf", "NotoSansSC-Bold.ttf",
            "wqy-zenhei.ttc", "wqy-microhei.ttc", "PingFang.ttc", "Hiragino Sans GB.ttc", "STHeiti Medium.ttc",
            "arialbd.ttf",
        ]

        self.font_tag = _load_font(mono_candidates, max(10, int(round(self.min_dim * 0.012))), fc_pattern="monospace:bold")
        self.font_tag_sm = _load_font(mono_candidates, max(9, int(round(self.min_dim * 0.010))), fc_pattern="monospace:bold")
        self.font_binary = _load_font(mono_candidates, max(10, int(round(self.min_dim * 0.0115))), fc_pattern="monospace:bold")
        self.font_micro = _load_font(mono_candidates, max(8, int(round(self.min_dim * 0.0078))), fc_pattern="monospace")
        self.font_sub_en = _load_font(sub_en_candidates, max(18, int(round(self.min_dim * 0.037))), fc_pattern="sans:bold:italic")
        self.font_sub_zh = _load_font(sub_zh_candidates, max(17, int(round(self.min_dim * 0.034))), fc_pattern=":lang=zh:bold")
        self._subtitle_cache: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {}

        # Preallocated black & white canvases
        self.black_frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        self.white_frame = np.full((self.h, self.w, 3), WHITE_BG, dtype=np.uint8)

        # Ribbed charcoal paper texture for ink smear mode (deterministic)
        rng = np.random.default_rng(7709127)
        rib_fine = rng.uniform(0.68, 1.0, size=(self.h, max(4, self.w // 2))).astype(np.float32)
        rib_fine = cv2.resize(rib_fine, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        x_idx = np.arange(self.w, dtype=np.float32)
        y_idx = np.arange(self.h, dtype=np.float32)
        stripe = 0.84 + 0.16 * np.sin(x_idx[None, :] * 0.72 + y_idx[:, None] * 0.18)
        self._charcoal_tex = np.clip(rib_fine * stripe, 0.50, 1.0).astype(np.float32)

        # Cached perspective slab threshold map & temporal ink trail buffer
        self._slab_anchor: Optional[Tuple[float, float]] = None
        self._slab_map: Optional[np.ndarray] = None
        self._ink_trail_buf: Optional[np.ndarray] = None
        self._constellation_cache: Dict[int, Tuple[np.ndarray, List[Tuple[int, int]]]] = {}

    def _build_glyph_atlas(self, cw: int, ch: int) -> np.ndarray:
        """Build a (16, ch, cw) float32 monospace ASCII glyph alpha atlas."""
        ramp = " .,:;-=+*#%@01$X"
        font = _load_font(
            ["consolab.ttf", "courbd.ttf", "lucon.ttf", "DejaVuSansMono-Bold.ttf", "LiberationMono-Bold.ttf"],
            max(8, int(round(ch * 1.08))),
        )
        atlas = np.zeros((len(ramp), ch, cw), dtype=np.float32)
        for i, char in enumerate(ramp):
            if char == " ":
                continue
            im = Image.new("L", (cw * 2, ch * 2), 0)
            dr = ImageDraw.Draw(im)
            dr.text((1, -1), char, fill=255, font=font)
            crop = np.array(im, dtype=np.float32)[:ch, :cw] / 255.0
            if crop.max() < 0.05:
                # Guarantee visible pixel block even if tiny bitmap fallback
                r = max(1, min(cw, ch) // 3)
                crop[ch // 2 - r : ch // 2 + r, cw // 2 - r : cw // 2 + r] = min(1.0, i / 14.0)
            atlas[i] = np.clip(crop * 1.18, 0.0, 1.0)
        return atlas

    def _get_slab_map(self, anchor: Tuple[float, float]) -> np.ndarray:
        """Compute architectural perspective paving-slab activation thresholds in [0, 1]."""
        if self._slab_map is not None and self._slab_anchor is not None:
            if math.hypot(anchor[0] - self._slab_anchor[0], anchor[1] - self._slab_anchor[1]) < 0.025:
                return self._slab_map

        ax, ay = anchor
        yy, xx = np.mgrid[0 : self.h, 0 : self.w].astype(np.float32)
        dx = (xx - ax * self.w) / self.min_dim
        dy = (yy - ay * self.h) / self.min_dim

        # Perspective foreshortened ground axes (skewed ~23 deg & -27 deg like urban paving slabs!)
        dy_p = dy * 1.68
        c1, s1 = math.cos(math.radians(23.0)), math.sin(math.radians(23.0))
        c2, s2 = math.cos(math.radians(-28.0)), math.sin(math.radians(-28.0))
        u = dx * c1 + dy_p * s1
        v = dx * c2 + dy_p * s2

        # Primary concrete slabs + secondary finer overhanging edge slabs
        cell_u, cell_v = 0.21, 0.19
        iu = np.floor(u / cell_u).astype(np.int32)
        iv = np.floor(v / cell_v).astype(np.int32)
        # Deterministic per-slab hash jitter for jagged mosaic expansion
        h_slab = ((iu * 73856093) ^ (iv * 19349663)) & 0xFFFF
        jitter = (h_slab.astype(np.float32) / 65535.0 - 0.5) * 0.26

        # Center of each slab in perspective coordinates
        cu = (iu.astype(np.float32) + 0.5) * cell_u
        cv_c = (iv.astype(np.float32) + 0.5) * cell_v
        slab_dist = np.maximum(np.abs(cu) * 0.92, np.abs(cv_c) * 0.92) + 0.35 * np.hypot(cu, cv_c)

        # Bias upward slightly slower so ground slabs expand under feet before reaching the upper skyline!
        upper_penalty = np.where(dy < -0.18, (-dy - 0.18) * 0.42, 0.0)
        raw = slab_dist + jitter + upper_penalty

        # Add cool narrow architectural overhang tabs on select slab edges
        sub_iu = np.floor(u / (cell_u * 0.5)).astype(np.int64)
        sub_iv = np.floor(v / (cell_v * 0.5)).astype(np.int64)
        sub_h = (((sub_iu * 83492791) ^ (sub_iv * 591558727)) & 0xFF).astype(np.float32) / 255.0
        raw = raw - np.where(sub_h > 0.78, 0.11, 0.0)

        # Normalize to [0.02, 1.0]
        lo = float(np.percentile(raw, 1.5))
        hi = float(np.percentile(raw, 98.5))
        norm = np.clip((raw - lo) / max(hi - lo, 1e-4), 0.0, 1.0).astype(np.float32)
        self._slab_anchor = anchor
        self._slab_map = norm
        return norm

    def _animate_targets(self, targets: Sequence[Target], frame_idx: int, is_static: bool, amp: float = 1.0) -> List[Target]:
        """Apply smooth beat-synced harmonic sway on static photos (no noisy frame-to-frame jitter)."""
        if not is_static:
            return list(targets)
        out: List[Target] = []
        # Smooth musical wave synced to quarter/half-bar rhythm
        w_phase = self._cur_beat_pos * math.pi * 0.5
        for tg in targets:
            ph = (tg.track_id * 1.73) % 6.283
            jx = math.sin(w_phase + ph) * 2.0 * amp
            jy = math.cos(w_phase * 0.85 + ph * 1.3) * 1.6 * amp
            out.append(
                Target(
                    x1=max(0.0, min(self.w - 4.0, tg.x1 + jx)),
                    y1=max(0.0, min(self.h - 4.0, tg.y1 + jy)),
                    x2=max(4.0, min(float(self.w), tg.x2 + jx)),
                    y2=max(4.0, min(float(self.h), tg.y2 + jy)),
                    track_id=tg.track_id,
                    score=tg.score,
                    class_id=tg.class_id,
                    is_hero=tg.is_hero,
                    kind=tg.kind,
                )
            )
        return out

    def _render_ascii_field(
        self,
        intensity_map: np.ndarray,
        frame_idx: int,
        shimmer: float = 0.08,
    ) -> np.ndarray:
        """Vectorized fast monospace glyph mosaic returning float32 (H, W) in [0, 1]."""
        small = cv2.resize(intensity_map, (self.grid_cols, self.grid_rows), interpolation=cv2.INTER_AREA)
        # Calm musical-cadence deterministic Matrix glyph update (no 15Hz TV static flicker)
        eff_shimmer = shimmer * (0.58 if self.pace != "original" else 1.0)
        if eff_shimmer > 0.0:
            step = frame_idx // self.ascii_step_frames
            rr = np.arange(self.grid_rows, dtype=np.int32)[:, None]
            cc = np.arange(self.grid_cols, dtype=np.int32)[None, :]
            h = ((rr * 374761 + cc * 668265 + step * 918273) & 0xFF).astype(np.float32) / 255.0
            small = np.where(small > 0.07, np.clip(small + (h - 0.5) * eff_shimmer * 2.0, 0.0, 1.0), small)
        idx = np.clip((small * 15.4).astype(np.int32), 0, 15)
        tiles = self.glyph_atlas[idx]  # (rows, cols, ch, cw)
        mosaic = tiles.transpose(0, 2, 1, 3).reshape(self.grid_rows * self.cell_h, self.grid_cols * self.cell_w)
        # Modulate glyph opacity cleanly by continuous local brightness for smooth tonal shading
        bright_up = cv2.resize(small, (self.grid_cols * self.cell_w, self.grid_rows * self.cell_h), interpolation=cv2.INTER_NEAREST)
        out = (mosaic * (0.28 + 0.85 * bright_up))[: self.h, : self.w]
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    def _colorize_phosphor_green(self, val: np.ndarray, gain: float = 1.0, bloom: float = 0.38) -> np.ndarray:
        v = np.clip(val * gain, 0.0, 1.0)
        if bloom > 0.01:
            glow = cv2.GaussianBlur(v, (0, 0), sigmaX=max(1.8, self.min_dim * 0.0024))
            v = np.clip(v + glow * bloom, 0.0, 1.0)
        v3 = v * v * v
        r = np.clip(v * 0.15 + v3 * 0.36, 0.0, 1.0)
        g = np.clip(v * 0.96 + v3 * 0.14, 0.0, 1.0)
        b = np.clip(v * 0.18 + v3 * 0.30, 0.0, 1.0)
        return (np.stack([r, g, b], axis=2) * 255.0).astype(np.uint8)

    def _draw_tag_pill(
        self,
        pil_draw: ImageDraw.ImageDraw,
        x1: int,
        y1: int,
        text: str,
        text_color: Tuple[int, int, int],
        compact: bool = False,
    ) -> None:
        font = self.font_tag_sm if compact else self.font_tag
        bbox = pil_draw.textbbox((0, 0), text, font=font)
        tw = max(8, bbox[2] - bbox[0])
        th = max(8, bbox[3] - bbox[1])
        pad_x, pad_y = 3, 2
        px1 = max(0, x1)
        py2 = max(th + pad_y * 2, y1 - 2)
        py1 = py2 - (th + pad_y * 2)
        px2 = min(self.w - 1, px1 + tw + pad_x * 2)
        pil_draw.rectangle([px1, py1, px2, py2], fill=(8, 10, 10))
        pil_draw.text((px1 + pad_x, py1 + pad_y - bbox[1]), text, fill=text_color, font=font)

    def _select_card_targets(self, targets: Sequence[Target]) -> List[Target]:
        """Exclude giant whole-frame close-up boxes (>22% area) from floating cards/constellations when sub-targets exist."""
        frame_area = float(self.w * self.h)
        compact = [t for t in targets if (t.area / frame_area) <= 0.22]
        return compact if len(compact) >= 3 else list(targets)

    def _draw_surveillance_boxes(
        self,
        canvas: np.ndarray,
        src_rgb: np.ndarray,
        targets: Sequence[Target],
        frame_idx: int,
        fill_probability: float = 0.56,
        force_outline_only: bool = False,
    ) -> None:
        """Draw authentic flickering RED/GREEN/CYAN CRT scanline boxes + thin outline tracking boxes + tags."""
        if not targets:
            return
        gray = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        border_w = max(1, int(round(self.min_dim * 0.0018)))
        frame_area = float(self.w * self.h)

        # Sort back-to-front by bottom y2 (draw giant full-body outline first, compact boxes on top!)
        ordered = sorted(targets, key=lambda t: (0 if (t.area / frame_area) > 0.22 else 1, t.y2))
        pill_queue: List[Tuple[int, int, str, Tuple[int, int, int], bool]] = []

        for tg in ordered:
            x1, y1, x2, y2 = tg.int_box(self.w, self.h)
            bw, bh = x2 - x1, y2 - y1
            if bw < 10 or bh < 12:
                continue

            is_giant = (tg.area / frame_area) > 0.22 and len(targets) > 2
            # Musical beat-locked state cycle! In groove/chill mode, stagger boxes across 3 rhythmic groups
            # so only ~1/3 of boxes transition on each half-beat while the rest stay steady and hypnotic!
            if self.pace == "original":
                state_tick = frame_idx // 2
            else:
                state_tick = (self._cur_box_tick + (tg.track_id % 3)) // 2
            hval = _hash_u32(tg.track_id * 17 + 3, state_tick, 71) % 100
            is_filled = (not force_outline_only) and (not is_giant) and (hval < int(fill_probability * 100))

            if is_filled:
                palette_pick = (_hash_u32(tg.track_id, state_tick, 131)) % 3  # 0=RED, 1=GREEN, 2=CYAN
                patch_g = gray[y1:y2, x1:x2]

                # Smart contrast orientation: ensure the subject figure glows brightly against CRT box background!
                if bw >= 8 and bh >= 8:
                    my0, my1 = bh // 4, max(bh // 4 + 1, (3 * bh) // 4)
                    mx0, mx1 = bw // 4, max(bw // 4 + 1, (3 * bw) // 4)
                    center_mean = float(patch_g[my0:my1, mx0:mx1].mean())
                    border_mean = float(
                        np.concatenate([patch_g[0, :], patch_g[-1, :], patch_g[:, 0], patch_g[:, -1]]).mean()
                    )
                    sil = (1.0 - patch_g) if center_mean <= border_mean + 0.04 else patch_g
                else:
                    sil = 1.0 - patch_g

                p12, p94 = np.percentile(sil, [12, 94])
                sil = np.clip((sil - p12) / max(p94 - p12, 0.14), 0.0, 1.0)
                sil = np.power(sil, 0.85)

                # Vertical CRT phosphor ribs + horizontal fine scanlines (exact reference texture!)
                xs = np.arange(bw, dtype=np.float32)[None, :]
                ys = np.arange(bh, dtype=np.float32)[:, None]
                v_ribs = 0.72 + 0.28 * np.cos(xs * (2.0 * math.pi / max(3.0, self.min_dim * 0.0038)))
                h_scan = 0.86 + 0.14 * ((ys.astype(np.int32) & 1) == 0).astype(np.float32)
                crt = sil * v_ribs * h_scan

                if palette_pick == 0:  # RED CRT
                    box_rgb = np.stack(
                        [
                            24.0 + crt * 222.0,
                            3.0 + np.power(crt, 2.4) * 52.0,
                            5.0 + np.power(crt, 2.6) * 36.0,
                        ],
                        axis=2,
                    )
                    border_col = (210, 38, 42)
                    tag_col = (235, 72, 72)
                elif palette_pick == 1:  # GREEN CRT
                    box_rgb = np.stack(
                        [
                            4.0 + np.power(crt, 2.3) * 62.0,
                            24.0 + crt * 218.0,
                            8.0 + np.power(crt, 2.3) * 68.0,
                        ],
                        axis=2,
                    )
                    border_col = (38, 212, 62)
                    tag_col = (72, 238, 92)
                else:  # CYAN X-RAY INVERTED
                    box_rgb = np.stack(
                        [
                            14.0 + np.power(crt, 1.8) * 165.0,
                            48.0 + crt * 204.0,
                            112.0 + crt * 142.0,
                        ],
                        axis=2,
                    )
                    border_col = (85, 224, 255)
                    tag_col = (128, 238, 255)

                box_rgb = np.clip(box_rgb, 0, 255).astype(np.uint8)
                alpha_box = 0.91
                canvas[y1:y2, x1:x2] = (
                    canvas[y1:y2, x1:x2].astype(np.float32) * (1.0 - alpha_box) + box_rgb.astype(np.float32) * alpha_box
                ).astype(np.uint8)
                cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), border_col, thickness=border_w, lineType=cv2.LINE_AA)
            else:
                # Thin crisp surveillance outline (alternating red/green per target on steady beat cadence)
                out_tick = (frame_idx // 6) if self.pace == "original" else (self._cur_box_tick // 2)
                is_red = (tg.track_id + out_tick) % 2 == 0
                border_col = (196, 72, 82) if is_red else (68, 186, 98)
                tag_col = (224, 88, 96) if is_red else (92, 224, 118)
                # Subtle alpha-blended hairline rectangle
                sub = canvas[y1:y2, x1:x2].copy()
                cv2.rectangle(sub, (0, 0), (bw - 1, bh - 1), border_col, thickness=border_w)
                canvas[y1:y2, x1:x2] = cv2.addWeighted(canvas[y1:y2, x1:x2], 0.25, sub, 0.75, 0)

            # Queue tiny header tag pill for crisp PIL text pass (tag glitches calmly on beat, not 15Hz)
            compact_tag = bw < self.min_dim * 0.085
            tag_clock = frame_idx if self.pace == "original" else (self._cur_box_tick * 2)
            tag_str = _glitch_tag(self.tag_text, tg.track_id, tag_clock, compact=compact_tag)
            pill_queue.append((x1, y1, tag_str, tag_col, compact_tag))

        if pill_queue:
            im = Image.fromarray(canvas)
            dr = ImageDraw.Draw(im)
            for px, py, txt, col, is_comp in pill_queue:
                self._draw_tag_pill(dr, px, py, txt, col, compact=is_comp)
            canvas[:] = np.asarray(im, dtype=np.uint8)

    # ------------------------------------------------------------------
    # Individual Mode Renderers
    # ------------------------------------------------------------------

    def render_hero_white(
        self,
        rgb: np.ndarray,
        analysis: FrameAnalysis,
        frame_idx: int,
        cycle_f: int,
        clean: bool = False,
        is_static: bool = False,
    ) -> np.ndarray:
        canvas = self.white_frame.copy()
        a = np.clip(analysis.hero_mask, 0.0, 1.0)
        # Sharpen hero alpha slightly for studio-clean edges on pure white
        a = np.clip((a - 0.18) / 0.65, 0.0, 1.0)
        out = canvas.astype(np.float32) * (1.0 - a[:, :, None]) + rgb.astype(np.float32) * a[:, :, None]
        canvas[:] = np.clip(out, 0, 255).astype(np.uint8)

        if not clean and analysis.hero_targets:
            heroes = self._animate_targets(analysis.hero_targets, frame_idx, is_static, amp=0.45)
            # In original mode match exact reference flickers; in groove/chill pulse once cleanly on the half-beat!
            if self.pace == "original":
                flicker_fill = cycle_f in (2, 5, 7, 10)
            else:
                flicker_fill = 0.50 <= self._cur_seg_progress <= 0.72
            self._draw_surveillance_boxes(
                canvas,
                rgb,
                heroes,
                frame_idx,
                fill_probability=0.75 if flicker_fill else 0.0,
                force_outline_only=not flicker_fill,
            )
        return canvas

    def render_hero_green_ascii(
        self,
        rgb: np.ndarray,
        analysis: FrameAnalysis,
        frame_idx: int,
        cycle_f: int,
        single_only: bool = False,
    ) -> np.ndarray:
        if self.pace == "original":
            if not single_only and cycle_f in (13, 14, 16, 17):
                gain = 0.22 if cycle_f in (13, 16) else 0.08
            else:
                gain = 1.05
        else:
            # Smooth rhythmic glow envelope across the beat (no jarring dim/off chatter)
            gain = 0.88 + 0.24 * math.sin(self._cur_seg_progress * math.pi) + 0.10 * self._cur_beat_pulse

        mask = analysis.hero_mask.copy()
        if single_only and len(analysis.hero_targets) >= 2 and cycle_f < 115:
            # Show just the first hero figure until f115, then both (exact reference detail!)
            t0 = analysis.hero_targets[0]
            x1, y1, x2, y2 = t0.int_box(self.w, self.h)
            gate = np.zeros((self.h, self.w), dtype=np.float32)
            gate[max(0, y1 - 8) : min(self.h, y2 + 8), max(0, x1 - 8) : min(self.w, x2 + 8)] = 1.0
            mask = mask * gate

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        edges = cv2.Canny((gray * 255).astype(np.uint8), 45, 130).astype(np.float32) / 255.0
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
        # High-energy ASCII inside subject silhouette
        field = mask * np.clip(0.32 + 0.55 * edges + 0.35 * (1.0 - gray), 0.0, 1.0)
        ascii_val = self._render_ascii_field(field, frame_idx, shimmer=0.14)
        return self._colorize_phosphor_green(ascii_val, gain=gain, bloom=0.45)

    def render_hero_ghost_dark(self, rgb: np.ndarray, analysis: FrameAnalysis, cycle_f: int) -> np.ndarray:
        """Subtle dark ghostly edge silhouette of hero pulsing faintly on black (f150..f162)."""
        if cycle_f < 152 or cycle_f > 160:
            return self.black_frame.copy()
        # Smooth bell pulse peaking around f156-f159
        phase = math.sin(max(0.0, min(1.0, (cycle_f - 151) / 10.0)) * math.pi)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 55, 145).astype(np.float32) / 255.0
        edges = cv2.GaussianBlur(edges, (3, 3), 0)
        mask = cv2.dilate((analysis.hero_mask > 0.25).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
        ghost = np.clip(edges * mask * (0.28 + 0.42 * phase), 0.0, 1.0)
        g_u8 = (ghost * 185.0).astype(np.uint8)
        return np.stack([g_u8, g_u8, g_u8], axis=2)

    def render_tile_expand_white(
        self,
        rgb: np.ndarray,
        analysis: FrameAnalysis,
        frame_idx: int,
        progress: float,
        is_static: bool = False,
    ) -> np.ndarray:
        """Architectural perspective ground-slab expansion on pure white + 3D upright targets + CRT boxes."""
        slab_map = self._get_slab_map(analysis.hero_anchor)
        thresh = 0.06 + 0.88 * float(np.clip(progress, 0.0, 1.0))
        ground_mask = (slab_map <= thresh).astype(np.float32)

        # Crisp 1.5px architectural paper-cut shadow outline around the revealed concrete slabs
        k3 = np.ones((3, 3), np.uint8)
        edge_ring = np.clip(cv2.dilate(ground_mask, k3) - cv2.erode(ground_mask, k3), 0.0, 1.0)

        # Start composite with revealed ground slabs + hero silhouette standing upright
        reveal_mask = np.maximum(ground_mask, np.clip((analysis.hero_mask - 0.16) / 0.65, 0.0, 1.0))

        # 3D Stand-Up Trick: any target whose feet sit inside the revealed slabs pops UP cleanly into the white sky!
        anim_targets = self._animate_targets(analysis.targets, frame_idx, is_static, amp=0.65)
        active_targets: List[Target] = []
        for tg in anim_targets:
            fx = int(np.clip(round(tg.cx), 0, self.w - 1))
            fy = int(np.clip(round(tg.y2 - 2), 0, self.h - 1))
            if tg.is_hero or ground_mask[fy, fx] > 0.5 or (progress > 0.82 and tg.cy > self.h * 0.25):
                active_targets.append(tg)
                x1, y1, x2, y2 = tg.int_box(self.w, self.h)
                # Union target silhouette cleanly above the slab line
                patch_fg = analysis.fg_mask[y1:y2, x1:x2]
                if patch_fg.max() > 0.28:
                    reveal_mask[y1:y2, x1:x2] = np.maximum(reveal_mask[y1:y2, x1:x2], np.clip(patch_fg * 1.35, 0.0, 1.0))
                else:
                    reveal_mask[y1:y2, x1:x2] = 1.0

        # Smooth anti-aliased composite on pure gallery white
        rm = cv2.GaussianBlur(reveal_mask, (3, 3), 0.6)
        canvas = (
            self.white_frame.astype(np.float32) * (1.0 - rm[:, :, None]) + rgb.astype(np.float32) * rm[:, :, None]
        ).astype(np.uint8)

        # Draw crisp subtle dark border along concrete slab cut edge (only outside upright figures)
        cut_edge = edge_ring * (1.0 - np.clip(analysis.fg_mask * 1.5, 0.0, 1.0))
        if cut_edge.max() > 0.05:
            ce = cut_edge[:, :, None] * 0.55
            canvas = (canvas.astype(np.float32) * (1.0 - ce) + 45.0 * ce).astype(np.uint8)

        # Overlay flickering RED/GREEN/CYAN CRT surveillance boxes on all active targets!
        self._draw_surveillance_boxes(canvas, rgb, active_targets, frame_idx, fill_probability=0.52)
        return canvas

    def render_full_green_matrix(
        self,
        rgb: np.ndarray,
        analysis: FrameAnalysis,
        frame_idx: int,
        mask_to_slabs: float = 1.0,
        dim_gain: float = 1.0,
    ) -> np.ndarray:
        """Full-scene dense green phosphor ASCII Matrix with dark human silhouette voids (m05_green_matrix_full)."""
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        # Stretch contrast so ground & architecture pop vividly in bright Matrix green
        p10, p92 = np.percentile(gray, [10, 92])
        norm = np.clip((gray - p10) / max(p92 - p10, 0.15), 0.0, 1.0)
        edges = cv2.Canny((gray * 255).astype(np.uint8), 50, 140).astype(np.float32) / 255.0
        edges = cv2.GaussianBlur(edges, (3, 3), 0)

        # Keep dark subject silhouettes carved dark against the glowing green floor (signature look!)
        field = np.clip(norm * 0.88 + edges * 0.42, 0.0, 1.0)
        # Punch dark foreground voids softly where subjects are darker than scene average
        fg_void = np.clip(analysis.fg_mask * np.clip(1.05 - norm * 1.15, 0.0, 1.0), 0.0, 0.92)
        field = field * (1.0 - fg_void * 0.88)

        # Suppress blank bright top sky (top 22% with low edges) just like the dark skyline in reference f042!
        yy = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None]
        sky_gate = np.clip((yy - 0.16) / 0.24, 0.0, 1.0)
        top_edge_boost = cv2.GaussianBlur(edges, (0, 0), sigmaX=max(4.0, self.min_dim * 0.015)) * 3.5
        sky_mask = np.clip(sky_gate + top_edge_boost, 0.0, 1.0)
        field *= sky_mask

        if mask_to_slabs < 0.99:
            slab_map = self._get_slab_map(analysis.hero_anchor)
            slab_gate = (slab_map <= mask_to_slabs).astype(np.float32)
            # Always keep central hero silhouette glowing during diamond collapse!
            hero_glow = analysis.hero_mask * (0.45 + 0.55 * edges)
            field = np.maximum(field * slab_gate, hero_glow)

        ascii_val = self._render_ascii_field(field, frame_idx, shimmer=0.11)
        return self._colorize_phosphor_green(ascii_val, gain=dim_gain * 1.08, bloom=0.38 if dim_gain > 0.6 else 0.18)

    def render_subjects_green_ascii(self, rgb: np.ndarray, analysis: FrameAnalysis, frame_idx: int) -> np.ndarray:
        """Pitch-black background with ONLY foreground targets rendered as luminous green ASCII silhouettes (f047..f051)."""
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        edges = cv2.Canny((gray * 255).astype(np.uint8), 40, 125).astype(np.float32) / 255.0
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))

        subj_mask = analysis.fg_mask.copy()
        for tg in analysis.targets:
            if tg.kind == "real" or tg.is_hero:
                x1, y1, x2, y2 = tg.int_box(self.w, self.h)
                subj_mask[y1:y2, x1:x2] = np.maximum(subj_mask[y1:y2, x1:x2], 0.55 * edges[y1:y2, x1:x2])

        field = np.clip(subj_mask * (0.35 + 0.75 * edges + 0.22 * (1.0 - gray)), 0.0, 1.0)
        ascii_val = self._render_ascii_field(field, frame_idx, shimmer=0.15)
        return self._colorize_phosphor_green(ascii_val, gain=1.08, bloom=0.42)

    def render_bw_ascii_glitch(self, rgb: np.ndarray, analysis: FrameAnalysis, frame_idx: int) -> np.ndarray:
        """Gritty monochrome white-on-black stippled ASCII/halftone glitch flash (m14_bw_ascii_edges_f126)."""
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        # High-frequency local contrast + edge sparkle
        blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=max(4.0, self.min_dim * 0.012))
        hp = np.clip((gray - blur) * 2.4 + gray * 0.58, 0.0, 1.0)
        edges = cv2.Canny((gray * 255).astype(np.uint8), 45, 135).astype(np.float32) / 255.0
        field = np.clip(hp * 0.78 + edges * 0.65, 0.0, 1.0)
        # Punch dark pedestrian silhouettes darkly for eerie figure/ground contrast
        field *= (1.0 - np.clip(analysis.fg_mask * (1.0 - gray * 0.85), 0.0, 0.88))
        ascii_val = self._render_ascii_field(field, frame_idx, shimmer=0.22)
        val_u8 = np.clip(np.power(ascii_val, 0.88) * 255.0, 0, 255).astype(np.uint8)
        return np.stack([val_u8, val_u8, val_u8], axis=2)

    def render_ink_smear_bw(
        self,
        rgb: np.ndarray,
        analysis: FrameAnalysis,
        frame_idx: int,
        cycle_f: int,
        is_static: bool = False,
    ) -> np.ndarray:
        """Stark black ink figures (with blown-out white inner highlights) + directional charcoal smear trails (f063..f076)."""
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        fg = np.clip(analysis.fg_mask, 0.0, 1.0)
        # Only inject soft elliptical crowd silhouettes in true multi-person scenes (never stamp hard squares on portraits!)
        frame_area = float(self.w * self.h)
        real_cnt = sum(1 for t in analysis.targets if t.kind == "real")
        if real_cnt >= 5:
            for tg in analysis.targets:
                if tg.kind == "real" and (tg.area / frame_area) < 0.16:
                    x1, y1, x2, y2 = tg.int_box(self.w, self.h)
                    patch = gray[y1:y2, x1:x2]
                    ph, pw = patch.shape
                    if ph >= 6 and pw >= 6:
                        darkness = np.clip((0.55 - patch) * 2.2, 0.0, 1.0)
                        ell = np.zeros((ph, pw), dtype=np.float32)
                        cv2.ellipse(ell, (pw // 2, ph // 2), (max(1, int(pw * 0.48)), max(1, int(ph * 0.48))), 0, 0, 360, 1.0, -1)
                        ell = cv2.GaussianBlur(ell, (5, 5), 0)
                        fg[y1:y2, x1:x2] = np.maximum(fg[y1:y2, x1:x2], darkness * ell * 0.9)

        # Stark pitch-black ink body + blown-out stark white internal highlight cutouts!
        body_ink = np.clip((fg - 0.25) / 0.42, 0.0, 1.0)
        # Landscape / cityscape fallback when foreground mask is very sparse: sculpt organic silhouettes inside salient clusters
        if float(body_ink.mean()) < 0.06:
            edges = cv2.Canny((gray * 255).astype(np.uint8), 50, 145).astype(np.float32) / 255.0
            edges = cv2.GaussianBlur(edges, (7, 7), 0)
            for tg in self._select_card_targets(analysis.targets)[:12]:
                x1, y1, x2, y2 = tg.int_box(self.w, self.h)
                bw_i, bh_i = max(2, x2 - x1), max(2, y2 - y1)
                ell = np.zeros((bh_i, bw_i), dtype=np.float32)
                cv2.ellipse(ell, (bw_i // 2, bh_i // 2), (max(1, int(bw_i * 0.46)), max(1, int(bh_i * 0.46))), 0, 0, 360, 1.0, -1)
                ell = cv2.GaussianBlur(ell, (0, 0), max(2.0, min(bw_i, bh_i) * 0.14))
                patch_sig = np.clip((0.55 - gray[y1:y2, x1:x2]) * 1.4 + edges[y1:y2, x1:x2] * 2.2, 0.0, 1.0)
                body_ink[y1:y2, x1:x2] = np.maximum(body_ink[y1:y2, x1:x2], ell * np.clip(0.35 + patch_sig, 0.0, 1.0))
        inner_hi = np.clip((gray - 0.62) / 0.18, 0.0, 1.0) * body_ink
        crisp_ink = np.clip(body_ink * (1.0 - inner_hi * 0.94), 0.0, 1.0)
        # Slightly thicken outer ink silhouettes for expressive brush weight
        crisp_ink = cv2.GaussianBlur(crisp_ink, (5, 5), 0)
        crisp_ink = np.clip((crisp_ink - 0.18) / 0.58, 0.0, 1.0)

        # Build sweeping ribbed charcoal feedback trail!
        if not is_static and analysis.flow_uv is not None:
            if self._ink_trail_buf is None or not self._last_ink_mode:
                self._ink_trail_buf = crisp_ink.copy() * 0.72
            else:
                # Advect previous trail along optical flow + subtle leftward diagonal sweep
                yy, xx = np.mgrid[0 : self.h, 0 : self.w].astype(np.float32)
                map_x = xx - analysis.flow_uv[:, :, 0] * 1.65 + 4.5
                map_y = yy - analysis.flow_uv[:, :, 1] * 1.45 - 1.5
                warped = cv2.remap(self._ink_trail_buf, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                self._ink_trail_buf = np.clip(np.maximum(warped * 0.86, crisp_ink * 0.82), 0.0, 1.0)
            trail = self._ink_trail_buf * self._charcoal_tex
        else:
            # Multi-echo animated directional charcoal feedback smear (flows smoothly across segment!)
            trail = np.zeros((self.h, self.w), dtype=np.float32)
            base_dx = -self.min_dim * 0.025
            base_dy = self.min_dim * 0.0095
            phase_shift = self._cur_seg_progress * 4.5 if self.pace != "original" else max(0, cycle_f - 63) * 0.38
            for tap in range(1, 13):
                decay = (0.87 ** tap) * 0.78
                wave = math.sin(tap * 0.55 + phase_shift) * self.min_dim * 0.005
                tx = base_dx * (tap + phase_shift * 0.28)
                ty = base_dy * (tap + phase_shift * 0.28) + wave
                M = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty]], dtype=np.float32)
                shifted = cv2.warpAffine(crisp_ink, M, (self.w, self.h), flags=cv2.INTER_LINEAR, borderValue=0)
                trail = np.maximum(trail, shifted * decay)
            # Add subtle horizontal charcoal brush blur & ribbed paper texture
            k_w = max(5, int(round(self.min_dim * 0.018)) | 1)
            trail = cv2.GaussianBlur(trail, (k_w, 5), 0) * self._charcoal_tex

        # Composite pure black crisp ink over ribbed grey charcoal trail on pure white paper
        darkness = np.clip(np.maximum(trail * 0.80, crisp_ink * 0.98), 0.0, 1.0)
        # Keep pure blown-out white inner highlights crisp inside the darkest figures
        darkness = darkness * (1.0 - inner_hi * 0.85)
        paper = (250.0 * (1.0 - darkness)).astype(np.uint8)
        return np.stack([paper, paper, paper], axis=2)

    def render_network_web_white(
        self,
        rgb: np.ndarray,
        analysis: FrameAnalysis,
        frame_idx: int,
        is_static: bool = False,
        with_contours: bool = False,
    ) -> np.ndarray:
        """Pure white + drooping catenary wire web + glossy dark nodes + binary telemetry (f066..f091)."""
        canvas = self.white_frame.copy()

        # Optional stippled black xerox/ink contour fragments underneath (CONTOUR_WEB_WHITE, f086..f091)
        if with_contours:
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            fg = np.clip(analysis.fg_mask, 0.0, 1.0)
            # Calm rhythmic xerox pulse instead of per-frame flicker
            xerox_tick = frame_idx if self.pace == "original" else (frame_idx // self.ascii_step_frames)
            jitter = ((_hash_u32(xerox_tick, 9, 17) % 100) / 100.0 - 0.5) * 0.05
            edges = cv2.Canny((gray * 255).astype(np.uint8), 42, 125).astype(np.float32) / 255.0
            dark_stipple = ((gray < (0.28 + jitter)) & (fg > 0.20)).astype(np.float32)
            speckle = (((np.arange(self.h)[:, None] * 17 + np.arange(self.w)[None, :] * 31 + xerox_tick * 13) % 7) > 1).astype(np.float32)
            ink = np.clip(dark_stipple * speckle * 0.92 + edges * np.clip(fg * 1.4, 0.0, 1.0) * 0.85, 0.0, 1.0)
            ink = cv2.GaussianBlur(ink, (3, 3), 0.5)
            paper = (250.0 * (1.0 - ink * 0.92)).astype(np.uint8)
            canvas[:] = np.stack([paper, paper, paper], axis=2)

        anim_targets = self._animate_targets(self._select_card_targets(analysis.targets), frame_idx, is_static, amp=1.45)
        if len(anim_targets) < 2:
            return canvas

        # Node positions at target visual centers
        pts = [(t.cx, t.cy) for t in anim_targets]
        edges = _build_catenary_edges(pts, k_neighbors=3)
        phase = frame_idx / 30.0
        _draw_catenary_wires(
            canvas,
            pts,
            edges,
            color_rgb=(42, 42, 46),
            alpha=0.46,
            thickness=max(1, int(round(self.min_dim * 0.0014))),
            sag_ratio=0.16,
            phase=phase,
        )

        # Draw glossy dark spherical nodes
        r_node = max(4, int(round(self.min_dim * 0.0056)))
        for px, py in pts:
            ix, iy = int(round(px)), int(round(py))
            cv2.circle(canvas, (ix, iy), r_node, (20, 20, 22), thickness=-1, lineType=cv2.LINE_AA)
            cv2.circle(canvas, (ix - max(1, r_node // 3), iy - max(1, r_node // 3)), max(1, r_node // 3), (95, 95, 100), thickness=-1, lineType=cv2.LINE_AA)

        # Draw 6-8 crisp horizontal binary telemetry strings near spread-out nodes
        im = Image.fromarray(canvas)
        dr = ImageDraw.Draw(im)
        chosen_y: List[float] = []
        min_dy = self.h * 0.065
        for idx, tg in enumerate(sorted(anim_targets, key=lambda t: t.y1)):
            if len(chosen_y) >= 8:
                break
            if any(abs(tg.cy - cy0) < min_dy for cy0 in chosen_y):
                continue
            chosen_y.append(tg.cy)
            bin_clock = frame_idx if self.pace == "original" else (self._cur_box_tick * 3)
            bstr = _binary_telemetry(tg.track_id + idx, bin_clock)
            bbox = dr.textbbox((0, 0), bstr, font=self.font_binary)
            tw = bbox[2] - bbox[0]
            tx = int(np.clip(tg.cx - tw * 0.35, 14, max(14, self.w - tw - 14)))
            ty = int(np.clip(tg.cy - (bbox[3] - bbox[1]) - r_node - 4, 16, self.h - 24))
            dr.text((tx, ty), bstr, fill=(28, 28, 32), font=self.font_binary)

        return np.array(im, dtype=np.uint8)

    def render_depth_silhouette(self, analysis: FrameAnalysis) -> np.ndarray:
        """Pure smooth moody grayscale monocular depth silhouette (m11_depth_map_f093)."""
        depth = analysis.depth_map
        if depth is None:
            return self.black_frame.copy()
        d_u8 = np.clip(depth * 242.0, 0, 255).astype(np.uint8)
        return np.stack([d_u8, d_u8, d_u8], axis=2)

    def render_cards_wires(
        self,
        rgb: np.ndarray,
        analysis: FrameAnalysis,
        frame_idx: int,
        on_depth: bool = True,
        is_static: bool = False,
    ) -> np.ndarray:
        """Full-color black-framed target cutout cards connected by drooping catenary wires (m12 & m15)."""
        if on_depth:
            canvas = self.render_depth_silhouette(analysis)
            wire_col = (232, 236, 240)
            wire_alpha = 0.50
        else:
            canvas = self.white_frame.copy()
            wire_col = (118, 118, 124)
            wire_alpha = 0.46

        anim_targets = self._animate_targets(self._select_card_targets(analysis.targets), frame_idx, is_static, amp=0.9)
        if not anim_targets:
            return canvas

        # Dynamic staggered card pop-in cascade on static photos so cards snap in rhythmically!
        if is_static and self.camera_motion and self.pace != "original" and len(anim_targets) > 3:
            hx_px = analysis.hero_anchor[0] * self.w
            hy_px = analysis.hero_anchor[1] * self.h * 0.85
            by_dist = sorted(anim_targets, key=lambda t: math.hypot(t.cx - hx_px, t.cy - hy_px))
            reveal_frac = min(1.0, (self._cur_seg_progress + 0.08) / 0.36)
            n_show = max(2, int(math.ceil(len(by_dist) * reveal_frac)))
            anim_targets = by_dist[:n_show]

        # Connect catenary wires behind cards (anchored near top-center of each card)
        wire_pts = [(t.cx, t.y1 + t.h * 0.12) for t in anim_targets]
        edges = _build_catenary_edges(wire_pts, k_neighbors=3)
        _draw_catenary_wires(
            canvas,
            wire_pts,
            edges,
            color_rgb=wire_col,
            alpha=wire_alpha,
            thickness=max(1, int(round(self.min_dim * 0.0014))),
            sag_ratio=0.18,
            phase=frame_idx / 30.0,
        )

        # Paste full-color crisp cutout cards sorted back-to-front by bottom y2
        border_w = max(2, int(round(self.min_dim * 0.0022)))
        ordered = sorted(anim_targets, key=lambda t: t.y2)
        pills: List[Tuple[int, int, str, bool]] = []

        for tg in ordered:
            x1, y1, x2, y2 = tg.int_box(self.w, self.h)
            bw, bh = x2 - x1, y2 - y1
            if bw < 10 or bh < 14:
                continue
            canvas[y1:y2, x1:x2] = rgb[y1:y2, x1:x2]
            cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), (12, 12, 14), thickness=border_w)
            compact = (not on_depth) or (bw < self.min_dim * 0.095)
            tag_clock = frame_idx if self.pace == "original" else (self._cur_box_tick * 2)
            txt = _glitch_tag(self.tag_text, tg.track_id, tag_clock, compact=compact)
            pills.append((x1, y1, txt, compact))

        if pills:
            im = Image.fromarray(canvas)
            dr = ImageDraw.Draw(im)
            for px, py, txt, comp in pills:
                self._draw_tag_pill(dr, px, py, txt, (220, 224, 226), compact=comp)
            canvas[:] = np.asarray(im, dtype=np.uint8)
        return canvas

    def render_full_scene_rgb_boxes(
        self,
        rgb: np.ndarray,
        analysis: FrameAnalysis,
        frame_idx: int,
        is_static: bool = False,
    ) -> np.ndarray:
        """Full original frame covered in strobing RED/GREEN/CYAN CRT scanline & outline boxes (m13, m16)."""
        canvas = rgb.copy()
        anim_targets = self._animate_targets(analysis.targets, frame_idx, is_static, amp=0.75)
        self._draw_surveillance_boxes(canvas, rgb, anim_targets, frame_idx, fill_probability=0.58)
        return canvas

    def _extract_target_constellation(
        self,
        gray: np.ndarray,
        fg_mask: np.ndarray,
        tg: Target,
        use_cache: bool,
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """Extract 14-24 structural keypoints + pruned Delaunay triangulation inside one target."""
        if use_cache and tg.track_id in self._constellation_cache:
            return self._constellation_cache[tg.track_id]

        x1, y1, x2, y2 = tg.int_box(self.w, self.h)
        bw, bh = x2 - x1, y2 - y1
        if bw < 12 or bh < 14:
            return np.zeros((0, 2), dtype=np.float32), []

        patch_g = gray[y1:y2, x1:x2]
        patch_fg = fg_mask[y1:y2, x1:x2]
        mask_u8 = (patch_fg > 0.24).astype(np.uint8) * 255
        if mask_u8.sum() < 255 * 30:
            # Fallback soft ellipse mask inside box
            mask_u8 = np.zeros((bh, bw), dtype=np.uint8)
            cv2.ellipse(mask_u8, (bw // 2, bh // 2), (max(2, int(bw * 0.44)), max(2, int(bh * 0.46))), 0, 0, 360, 255, -1)

        min_dist = max(6.0, min(bw, bh) * 0.16)
        corners = cv2.goodFeaturesToTrack(
            patch_g,
            maxCorners=22,
            qualityLevel=0.015,
            minDistance=min_dist,
            mask=mask_u8,
        )
        pts_list: List[Tuple[float, float]] = []
        if corners is not None:
            for pt in corners.reshape(-1, 2):
                pts_list.append((float(x1 + pt[0]), float(y1 + pt[1])))

        # Supplement with evenly sampled silhouette contour points so every figure has crisp constellation shape
        cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cnts:
            main_c = max(cnts, key=cv2.contourArea).reshape(-1, 2)
            if len(main_c) >= 6:
                step = max(1, len(main_c) // 14)
                for pt in main_c[::step]:
                    gx, gy = float(x1 + pt[0]), float(y1 + pt[1])
                    if all(math.hypot(gx - px, gy - py) >= min_dist * 0.85 for px, py in pts_list):
                        pts_list.append((gx, gy))
                        if len(pts_list) >= 24:
                            break

        # Guarantee minimum 6 vertices even for small/smooth targets
        if len(pts_list) < 6:
            for ry in (0.15, 0.42, 0.72, 0.90):
                for rx in (0.30, 0.70):
                    pts_list.append((x1 + bw * rx, y1 + bh * ry))

        pts = np.asarray(pts_list[:24], dtype=np.float32)
        edges: List[Tuple[int, int]] = []
        max_edge = max(bw, bh) * 0.48
        if len(pts) >= 4:
            if _ScipyDelaunay is not None:
                try:
                    tri = _ScipyDelaunay(pts)
                    edge_set = set()
                    for simp in tri.simplices:
                        for a, b in ((simp[0], simp[1]), (simp[1], simp[2]), (simp[2], simp[0])):
                            u, v = int(min(a, b)), int(max(a, b))
                            if math.hypot(pts[u, 0] - pts[v, 0], pts[u, 1] - pts[v, 1]) <= max_edge:
                                edge_set.add((u, v))
                    edges = sorted(edge_set)
                except Exception:
                    edges = _build_catenary_edges([(float(p[0]), float(p[1])) for p in pts], k_neighbors=3)
            else:
                # Zero-scipy pure-OpenCV Subdiv2D Delaunay triangulation fallback!
                try:
                    subdiv = cv2.Subdiv2D((0, 0, self.w + 2, self.h + 2))
                    for p in pts:
                        px = float(np.clip(p[0], 1.0, self.w))
                        py = float(np.clip(p[1], 1.0, self.h))
                        subdiv.insert((px, py))
                    edge_set = set()
                    for tri_coords in subdiv.getTriangleList():
                        t_pts = [(tri_coords[0], tri_coords[1]), (tri_coords[2], tri_coords[3]), (tri_coords[4], tri_coords[5])]
                        idxs = []
                        for tx, ty in t_pts:
                            d_arr = np.hypot(pts[:, 0] - tx, pts[:, 1] - ty)
                            best = int(np.argmin(d_arr))
                            if d_arr[best] < 2.5:
                                idxs.append(best)
                        if len(idxs) == 3:
                            for a, b in ((idxs[0], idxs[1]), (idxs[1], idxs[2]), (idxs[2], idxs[0])):
                                u, v = min(a, b), max(a, b)
                                if u != v and math.hypot(pts[u, 0] - pts[v, 0], pts[u, 1] - pts[v, 1]) <= max_edge:
                                    edge_set.add((u, v))
                    edges = sorted(edge_set) if edge_set else _build_catenary_edges([(float(p[0]), float(p[1])) for p in pts], k_neighbors=3)
                except Exception:
                    edges = _build_catenary_edges([(float(p[0]), float(p[1])) for p in pts], k_neighbors=3)
        elif len(pts) >= 2:
            edges = _build_catenary_edges([(float(p[0]), float(p[1])) for p in pts], k_neighbors=2)

        if use_cache:
            self._constellation_cache[tg.track_id] = (pts, edges)
        return pts, edges

    def render_green_constellation(
        self,
        rgb: np.ndarray,
        analysis: FrameAnalysis,
        frame_idx: int,
        with_matrix_bg: bool = False,
        is_static: bool = False,
    ) -> np.ndarray:
        """Glowing neon-green Delaunay keypoint constellations + phosphor bloom + micro-telemetry (f188..f223)."""
        if with_matrix_bg:
            bg = self.render_full_green_matrix(rgb, analysis, frame_idx, mask_to_slabs=1.0, dim_gain=0.40)
        else:
            bg = self.black_frame.copy()

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        # Use compact surveillance clusters (avoid swallowing screen with 1 huge portrait box)
        card_pool = self._select_card_targets(analysis.targets)
        pool = [t for t in card_pool if t.is_hero or t.kind in ("real", "sub")]
        if len(pool) < 6:
            pool = list(card_pool)
        pool = pool[:16]

        # Dynamic center-outward cluster ignition on static photos when entering GREEN_CONSTELLATION
        if is_static and self.camera_motion and (not with_matrix_bg) and self.pace != "original" and len(pool) > 3:
            hx_px, hy_px = analysis.hero_anchor[0] * self.w, analysis.hero_anchor[1] * self.h * 0.85
            pool = sorted(pool, key=lambda t: math.hypot(t.cx - hx_px, t.cy - hy_px))
            ign_frac = min(1.0, (self._cur_seg_progress + 0.12) / 0.34)
            pool = pool[: max(2, int(math.ceil(len(pool) * ign_frac)))]

        edge_layer = np.zeros((self.h, self.w), dtype=np.float32)
        dot_layer = np.zeros((self.h, self.w), dtype=np.float32)
        micro_labels: List[Tuple[int, int, str]] = []
        dot_r = max(3, int(round(self.min_dim * 0.0042)))
        t_sec = frame_idx / 30.0

        for tg in pool:
            pts, edges = self._extract_target_constellation(gray, analysis.fg_mask, tg, use_cache=is_static)
            if len(pts) == 0:
                continue

            # If camera motion is active on a static photo, warp cached base constellation points by _cam_M!
            if is_static and self._cam_M is not None:
                M = self._cam_M
                pts = np.stack(
                    [
                        pts[:, 0] * M[0, 0] + pts[:, 1] * M[0, 1] + M[0, 2],
                        pts[:, 0] * M[1, 0] + pts[:, 1] * M[1, 1] + M[1, 2],
                    ],
                    axis=1,
                ).astype(np.float32)

            # Subtle organic constellation shimmer per vertex
            if is_static:
                ids = np.arange(len(pts), dtype=np.float32) + tg.track_id * 3.1
                jx = np.sin(t_sec * 3.1 + ids) * 1.4
                jy = np.cos(t_sec * 2.7 + ids * 1.3) * 1.4
                draw_pts = pts + np.stack([jx, jy], axis=1)
            else:
                draw_pts = pts

            # Draw wireframe edges
            e_u8 = np.zeros((self.h, self.w), dtype=np.uint8)
            for u, v in edges:
                p0 = (int(round(draw_pts[u, 0])), int(round(draw_pts[u, 1])))
                p1 = (int(round(draw_pts[v, 0])), int(round(draw_pts[v, 1])))
                cv2.line(e_u8, p0, p1, 200, thickness=1, lineType=cv2.LINE_AA)
            edge_layer = np.maximum(edge_layer, e_u8.astype(np.float32) / 255.0)

            # Draw bright beat-synced pulsing vertex dots (throbs gently on the kick!)
            d_u8 = np.zeros((self.h, self.w), dtype=np.uint8)
            beat_wave = self._cur_beat_pos * math.pi
            for k, (px, py) in enumerate(draw_pts):
                pulse = 0.70 + 0.18 * math.sin(beat_wave + tg.track_id + k * 0.7) + 0.14 * self._cur_beat_pulse
                val = int(np.clip(round(255 * pulse), 90, 255))
                cv2.circle(d_u8, (int(round(px)), int(round(py))), dot_r, val, thickness=-1, lineType=cv2.LINE_AA)
            dot_layer = np.maximum(dot_layer, d_u8.astype(np.float32) / 255.0)

            # Queue 2 tiny blurred micro-telemetry code snippets at top/bottom-right of cluster
            top_pt = draw_pts[int(np.argmin(draw_pts[:, 1]))]
            bot_pt = draw_pts[int(np.argmax(draw_pts[:, 1]))]
            h_hex = _hash_u32(tg.track_id, self._cur_box_tick if self.pace != "original" else (frame_idx // 3), 55)
            micro_labels.append((int(top_pt[0] + 6), int(top_pt[1] - 4), f"{(h_hex & 0xFFFF):04X} {tg.cx:.0f}"))
            micro_labels.append((int(bot_pt[0] + 6), int(bot_pt[1] - 2), f"N.{tg.track_id:02d} {(h_hex >> 16) & 0xFF:02X}"))

        # Render micro-telemetry snippets onto a soft translucent green mask
        micro_layer = np.zeros((self.h, self.w), dtype=np.float32)
        if micro_labels:
            mim = Image.new("L", (self.w, self.h), 0)
            mdr = ImageDraw.Draw(mim)
            for mx, my, txt in micro_labels[:24]:
                if 4 <= mx < self.w - 40 and 4 <= my < self.h - 14:
                    mdr.text((mx, my), txt, fill=165, font=self.font_micro)
            micro_layer = np.asarray(mim, dtype=np.float32) / 255.0

        # Dual-sigma HDR phosphor bloom!
        core = np.clip(edge_layer * 0.65 + dot_layer * 1.15 + micro_layer * 0.42, 0.0, 1.4)
        bloom_tight = cv2.GaussianBlur(core, (0, 0), sigmaX=max(2.0, self.min_dim * 0.0028))
        bloom_wide = cv2.GaussianBlur(core, (0, 0), sigmaX=max(6.0, self.min_dim * 0.0095))
        glow_g = np.clip(edge_layer * 0.72 + dot_layer * 1.0 + micro_layer * 0.45 + bloom_tight * 0.68 + bloom_wide * 0.42, 0.0, 1.0)
        hot_white = np.clip(dot_layer * 0.92 + bloom_tight * 0.25, 0.0, 1.0)

        const_rgb = np.stack(
            [
                np.clip(glow_g * 0.20 + hot_white * 0.76, 0.0, 1.0),
                np.clip(glow_g * 0.98 + hot_white * 0.30, 0.0, 1.0),
                np.clip(glow_g * 0.26 + hot_white * 0.74, 0.0, 1.0),
            ],
            axis=2,
        ) * 255.0

        # Additive screen-like blend over matrix background
        out = np.clip(bg.astype(np.float32) + const_rgb, 0, 255).astype(np.uint8)
        return out

    def _render_subtitle_masks(self, text_en: str, text_zh: str) -> Tuple[np.ndarray, np.ndarray]:
        """Pre-render italic bilingual white text + soft Gaussian shadow masks (cached per lyric cue)."""
        key = (text_en, text_zh)
        cached = self._subtitle_cache.get(key)
        if cached is not None:
            return cached

        band_h = max(90, int(round(self.min_dim * 0.19)))
        pad_x = max(16, int(round(self.w * 0.03)))
        txt_mask = np.zeros((band_h, self.w), dtype=np.float32)

        def draw_italic_line(line: str, font, y_center: int, shear: float = 0.0) -> None:
            tmp = Image.new("L", (self.w, band_h), 0)
            dr = ImageDraw.Draw(tmp)
            bbox = dr.textbbox((0, 0), line, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            tx = max(pad_x, (self.w - tw) // 2 - bbox[0])
            ty = max(4, y_center - th // 2 - bbox[1])
            dr.text((tx, ty), line, fill=255, font=font)
            arr = np.asarray(tmp, dtype=np.float32) / 255.0
            if abs(shear) > 1e-4:
                # Apply sleek forward italic slant (matches Douyin italic Chinese subtitles!)
                cx = self.w * 0.5
                cy = float(y_center)
                M = np.array([[1.0, -shear, shear * cy], [0.0, 1.0, 0.0]], dtype=np.float32)
                arr = cv2.warpAffine(arr, M, (self.w, band_h), flags=cv2.INTER_LINEAR, borderValue=0)
            np.maximum(txt_mask, arr, out=txt_mask)

        if text_en and text_zh:
            draw_italic_line(text_en, self.font_sub_en, int(band_h * 0.30), shear=0.0)
            draw_italic_line(text_zh, self.font_sub_zh, int(band_h * 0.68), shear=0.17)
        elif text_en:
            draw_italic_line(text_en, self.font_sub_en, int(band_h * 0.50), shear=0.0)
        elif text_zh:
            draw_italic_line(text_zh, self.font_sub_zh, int(band_h * 0.50), shear=0.17)

        # Crisp tight edge stroke + soft cinematic Gaussian drop shadow (matches reference on BOTH white & black!)
        dil_r = max(2, int(round(self.min_dim * 0.0032)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_r * 2 + 1, dil_r * 2 + 1))
        halo = cv2.dilate(txt_mask, k)
        sig = max(2.2, self.min_dim * 0.0046)
        shadow = cv2.GaussianBlur(halo, (0, 0), sigmaX=sig, sigmaY=sig)
        # Slight downward-right offset shadow + crisp anti-white edge halo
        off = max(2, int(round(self.min_dim * 0.0026)))
        shadow_shift = np.zeros_like(shadow)
        shadow_shift[off:, off:] = shadow[:-off, :-off]
        shadow_alpha = np.clip(shadow * 0.85 + shadow_shift * 0.72 + halo * 0.35, 0.0, 0.96)

        self._subtitle_cache[key] = (txt_mask, shadow_alpha)
        return txt_mask, shadow_alpha

    def draw_subtitles(
        self,
        canvas: np.ndarray,
        text_en: str = "",
        text_zh: str = "",
        y_norm: float = 0.745,
    ) -> np.ndarray:
        """Reference-style centered italic bilingual subtitles with soft drop shadow (fast cached composite)."""
        if not text_en and not text_zh:
            return canvas
        if not canvas.flags.writeable:
            canvas = canvas.copy()
        txt_mask, shadow_alpha = self._render_subtitle_masks(text_en, text_zh)
        bh = txt_mask.shape[0]
        y0 = int(np.clip(round(self.h * y_norm - bh * 0.5), 0, max(0, self.h - bh)))
        y1 = min(self.h, y0 + bh)
        ch = y1 - y0
        if ch <= 0:
            return canvas
        tm = txt_mask[:ch, :, None]
        sa = shadow_alpha[:ch, :, None]
        roi = canvas[y0:y1, :, :].astype(np.float32)
        # First lay down dark soft shadow, then crisp luminous white text on top
        roi = roi * (1.0 - sa) + 8.0 * sa
        roi = roi * (1.0 - tm) + 252.0 * tm
        canvas[y0:y1, :, :] = np.clip(roi, 0, 255).astype(np.uint8)
        return canvas

    # ------------------------------------------------------------------
    # Dynamic Photo Camera Cinematography & Beat Transitions
    # ------------------------------------------------------------------

    def prewarm_static_constellations(self, base_rgb: np.ndarray, analysis: FrameAnalysis) -> None:
        """Pre-extract Delaunay constellations in base photo coordinates so camera zoom/pan warps smoothly."""
        if self._base_constellation_ready:
            return
        gray = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2GRAY)
        for tg in analysis.targets:
            self._extract_target_constellation(gray, analysis.fg_mask, tg, use_cache=True)
        self._base_constellation_ready = True

    def _compute_camera_params(
        self,
        mode: str,
        analysis: FrameAnalysis,
        seg_progress: float,
        beat_pos: float,
    ) -> Tuple[float, float, float, float, bool]:
        """Return (scale, focus_x_norm, focus_y_norm, depth_parallax_px, mid_punch_edge) for static photo cinematography."""
        p = float(np.clip(seg_progress, 0.0, 1.0))
        # Smooth ease-in-out curve
        ease = p * p * (3.0 - 2.0 * p)
        cycle_idx = int(beat_pos // 16.0)
        alt = 1.0 if (cycle_idx % 2 == 0) else -1.0

        # Hero visual focus point (upper body / face center for portraits, center for crowds)
        if analysis.hero_targets:
            hx1 = min(t.x1 for t in analysis.hero_targets)
            hy1 = min(t.y1 for t in analysis.hero_targets)
            hx2 = max(t.x2 for t in analysis.hero_targets)
            hy2 = max(t.y2 for t in analysis.hero_targets)
            hfx = float(np.clip(0.5 * (hx1 + hx2) / self.w, 0.25, 0.75))
            hfy = float(np.clip((hy1 + (hy2 - hy1) * 0.36) / self.h, 0.22, 0.72))
        else:
            hfx, hfy = 0.50, 0.45

        parallax_px = 0.0
        mid_punch = False

        if mode in ("HERO_WHITE", "HERO_WHITE_CLEAN"):
            scale = 1.00 + 0.06 * ease if cycle_idx % 2 == 0 else 1.07 - 0.06 * ease
            fx, fy = hfx, hfy
        elif mode in ("HERO_GREEN_ASCII", "HERO_GREEN_SINGLE", "SUBJECTS_GREEN_ASCII"):
            scale = 1.04 + 0.05 * ease
            fx, fy = hfx, hfy
        elif mode in ("TILE_EXPAND_WHITE", "TILE_EXPAND_WHITE_FULL"):
            # Dramatic dolly pull-back as ground slabs expand outward!
            scale = 1.11 - 0.11 * ease
            fx = hfx + (0.50 - hfx) * ease
            fy = hfy + (0.50 - hfy) * ease
        elif mode == "FULL_GREEN_MATRIX":
            scale = 1.02 + 0.07 * ease
            fx = 0.50 + alt * 0.03 * (ease - 0.5)
            fy = 0.48 - 0.02 * ease
        elif mode == "INK_SMEAR_BW":
            # Gentle horizontal camera glide synced with charcoal ink smear direction
            scale = 1.05 + 0.03 * ease
            fx = 0.50 + alt * (0.045 - 0.09 * ease)
            fy = 0.48
        elif mode in ("NETWORK_WEB_WHITE", "CONTOUR_WEB_WHITE"):
            scale = 1.01 + 0.05 * ease
            fx = 0.50 - alt * 0.025 * ease
            fy = 0.50
        elif mode in ("DEPTH_SILHOUETTE", "DEPTH_CARDS_WIRES"):
            # True 2.5D depth parallax orbit + slow push-in!
            scale = 1.02 + 0.06 * ease
            fx = 0.50 + alt * 0.02 * math.sin(p * math.pi)
            fy = 0.48
            parallax_px = alt * math.sin(p * math.pi) * (self.min_dim * 0.016)
        elif mode == "WHITE_CARDS_WIRES":
            scale = 1.05 - 0.04 * ease if cycle_idx % 2 == 0 else 1.01 + 0.05 * ease
            fx = 0.50 + alt * 0.025 * (ease - 0.5)
            fy = 0.50
        elif mode == "FULL_SCENE_RGB_BOXES":
            # Chorus Climax: Beat 1 wide establishing shot -> Beat 2 crisp surveillance punch-in to Hero!
            if p < 0.50:
                sp = p / 0.50
                scale = 1.00 + 0.05 * sp if cycle_idx % 2 == 0 else 1.08 - 0.05 * sp
                fx = 0.50 + alt * 0.02 * (sp - 0.5)
                fy = 0.50
            else:
                sp = (p - 0.50) / 0.50
                if p < 0.56:
                    mid_punch = True
                # Punch into focal Hero region on Cycle 1, or upper-diagonal editorial crop on Cycle 2!
                scale = 1.18 + 0.05 * sp if cycle_idx % 2 == 0 else 1.15 - 0.04 * sp
                fx = hfx if cycle_idx % 2 == 0 else float(np.clip(hfx + 0.06 * alt, 0.25, 0.75))
                fy = hfy
        elif mode in ("GREEN_CONSTELLATION", "GREEN_CONSTELLATION_MATRIX"):
            scale = 1.01 + 0.07 * ease
            fx = 0.50 + alt * 0.025 * math.sin(p * math.pi)
            fy = 0.48
            parallax_px = alt * math.sin(p * math.pi) * (self.min_dim * 0.012)
        elif mode == "GREEN_DIAMOND_COLLAPSE":
            scale = 1.02 + 0.08 * ease
            fx, fy = hfx, hfy
        else:
            scale, fx, fy = 1.0, 0.50, 0.50

        return scale, fx, fy, parallax_px, mid_punch

    def _apply_photo_camera(
        self,
        rgb: np.ndarray,
        analysis: FrameAnalysis,
        mode: str,
        seg_progress: float,
        beat_pos: float,
    ) -> Tuple[np.ndarray, FrameAnalysis, bool]:
        """Warp static photo + masks + depth + target boxes cleanly with exact camera affine + 2.5D depth parallax."""
        scale, fx, fy, parallax_px, mid_punch = self._compute_camera_params(mode, analysis, seg_progress, beat_pos)

        # Keep zoomed crop strictly inside source bounds (no ugly edge clipping)
        cx_src = fx * self.w
        cy_src = fy * self.h
        tx = self.w * 0.5 - cx_src * scale
        ty = self.h * 0.5 - cy_src * scale
        min_tx = self.w * (1.0 - scale)
        min_ty = self.h * (1.0 - scale)
        tx = float(np.clip(tx, min_tx, 0.0)) if scale >= 1.0 else tx
        ty = float(np.clip(ty, min_ty, 0.0)) if scale >= 1.0 else ty
        M = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float32)
        self._cam_M = M

        w_rgb = cv2.warpAffine(rgb, M, (self.w, self.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        w_hero = cv2.warpAffine(analysis.hero_mask, M, (self.w, self.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        w_fg = cv2.warpAffine(analysis.fg_mask, M, (self.w, self.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        w_depth = (
            cv2.warpAffine(analysis.depth_map, M, (self.w, self.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            if analysis.depth_map is not None
            else None
        )

        # Optional 2.5D Depth Parallax displacement for volumetric camera orbit!
        if abs(parallax_px) > 0.35 and w_depth is not None:
            yy, xx = np.mgrid[0 : self.h, 0 : self.w].astype(np.float32)
            dx = (w_depth - 0.42) * float(parallax_px)
            map_x = np.clip(xx - dx, 0.0, self.w - 1.0)
            w_rgb = cv2.remap(w_rgb, map_x, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            w_depth = cv2.remap(w_depth, map_x, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            w_fg = cv2.remap(w_fg, map_x, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        def warp_target(tg: Target) -> Target:
            nx1 = tg.x1 * scale + tx
            ny1 = tg.y1 * scale + ty
            nx2 = tg.x2 * scale + tx
            ny2 = tg.y2 * scale + ty
            if abs(parallax_px) > 0.35 and w_depth is not None:
                icx = int(np.clip(round(0.5 * (nx1 + nx2)), 0, self.w - 1))
                icy = int(np.clip(round(0.5 * (ny1 + ny2)), 0, self.h - 1))
                shift_x = float((w_depth[icy, icx] - 0.42) * parallax_px)
                nx1 += shift_x
                nx2 += shift_x
            return Target(nx1, ny1, nx2, ny2, tg.track_id, tg.score, tg.class_id, tg.is_hero, tg.kind)

        w_targets = [warp_target(t) for t in analysis.targets]
        w_heroes = [t for t in w_targets if t.is_hero]
        ax_n = float(np.clip((analysis.hero_anchor[0] * self.w * scale + tx) / self.w, 0.12, 0.88))
        ay_n = float(np.clip((analysis.hero_anchor[1] * self.h * scale + ty) / self.h, 0.20, 0.90))

        cam_analysis = FrameAnalysis(
            targets=w_targets,
            hero_targets=w_heroes,
            hero_mask=w_hero,
            fg_mask=w_fg,
            depth_map=w_depth,
            hero_anchor=(ax_n, ay_n),
            flow_uv=analysis.flow_uv,
            motion_mask=analysis.motion_mask,
        )
        return w_rgb, cam_analysis, mid_punch

    def _apply_beat_transition(
        self,
        frame: np.ndarray,
        mode: str,
        seg_age: int,
        mid_punch: bool = False,
    ) -> np.ndarray:
        """Crisp 3-4 frame beat-locked surveillance transition (RGB split / zoom kick / scan-slice tear / flash)."""
        if mode == "BLACK":
            return frame
        if seg_age > 3 and not mid_punch:
            return frame

        age = 0 if mid_punch else seg_age
        env = max(0.0, 1.0 - age / 3.6)
        if env <= 0.02:
            return frame

        out = frame.copy()
        if mid_punch or mode in ("FULL_GREEN_MATRIX", "FULL_SCENE_RGB_BOXES", "GREEN_CONSTELLATION_MATRIX", "BW_ASCII_GLITCH"):
            # Impact Zoom Kick + RGB Chromatic Channel Split!
            z = 1.0 + 0.055 * env
            M = np.array([[z, 0.0, self.w * (1.0 - z) * 0.5], [0.0, z, self.h * (1.0 - z) * 0.5]], dtype=np.float32)
            out = cv2.warpAffine(out, M, (self.w, self.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            shift = max(2, int(round(self.min_dim * 0.009 * env)))
            r_ch = np.roll(out[:, :, 0], shift, axis=1)
            b_ch = np.roll(out[:, :, 2], -shift, axis=1)
            out[:, :, 0] = r_ch
            out[:, :, 2] = b_ch
            return out

        if mode in ("TILE_EXPAND_WHITE", "CONTOUR_WEB_WHITE", "INK_SMEAR_BW"):
            # Crisp Horizontal Scan-Slice Surveillance Glitch Tear settling into place!
            n_bands = 6
            bh = self.h // n_bands
            for b in range(n_bands):
                h_s = (_hash_u32(b + 11, age, 43) % 21) - 10
                dx = int(round(h_s * (self.min_dim * 0.0022) * env))
                if dx != 0:
                    y0 = b * bh
                    y1 = self.h if b == n_bands - 1 else (b + 1) * bh
                    out[y0:y1] = np.roll(out[y0:y1], dx, axis=1)
            return out

        # Smooth exposure shutter-flash / 2-frame micro-dissolve on editorial white/depth cuts
        if self._prev_rendered is not None and age == 0:
            out = cv2.addWeighted(out, 0.78, self._prev_rendered, 0.22, 0)
        flash = 0.16 * env
        if flash > 0.01:
            out = np.clip(out.astype(np.float32) * (1.0 + flash) + 18.0 * flash, 0, 255).astype(np.uint8)
        return out

    # ------------------------------------------------------------------
    # Master Frame Dispatcher
    # ------------------------------------------------------------------

    def render_mode(
        self,
        mode: str,
        rgb: np.ndarray,
        analysis: FrameAnalysis,
        frame_idx: int,
        cycle_f: int,
        is_static: bool = False,
        seg_progress: float = 0.0,
        beat_pos: float = 0.0,
        beat_pulse: float = 0.0,
    ) -> np.ndarray:
        self._cur_seg_progress = float(np.clip(seg_progress, 0.0, 1.0))
        self._cur_beat_pos = float(beat_pos)
        self._cur_beat_pulse = float(np.clip(beat_pulse, 0.0, 1.0))
        self._cur_box_tick = int(math.floor(max(0.0, beat_pos) / self.box_change_beats))

        if mode != self._prev_mode:
            self._seg_frame_age = 0
            self._prev_mode = mode
        else:
            self._seg_frame_age += 1

        was_ink = self._last_ink_mode
        self._last_ink_mode = mode == "INK_SMEAR_BW"
        self._cam_M = None

        if mode == "BLACK":
            res = np.full((self.h, self.w, 3), 8, dtype=np.uint8) if self.intensity == "soft" else self.black_frame.copy()
            self._prev_rendered = res
            return res

        # Apply dynamic camera cinematography & 2.5D depth parallax on static photos!
        mid_punch = False
        eff_rgb = rgb
        eff_analysis = analysis
        if is_static and self.camera_motion:
            self.prewarm_static_constellations(rgb, analysis)
            eff_rgb, eff_analysis, mid_punch = self._apply_photo_camera(rgb, analysis, mode, seg_progress, beat_pos)

        if mode == "HERO_WHITE":
            res = self.render_hero_white(eff_rgb, eff_analysis, frame_idx, cycle_f, clean=False, is_static=is_static)
        elif mode == "HERO_WHITE_CLEAN":
            res = self.render_hero_white(eff_rgb, eff_analysis, frame_idx, cycle_f, clean=True, is_static=is_static)
        elif mode == "HERO_GREEN_ASCII":
            res = self.render_hero_green_ascii(eff_rgb, eff_analysis, frame_idx, cycle_f, single_only=False)
        elif mode == "HERO_GREEN_SINGLE":
            res = self.render_hero_green_ascii(eff_rgb, eff_analysis, frame_idx, cycle_f, single_only=True)
        elif mode == "HERO_GHOST_DARK":
            res = self.render_hero_ghost_dark(eff_rgb, eff_analysis, cycle_f)
        elif mode == "TILE_EXPAND_WHITE":
            if self.pace == "original":
                p = float(np.clip((cycle_f - 20) / 21.0, 0.0, 1.0))
            else:
                p = 1.0 - math.pow(1.0 - self._cur_seg_progress, 1.55)
            res = self.render_tile_expand_white(eff_rgb, eff_analysis, frame_idx, progress=p, is_static=is_static)
        elif mode == "TILE_EXPAND_WHITE_FULL":
            res = self.render_tile_expand_white(eff_rgb, eff_analysis, frame_idx, progress=0.92, is_static=is_static)
        elif mode == "FULL_GREEN_MATRIX":
            gain = 1.0 + (0.12 * self._cur_beat_pulse if self.pace != "original" else 0.0)
            res = self.render_full_green_matrix(eff_rgb, eff_analysis, frame_idx, mask_to_slabs=1.0, dim_gain=gain)
        elif mode == "SUBJECTS_GREEN_ASCII":
            res = self.render_subjects_green_ascii(eff_rgb, eff_analysis, frame_idx)
        elif mode == "INK_SMEAR_BW":
            self._last_ink_mode = was_ink
            res = self.render_ink_smear_bw(eff_rgb, eff_analysis, frame_idx, cycle_f, is_static=is_static)
            self._last_ink_mode = True
        elif mode == "NETWORK_WEB_WHITE":
            res = self.render_network_web_white(eff_rgb, eff_analysis, frame_idx, is_static=is_static, with_contours=False)
        elif mode == "CONTOUR_WEB_WHITE":
            res = self.render_network_web_white(eff_rgb, eff_analysis, frame_idx, is_static=is_static, with_contours=True)
        elif mode == "DEPTH_SILHOUETTE":
            res = self.render_depth_silhouette(eff_analysis)
        elif mode == "DEPTH_CARDS_WIRES":
            res = self.render_cards_wires(eff_rgb, eff_analysis, frame_idx, on_depth=True, is_static=is_static)
        elif mode == "WHITE_CARDS_WIRES":
            res = self.render_cards_wires(eff_rgb, eff_analysis, frame_idx, on_depth=False, is_static=is_static)
        elif mode == "FULL_SCENE_RGB_BOXES":
            res = self.render_full_scene_rgb_boxes(eff_rgb, eff_analysis, frame_idx, is_static=is_static)
        elif mode == "BW_ASCII_GLITCH":
            res = self.render_bw_ascii_glitch(eff_rgb, eff_analysis, frame_idx)
        elif mode == "GREEN_CONSTELLATION":
            res = self.render_green_constellation(eff_rgb, eff_analysis, frame_idx, with_matrix_bg=False, is_static=is_static)
        elif mode == "GREEN_CONSTELLATION_MATRIX":
            res = self.render_green_constellation(eff_rgb, eff_analysis, frame_idx, with_matrix_bg=True, is_static=is_static)
        elif mode == "GREEN_DIAMOND_COLLAPSE":
            if self.pace == "original":
                frac = float(np.clip((cycle_f - 224) / 5.0, 0.0, 1.0))
                if cycle_f >= 228:
                    res = self.render_hero_green_ascii(eff_rgb, eff_analysis, frame_idx, cycle_f, single_only=False)
                else:
                    res = self.render_full_green_matrix(eff_rgb, eff_analysis, frame_idx, mask_to_slabs=max(0.06, 0.78 * (1.0 - frac * 0.92)), dim_gain=0.95)
            else:
                frac = self._cur_seg_progress
                if frac >= 0.78:
                    res = self.render_hero_green_ascii(eff_rgb, eff_analysis, frame_idx, cycle_f, single_only=False)
                else:
                    res = self.render_full_green_matrix(eff_rgb, eff_analysis, frame_idx, mask_to_slabs=max(0.06, 0.78 * (1.0 - frac * 0.92)), dim_gain=0.95)
        else:
            res = eff_rgb.copy()

        # Apply crisp beat-locked visual transition right on segment boundaries (and chorus punch-ins)
        if self.camera_motion and frame_idx > 0:
            res = self._apply_beat_transition(res, mode, self._seg_frame_age, mid_punch=mid_punch)

        self._prev_rendered = res
        return res
