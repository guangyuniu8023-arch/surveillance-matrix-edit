#!/usr/bin/env python3
"""Render the TouchDesigner / innervintagearts-style Surveillance Matrix Visual Edit
(inspired by Douyin 7709127084643224847) purely with local code — zero generative AI.

Supports BOTH static photos and videos of arbitrary aspect ratio, resolution, FPS, and duration.
Outputs H.264 MP4 + 9-mode QA contact sheet (qa_keyframes.jpg) + cover.png + JSON summary.
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from effects import VFXEngine
from vision import FrameAnalysis, SceneAnalyzer

SKILL_DIR = SCRIPT_DIR.parent
ASSETS_DIR = SKILL_DIR / "assets"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".jfif"}
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".flv", ".wmv", ".ts", ".mts", ".gif"}

# 9 iconic non-black modes + target segment progress for crisp visual QA inspection across all paces
QA_SHOWCASE_MODES = [
    ("HERO_WHITE",                 0.25, "HERO_WHITE"),
    ("TILE_EXPAND_WHITE",          0.65, "TILE_EXPAND"),
    ("FULL_GREEN_MATRIX",          0.45, "GREEN_MATRIX"),
    ("INK_SMEAR_BW",               0.45, "INK_SMEAR"),
    ("NETWORK_WEB_WHITE",          0.40, "CATENARY_WEB"),
    ("DEPTH_CARDS_WIRES",          0.45, "DEPTH_CARDS"),
    ("WHITE_CARDS_WIRES",          0.45, "WHITE_CARDS"),
    ("FULL_SCENE_RGB_BOXES",       0.45, "CRT_BOXES"),
    ("GREEN_CONSTELLATION_MATRIX", 0.45, "CONSTELLATION"),
]

MODES_NEEDING_MASKS = {
    "HERO_WHITE",
    "HERO_WHITE_CLEAN",
    "HERO_GREEN_ASCII",
    "HERO_GREEN_SINGLE",
    "HERO_GHOST_DARK",
    "TILE_EXPAND_WHITE",
    "TILE_EXPAND_WHITE_FULL",
    "FULL_GREEN_MATRIX",
    "SUBJECTS_GREEN_ASCII",
    "INK_SMEAR_BW",
    "CONTOUR_WEB_WHITE",
    "BW_ASCII_GLITCH",
    "GREEN_CONSTELLATION",
    "GREEN_CONSTELLATION_MATRIX",
    "GREEN_DIAMOND_COLLAPSE",
}

MODES_NEEDING_DEPTH = {"DEPTH_SILHOUETTE", "DEPTH_CARDS_WIRES"}


def find_ffmpeg() -> str:
    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return exe
    except Exception:
        pass

    env_ff = os.environ.get("FFMPEG_BINARY") or os.environ.get("IMAGEIO_FFMPEG_EXE")
    if env_ff and os.path.isfile(env_ff):
        return env_ff

    which_ff = shutil.which("ffmpeg")
    if which_ff:
        return which_ff

    repo_root = SKILL_DIR.parent.parent.parent
    for pattern in (
        str(repo_root / ".venv*" / "Lib" / "site-packages" / "imageio_ffmpeg" / "binaries" / "ffmpeg*"),
        str(repo_root / ".venv*" / "lib" / "python*" / "site-packages" / "imageio_ffmpeg" / "binaries" / "ffmpeg*"),
    ):
        for m in sorted(glob.glob(pattern)):
            if os.path.isfile(m):
                return m

    raise FileNotFoundError("FFmpeg not found. Install imageio-ffmpeg (`pip install imageio-ffmpeg`) or ffmpeg on PATH.")


def detect_media_type(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in VIDEO_EXTS:
        if ext == ".gif":
            try:
                with Image.open(path) as im:
                    if getattr(im, "n_frames", 1) <= 1:
                        return "image"
            except Exception:
                pass
        return "video"
    try:
        with Image.open(path) as im:
            im.verify()
        return "image"
    except Exception:
        return "video"


def parse_aspect(aspect: str) -> Optional[Tuple[int, int]]:
    a = aspect.strip().lower()
    if a in ("", "original", "auto", "keep"):
        return None
    m = re.match(r"^(\d+)\s*[:x/]\s*(\d+)$", a)
    if not m:
        raise ValueError(f"Invalid --aspect value: {aspect!r}. Use original, 9:16, 3:4, 1:1, or 16:9.")
    return int(m.group(1)), int(m.group(2))


def parse_hero_box(spec: str) -> Optional[Tuple[float, float, float, float]]:
    s = (spec or "").strip()
    if not s:
        return None
    parts = [float(p.strip()) for p in s.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Invalid --hero-box {spec!r}; expected x1,y1,x2,y2 in 0..1.")
    x1, y1, x2, y2 = parts
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        raise ValueError(f"Invalid --hero-box bounds {spec!r}; must satisfy 0<=x1<x2<=1 and 0<=y1<y2<=1.")
    return (x1, y1, x2, y2)


def compute_target_geometry(
    src_w: int,
    src_h: int,
    aspect: Optional[Tuple[int, int]],
    max_size: int,
) -> Tuple[int, int, int, int, int, int]:
    crop_x, crop_y, crop_w, crop_h = 0, 0, src_w, src_h
    if aspect is not None:
        aw, ah = aspect
        target_ratio = aw / ah
        src_ratio = src_w / src_h
        if src_ratio > target_ratio:
            crop_w = int(round(src_h * target_ratio))
            crop_x = max(0, (src_w - crop_w) // 2)
        else:
            crop_h = int(round(src_w / target_ratio))
            crop_y = max(0, (src_h - crop_h) // 2)

    out_w, out_h = crop_w, crop_h
    if max_size and max_size > 0 and max(out_w, out_h) > max_size:
        scale = max_size / float(max(out_w, out_h))
        out_w = int(round(out_w * scale))
        out_h = int(round(out_h * scale))

    out_w = max(64, (out_w // 2) * 2)
    out_h = max(64, (out_h // 2) * 2)
    return crop_x, crop_y, crop_w, crop_h, out_w, out_h


def probe_media_with_ffmpeg(ffmpeg: str, path: Path) -> dict:
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-i",
        str(path),
        "-vframes",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    stderr_text = proc.stderr.decode("utf-8", errors="replace")

    w, h = 0, 0
    if proc.stdout:
        with Image.open(io.BytesIO(proc.stdout)) as im:
            w, h = im.size
    if w == 0 or h == 0:
        m_dim = re.search(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})", stderr_text)
        if m_dim:
            w, h = int(m_dim.group(1)), int(m_dim.group(2))
        else:
            raise RuntimeError(f"Could not read video dimensions from {path}.\n{stderr_text[-800:]}")

    dur = 0.0
    m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr_text)
    if m_dur:
        dur = int(m_dur.group(1)) * 3600.0 + int(m_dur.group(2)) * 60.0 + float(m_dur.group(3))

    fps = 30.0
    m_fps = re.search(r"(\d+(?:\.\d+)?)\s*fps", stderr_text)
    if m_fps:
        fps = float(m_fps.group(1))
    else:
        m_tbr = re.search(r"(\d+(?:\.\d+)?)\s*tbr", stderr_text)
        if m_tbr:
            fps = float(m_tbr.group(1))
    fps = max(1.0, min(120.0, fps))
    has_audio = bool(re.search(r"Stream #\d+:\d+.*?Audio:", stderr_text))
    return {"width": w, "height": h, "duration": dur, "fps": fps, "has_audio": has_audio}


def probe_audio_duration(ffmpeg: str, path: Path) -> float:
    proc = subprocess.run([ffmpeg, "-hide_banner", "-i", str(path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    text = proc.stderr.decode("utf-8", errors="replace")
    m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", text)
    if m_dur:
        return int(m_dur.group(1)) * 3600.0 + int(m_dur.group(2)) * 60.0 + float(m_dur.group(3))
    return 0.0


class ChoreographyTimeline:
    """Resolves (mode, seg_progress, beat_pos, beat_pulse, cycle_f) for any timestamp t_sec."""

    def __init__(self, pace: str = "groove"):
        cfg = json.loads((ASSETS_DIR / "choreography.json").read_text(encoding="utf-8"))
        paces = cfg.get("paces", {})
        if pace not in paces:
            pace = cfg.get("default_pace", "groove")
        self.pace = pace
        self.ref_fps = float(cfg.get("reference_fps", 30.0))
        self.beat_sec = float(cfg.get("beat_sec", 0.57))
        self.beat_offset_sec = float(cfg.get("beat_offset_sec", 0.05))
        pcfg = paces[pace]
        self.box_change_beats = float(pcfg.get("box_change_beats", 0.5))
        self.ascii_step_frames = int(pcfg.get("ascii_step_frames", 5))
        self.is_beat_based = "segments_beats" in pcfg
        if self.is_beat_based:
            self.cycle_beats = float(pcfg["cycle_beats"])
            self.segments_beats = [
                (float(s["start"]), float(s["end"]), str(s["mode"])) for s in pcfg["segments_beats"]
            ]
            self.cycle_frames = max(1, int(round(self.cycle_beats * self.beat_sec * self.ref_fps)))
            self.frame_table: List[Tuple[str, float]] = []
        else:
            self.cycle_frames = int(pcfg["cycle_frames"])
            self.cycle_beats = (self.cycle_frames / self.ref_fps) / self.beat_sec
            self.segments_beats = []
            self.frame_table = [("BLACK", 0.0)] * self.cycle_frames
            for seg in pcfg["segments"]:
                s = max(0, int(seg["start"]))
                e = min(self.cycle_frames - 1, int(seg["end"]))
                mode = str(seg["mode"])
                span = max(1, e - s)
                for f in range(s, e + 1):
                    self.frame_table[f] = (mode, (f - s) / float(span))

    def eval(self, t_sec: float, speed: float = 1.0, offset: float = 0.0) -> Tuple[str, float, float, float, int]:
        t_eff = max(0.0, t_sec * speed + offset)
        beat_pos = max(0.0, (t_eff - self.beat_offset_sec) / self.beat_sec)
        beat_frac = beat_pos - math.floor(beat_pos)
        beat_pulse = math.exp(-beat_frac * 5.2)

        if self.is_beat_based:
            cyc_b = beat_pos % self.cycle_beats
            cycle_f = int(math.floor(cyc_b * self.beat_sec * self.ref_fps)) % self.cycle_frames
            for s, e, mode in self.segments_beats:
                if s <= cyc_b < e:
                    prog = (cyc_b - s) / max(1e-5, e - s)
                    return mode, float(np.clip(prog, 0.0, 1.0)), beat_pos, beat_pulse, cycle_f
            return self.segments_beats[-1][2], 1.0, beat_pos, beat_pulse, cycle_f

        cycle_f = int(math.floor(t_eff * self.ref_fps)) % self.cycle_frames
        mode, prog = self.frame_table[cycle_f]
        return mode, prog, beat_pos, beat_pulse, cycle_f


def load_subtitle_cues(path_str: str) -> List[Tuple[float, float, str, str]]:
    """Load optional timed subtitles from JSON list or SRT file."""
    if not path_str:
        return []
    p = Path(path_str).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Subtitle file not found: {p}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        data = json.loads(text)
        cues = []
        for item in data:
            cues.append((float(item["start"]), float(item["end"]), str(item.get("en", "")), str(item.get("zh", ""))))
        return cues
    # Simple SRT parser (1st line -> en, 2nd line -> zh)
    cues = []
    blocks = re.split(r"\r?\n\r?\n+", text.strip())
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        m = re.search(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)", blk)
        if not m:
            continue
        t0 = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000.0
        t1 = int(m.group(5)) * 3600 + int(m.group(6)) * 60 + int(m.group(7)) + int(m.group(8)) / 1000.0
        txt_lines = [ln for ln in lines if "-->" not in ln and not ln.isdigit()]
        en = txt_lines[0] if len(txt_lines) >= 1 else ""
        zh = txt_lines[1] if len(txt_lines) >= 2 else ""
        cues.append((t0, t1, en, zh))
    return cues


def estimate_static_background(
    ffmpeg: str,
    video_path: Path,
    src_dur: float,
    out_w: int,
    out_h: int,
    crop_filter: str,
) -> Optional[np.ndarray]:
    """Quickly sample 9 frames across a video; if camera is steady, return temporal median background."""
    if src_dur <= 0.5:
        return None
    samples = []
    for frac in np.linspace(0.05, 0.95, 9):
        t = src_dur * float(frac)
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", str(video_path)]
        if crop_filter:
            cmd += ["-vf", crop_filter]
        cmd += ["-vframes", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if len(proc.stdout) == out_w * out_h * 3:
            samples.append(np.frombuffer(proc.stdout, dtype=np.uint8).reshape(out_h, out_w, 3))
    if len(samples) < 5:
        return None
    stack = np.stack(samples, axis=0)
    med = np.median(stack, axis=0).astype(np.uint8)
    # Check global camera stability via median absolute difference across frames
    mad = float(np.median(np.abs(stack.astype(np.float32) - med.astype(np.float32))))
    if mad > 16.0:
        # Moving/handheld camera — do not use static background subtraction
        return None
    return med


def mux_audio(
    ffmpeg: str,
    video_only_mp4: Path,
    final_mp4: Path,
    actual_duration: float,
    audio_mode: str,
    input_path: Path,
    input_has_audio: bool,
    ref_audio_path: Path,
    soundtrack_override: Optional[Path],
    bgm_volume: float,
) -> str:
    mode = audio_mode.strip().lower()
    if soundtrack_override is not None:
        bgm_path = soundtrack_override
        if mode == "original":
            mode = "mix"
        elif mode == "mute":
            mode = "reference"
    else:
        bgm_path = ref_audio_path

    if mode == "original" and not input_has_audio:
        mode = "mute"
    if mode == "mix" and not input_has_audio:
        mode = "reference"
    if mode in ("reference", "mix") and not bgm_path.is_file():
        mode = "original" if input_has_audio else "mute"

    if mode == "mute":
        shutil.move(str(video_only_mp4), str(final_mp4))
        return "mute"

    if mode == "original":
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(video_only_mp4),
            "-i", str(input_path),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
            "-t", f"{actual_duration:.6f}",
            "-shortest", "-movflags", "+faststart",
            str(final_mp4),
        ]
        subprocess.run(cmd, check=True)
        video_only_mp4.unlink(missing_ok=True)
        return "original"

    bgm_dur = probe_audio_duration(ffmpeg, bgm_path)
    need_loop = bgm_dur > 0.1 and actual_duration > bgm_dur + 0.08
    fade_d = min(0.35, actual_duration * 0.12)
    fade_st = max(0.0, actual_duration - fade_d)

    if mode == "reference":
        # Fast lossless copy when exact single-pass duration & unity volume & bundled m4a
        if (
            soundtrack_override is None
            and not need_loop
            and abs(bgm_volume - 1.0) < 1e-3
            and actual_duration >= bgm_dur - 0.15
        ):
            cmd = [
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(video_only_mp4),
                "-i", str(bgm_path),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "copy",
                "-t", f"{actual_duration:.6f}",
                "-shortest", "-movflags", "+faststart",
                str(final_mp4),
            ]
        else:
            cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(video_only_mp4)]
            if need_loop:
                cmd += ["-stream_loop", "-1"]
            cmd += [
                "-i", str(bgm_path),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy",
                "-af", f"volume={bgm_volume:.3f},atrim=0:{actual_duration:.6f},afade=t=out:st={fade_st:.4f}:d={fade_d:.4f}",
                "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
                "-t", f"{actual_duration:.6f}",
                "-movflags", "+faststart",
                str(final_mp4),
            ]
        subprocess.run(cmd, check=True)
        video_only_mp4.unlink(missing_ok=True)
        return "reference"

    # mode == "mix"
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(video_only_mp4), "-i", str(input_path)]
    if need_loop:
        cmd += ["-stream_loop", "-1"]
    cmd += [
        "-i", str(bgm_path),
        "-filter_complex",
        (
            f"[1:a]atrim=0:{actual_duration:.6f},asetpts=PTS-STARTPTS,volume=0.85[a0];"
            f"[2:a]atrim=0:{actual_duration:.6f},asetpts=PTS-STARTPTS,volume={bgm_volume:.3f},"
            f"afade=t=out:st={fade_st:.4f}:d={fade_d:.4f}[a1];"
            f"[a0][a1]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]"
        ),
        "-map", "0:v:0", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
        "-t", f"{actual_duration:.6f}",
        "-movflags", "+faststart",
        str(final_mp4),
    ]
    subprocess.run(cmd, check=True)
    video_only_mp4.unlink(missing_ok=True)
    return "mix"


def save_qa_contact_sheet(captured: List[Tuple[str, float, np.ndarray]], out_path: Path) -> None:
    if not captured:
        return
    n = len(captured)
    cols = 3
    rows = (n + cols - 1) // cols
    h0, w0 = captured[0][2].shape[:2]
    tile_w = 360
    tile_h = max(120, int(round(tile_w * h0 / float(w0))))
    pad = 10
    sheet = Image.new("RGB", (cols * tile_w + (cols + 1) * pad, rows * tile_h + (rows + 1) * pad), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)

    for idx, (label, t_sec, rgb) in enumerate(captured):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = pad + r * (tile_h + pad)
        tile = Image.fromarray(rgb).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        sheet.paste(tile, (x0, y0))
        tag = f"{label} · {t_sec:.2f}s"
        draw.rectangle([x0 + 6, y0 + 6, x0 + 6 + len(tag) * 7 + 12, y0 + 26], fill=(10, 10, 14))
        draw.text((x0 + 12, y0 + 10), tag, fill=(120, 255, 145))

    sheet.save(out_path, quality=92)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Render pure-code Surveillance Matrix Visual Edit (Douyin 7709127084643224847) from any photo or video."
    )
    p.add_argument("--input", "-i", required=True, help="Input image or video path.")
    p.add_argument("--out", "-o", required=True, help="Output directory or .mp4 file path.")
    p.add_argument("--aspect", default="original", help="Aspect crop: original (default), 9:16, 3:4, 1:1, 16:9.")
    p.add_argument("--max-size", type=int, default=1920, help="Max long-edge pixels (default 1920; 0 = keep original).")
    p.add_argument("--duration", type=float, default=0.0, help="Output duration in seconds (0 = auto: ~20.4s for image; for video keeps original length if <=20.4s, or trims to ~20.4s if longer).")
    p.add_argument("--fps", type=float, default=0.0, help="Output FPS (0 = auto: 30fps for image, source fps for video).")
    p.add_argument("--pace", choices=["groove", "chill", "original"], default="groove", help="Visual rhythm preset: groove (default, 105.26 BPM beat-locked smooth cadence), chill (slower editorial holds, no black strobes), or original (exact rapid 240f Douyin strobe).")
    p.add_argument("--camera-motion", choices=["auto", "on", "off"], default="auto", help="Dynamic camera zoom/pan, 2.5D depth parallax, chorus punch-in cuts & beat transitions: auto (default: on for photos, off for videos), on, or off.")
    p.add_argument("--speed", type=float, default=1.0, help="Choreography playback speed multiplier (default 1.0).")
    p.add_argument("--offset", type=float, default=0.0, help="Cycle start offset in seconds (default 0.0).")
    p.add_argument("--density", type=float, default=1.0, help="Surveillance target box/node density multiplier 0.4~2.0 (default 1.0).")
    p.add_argument("--tag-text", default="REPROGRAM", help="Base surveillance header tag text (default REPROGRAM).")
    p.add_argument("--intensity", choices=["full", "soft"], default="full", help="Strobe intensity: full (exact reference) or soft (gentler black blinks).")
    p.add_argument("--detector", choices=["auto", "cv"], default="auto", help="Vision engine: auto (bundled NanoDet+U2Net+Depth) or cv (pure OpenCV fallback).")
    p.add_argument("--hero-box", default="", help="Optional normalized hero box x1,y1,x2,y2 (e.g. 0.40,0.35,0.60,0.65).")
    p.add_argument("--audio", choices=["reference", "original", "mix", "mute"], default="reference", help="Audio track mode (default reference).")
    p.add_argument("--soundtrack", default="", help="Optional custom audio/video file as BGM.")
    p.add_argument("--bgm-volume", type=float, default=1.0, help="BGM volume multiplier (default 1.0).")
    p.add_argument("--lyrics", choices=["auto", "reference", "off"], default="auto", help="Synced bilingual reference lyrics: auto (default: on when using reference soundtrack), reference (always on), or off (clean no lyrics).")
    p.add_argument("--subtitle-text", default="", help="Optional static English/primary subtitle line (overrides --lyrics).")
    p.add_argument("--subtitle-zh", default="", help="Optional static Chinese/secondary subtitle line (overrides --lyrics).")
    p.add_argument("--subtitle-file", default="", help="Optional timed SRT or JSON subtitle cue file (overrides --lyrics).")
    p.add_argument("--allow-depth-download", action="store_true", help="Allow one-time download of Depth Anything V2 Small if not cached locally.")
    p.add_argument("--crf", type=int, default=18, help="H.264 CRF quality (default 18).")
    p.add_argument("--no-qa", action="store_true", help="Skip generating qa_keyframes.jpg and cover.png.")
    return p


def main() -> int:
    t_start = time.perf_counter()
    args = build_arg_parser().parse_args()

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    out_arg = Path(args.out).expanduser().resolve()
    if out_arg.suffix.lower() == ".mp4":
        final_mp4 = out_arg
        out_dir = out_arg.parent
    else:
        out_dir = out_arg
        final_mp4 = out_dir / "output.mp4"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_video = out_dir / f".tmp_video_{os.getpid()}.mp4"

    ffmpeg = find_ffmpeg()
    timeline = ChoreographyTimeline(pace=args.pace)
    ref_fps = timeline.ref_fps
    aspect_tuple = parse_aspect(args.aspect)
    hero_box_norm = parse_hero_box(args.hero_box)
    subtitle_cues = load_subtitle_cues(args.subtitle_file)
    using_ref_bgm = (not args.soundtrack) and (args.audio in ("reference", "mix"))
    lyrics_mode = args.lyrics
    ref_lyrics_path = ASSETS_DIR / "reference_lyrics.json"
    if not subtitle_cues and not args.subtitle_text and not args.subtitle_zh:
        if lyrics_mode == "reference" or (lyrics_mode == "auto" and using_ref_bgm):
            if ref_lyrics_path.is_file():
                subtitle_cues = load_subtitle_cues(str(ref_lyrics_path))
                lyrics_mode = "reference"
            else:
                lyrics_mode = "off"
        else:
            lyrics_mode = "off"
    else:
        lyrics_mode = "custom"
    media_type = detect_media_type(input_path)

    # Probe source & geometry
    base_image_rgb: Optional[np.ndarray] = None
    input_has_audio = False
    src_dur = 0.0
    crop_filter = ""
    ref_dur = probe_audio_duration(ffmpeg, ASSETS_DIR / "reference.m4a") or 20.433

    if media_type == "image":
        with Image.open(input_path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            src_w, src_h = im.size
            cx, cy, cw, ch, out_w, out_h = compute_target_geometry(src_w, src_h, aspect_tuple, args.max_size)
            if (cx, cy, cw, ch) != (0, 0, src_w, src_h):
                im = im.crop((cx, cy, cx + cw, cy + ch))
            if (out_w, out_h) != im.size:
                im = im.resize((out_w, out_h), Image.Resampling.LANCZOS)
            base_image_rgb = np.asarray(im, dtype=np.uint8)

        out_fps = float(args.fps) if args.fps > 0 else ref_fps
        target_dur = float(args.duration) if args.duration > 0 else ref_dur
        total_frames = max(1, int(round(target_dur * out_fps)))
    else:
        vinfo = probe_media_with_ffmpeg(ffmpeg, input_path)
        src_w, src_h = vinfo["width"], vinfo["height"]
        input_has_audio = bool(vinfo["has_audio"])
        src_dur = float(vinfo["duration"])
        cx, cy, cw, ch, out_w, out_h = compute_target_geometry(src_w, src_h, aspect_tuple, args.max_size)
        out_fps = float(args.fps) if args.fps > 0 else float(vinfo["fps"])
        if args.duration > 0:
            target_dur = float(args.duration)
        elif src_dur > 0.2:
            # Video default: keep exact source duration if <= ~20.4s; trim cleanly to ~20.4s if longer
            target_dur = min(src_dur, ref_dur)
        else:
            target_dur = ref_dur
        total_frames = max(1, int(round(target_dur * out_fps)))

        vf_parts = []
        if (cx, cy, cw, ch) != (0, 0, src_w, src_h):
            vf_parts.append(f"crop={cw}:{ch}:{cx}:{cy}")
        if (out_w, out_h) != (cw, ch):
            vf_parts.append(f"scale={out_w}:{out_h}:flags=lanczos")
        if args.fps > 0:
            vf_parts.append(f"fps={out_fps:.6f}")
        crop_filter = ",".join(vf_parts)

    # Resolve camera motion (default ON for static images, OFF for live videos)
    enable_cam_motion = (args.camera_motion == "on") or (args.camera_motion == "auto" and media_type == "image")

    # Initialize vision analyzer & procedural VFX engine
    analyzer = SceneAnalyzer(
        detector_mode=args.detector,
        density=float(args.density),
        hero_box_norm=hero_box_norm,
        allow_depth_download=bool(args.allow_depth_download),
    )
    vfx = VFXEngine(
        out_w,
        out_h,
        tag_text=args.tag_text,
        intensity=args.intensity,
        pace=timeline.pace,
        box_change_beats=timeline.box_change_beats,
        ascii_step_frames=timeline.ascii_step_frames,
        camera_motion=enable_cam_motion,
    )

    static_analysis: Optional[FrameAnalysis] = None
    if media_type == "image":
        assert base_image_rgb is not None
        static_analysis = analyzer.analyze_frame(
            base_image_rgb,
            need_depth=True,
            need_masks=True,
            need_flow=False,
            is_static=True,
        )
    else:
        bg_med = estimate_static_background(ffmpeg, input_path, src_dur, out_w, out_h, crop_filter)
        if bg_med is not None:
            analyzer.set_background_median(bg_med)

    # Subtitle lookup helper (loops cleanly if video is longer than reference audio)
    ref_lyric_dur = max((t1 for _, t1, _, _ in subtitle_cues), default=0.0) if (subtitle_cues and lyrics_mode == "reference") else 0.0

    def resolve_subtitles(t_sec: float) -> Tuple[str, str]:
        if subtitle_cues:
            q_t = (t_sec % ref_lyric_dur) if (ref_lyric_dur > 0.5 and t_sec > ref_lyric_dur) else t_sec
            for t0, t1, en, zh in subtitle_cues:
                if t0 <= q_t <= t1:
                    return en, zh
            return "", ""
        return args.subtitle_text, args.subtitle_zh

    # Spawn H.264 FFmpeg encoder
    enc_cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{out_w}x{out_h}", "-r", f"{out_fps:.6f}",
        "-i", "-",
        "-an",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(int(args.crf)),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(tmp_video),
    ]
    enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert enc_proc.stdin is not None

    # Track 9 showcase QA frames (first clean mid-segment hit per iconic mode) + high-impact cover
    qa_slots: Dict[str, Tuple[str, float, np.ndarray]] = {}
    qa_targets = {m: (prog_t, lbl) for m, prog_t, lbl in QA_SHOWCASE_MODES}
    cover_rgb: Optional[np.ndarray] = None
    fallback_cover: Optional[np.ndarray] = None

    speed = max(0.1, float(args.speed))
    offset = float(args.offset)
    frames_written = 0
    last_analysis: Optional[FrameAnalysis] = static_analysis
    last_depth_frame = -999

    def maybe_capture_qa(mode_name: str, seg_prog: float, t_sec_val: float, frame_rgb: np.ndarray) -> None:
        nonlocal cover_rgb, fallback_cover
        if mode_name in qa_targets and mode_name not in qa_slots:
            req_prog, lbl = qa_targets[mode_name]
            if seg_prog >= req_prog:
                qa_slots[mode_name] = (lbl, t_sec_val, frame_rgb.copy())
        if mode_name == "FULL_SCENE_RGB_BOXES" and seg_prog >= 0.40 and cover_rgb is None:
            cover_rgb = frame_rgb.copy()
        if fallback_cover is None and mode_name != "BLACK":
            fallback_cover = frame_rgb.copy()

    try:
        if media_type == "image":
            assert base_image_rgb is not None and static_analysis is not None
            for i in range(total_frames):
                t_sec = i / out_fps
                mode, seg_prog, beat_pos, beat_pulse, cycle_f = timeline.eval(t_sec, speed=speed, offset=offset)

                frame_in = base_image_rgb
                rendered = vfx.render_mode(
                    mode,
                    frame_in,
                    static_analysis,
                    frame_idx=i,
                    cycle_f=cycle_f,
                    is_static=True,
                    seg_progress=seg_prog,
                    beat_pos=beat_pos,
                    beat_pulse=beat_pulse,
                )
                sub_en, sub_zh = resolve_subtitles(t_sec)
                if sub_en or sub_zh:
                    rendered = vfx.draw_subtitles(rendered, sub_en, sub_zh)

                enc_proc.stdin.write(rendered.tobytes())
                maybe_capture_qa(mode, seg_prog, t_sec, rendered)
                frames_written += 1
        else:
            need_video_loop = src_dur > 0.1 and target_dur > src_dur + 0.05
            dec_cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"]
            if need_video_loop:
                dec_cmd += ["-stream_loop", "-1"]
            dec_cmd += ["-i", str(input_path)]
            if crop_filter:
                dec_cmd += ["-vf", crop_filter]
            dec_cmd += ["-t", f"{target_dur + 0.2:.6f}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
            dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            assert dec_proc.stdout is not None
            frame_bytes = out_w * out_h * 3
            try:
                while frames_written < total_frames:
                    raw = dec_proc.stdout.read(frame_bytes)
                    if len(raw) < frame_bytes:
                        break
                    src_rgb = np.frombuffer(raw, dtype=np.uint8).reshape(out_h, out_w, 3)
                    t_sec = frames_written / out_fps
                    mode, seg_prog, beat_pos, beat_pulse, cycle_f = timeline.eval(t_sec, speed=speed, offset=offset)

                    if mode == "BLACK":
                        rendered = vfx.render_mode(
                            mode,
                            src_rgb,
                            last_analysis or analyzer.analyze_frame(src_rgb, False, False),
                            frames_written,
                            cycle_f,
                            is_static=False,
                            seg_progress=seg_prog,
                            beat_pos=beat_pos,
                            beat_pulse=beat_pulse,
                        )
                    else:
                        depth_stride = 3 if (analyzer.depth_est and analyzer.depth_est.runner and analyzer.depth_est.runner.backend == "cv2") else 2
                        need_depth = (
                            (last_analysis is None)
                            or ((mode in MODES_NEEDING_DEPTH) and ((frames_written - last_depth_frame >= depth_stride) or last_analysis.depth_map is None))
                        )
                        need_masks = mode in MODES_NEEDING_MASKS
                        need_flow = mode == "INK_SMEAR_BW"
                        analysis = analyzer.analyze_frame(
                            src_rgb,
                            need_depth=need_depth,
                            need_masks=need_masks,
                            need_flow=need_flow,
                            is_static=False,
                        )
                        if need_depth:
                            last_depth_frame = frames_written
                        last_analysis = analysis
                        rendered = vfx.render_mode(
                            mode,
                            src_rgb,
                            analysis,
                            frame_idx=frames_written,
                            cycle_f=cycle_f,
                            is_static=False,
                            seg_progress=seg_prog,
                            beat_pos=beat_pos,
                            beat_pulse=beat_pulse,
                        )

                    sub_en, sub_zh = resolve_subtitles(t_sec)
                    if sub_en or sub_zh:
                        rendered = vfx.draw_subtitles(rendered, sub_en, sub_zh)

                    enc_proc.stdin.write(rendered.tobytes())
                    maybe_capture_qa(mode, seg_prog, t_sec, rendered)
                    frames_written += 1
            finally:
                dec_proc.stdout.close()
                dec_proc.wait()
    finally:
        enc_proc.stdin.close()
        enc_err = enc_proc.stderr.read().decode("utf-8", errors="replace") if enc_proc.stderr else ""
        ret = enc_proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg encoding failed (code {ret}):\n{enc_err}")

    if frames_written == 0:
        raise RuntimeError("No frames were rendered from input media.")

    actual_dur = frames_written / out_fps
    soundtrack_path = Path(args.soundtrack).expanduser().resolve() if args.soundtrack else None
    resolved_audio = mux_audio(
        ffmpeg=ffmpeg,
        video_only_mp4=tmp_video,
        final_mp4=final_mp4,
        actual_duration=actual_dur,
        audio_mode=args.audio,
        input_path=input_path,
        input_has_audio=input_has_audio,
        ref_audio_path=ASSETS_DIR / "reference.m4a",
        soundtrack_override=soundtrack_path,
        bgm_volume=float(args.bgm_volume),
    )

    qa_path = out_dir / "qa_keyframes.jpg"
    cover_path = out_dir / "cover.png"
    if not args.no_qa:
        ordered_qa = [qa_slots[m] for m, _, _ in QA_SHOWCASE_MODES if m in qa_slots]
        if ordered_qa:
            save_qa_contact_sheet(ordered_qa, qa_path)
        chosen_cover = cover_rgb if cover_rgb is not None else fallback_cover
        if chosen_cover is not None:
            Image.fromarray(chosen_cover).save(cover_path)

    elapsed = time.perf_counter() - t_start
    sample_targets = last_analysis.targets if last_analysis is not None else []
    report = {
        "status": "success",
        "skill": "surveillance-matrix-edit",
        "input_type": media_type,
        "output_mp4": str(final_mp4),
        "qa_keyframes": str(qa_path) if (not args.no_qa and qa_path.is_file()) else None,
        "cover": str(cover_path) if (not args.no_qa and cover_path.is_file()) else None,
        "width": out_w,
        "height": out_h,
        "fps": round(out_fps, 3),
        "frames": frames_written,
        "duration_sec": round(actual_dur, 3),
        "pace": timeline.pace,
        "camera_motion": enable_cam_motion,
        "lyrics_mode": lyrics_mode,
        "audio_mode": resolved_audio,
        "render_sec": round(elapsed, 2),
        "vision_engines": {
            "nanodet": bool(analyzer.nanodet and analyzer.nanodet.available),
            "nanodet_backend": analyzer.nanodet.runner.backend if (analyzer.nanodet and analyzer.nanodet.available) else None,
            "pphumanseg": bool(analyzer.human_seg and analyzer.human_seg.available),
            "u2netp": bool(analyzer.u2net and analyzer.u2net.available),
            "depth_anything_v2": bool(analyzer.depth_est and analyzer.depth_est.available),
            "depth_backend": analyzer.depth_est.runner.backend if (analyzer.depth_est and analyzer.depth_est.available and analyzer.depth_est.runner) else None,
            "targets_tracked": len(sample_targets),
            "real_detections": sum(1 for t in sample_targets if t.kind == "real"),
            "hero_count": sum(1 for t in sample_targets if t.is_hero),
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
