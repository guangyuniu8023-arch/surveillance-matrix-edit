# surveillance-matrix-edit

将抖音爆款**「当我生活在无人在意我的一座城 / REPROGRAM 监控矩阵视觉剪辑」**（参考视频 `7709127084643224847`）的 11 重 TouchDesigner 赛博监控视觉特效，**纯用本地代码（零生图模型、零生视频模型）**应用到任意用户上传的**图片或视频**上，离线直出高清 H.264 MP4 的 Agent Skill。

## 效果特点
- **105.26 BPM 精准踩点编舞 + 3 档节奏预设 (`--pace`)**：默认 `groove` 档严格锁死原声鼓点（16 拍 / 9.12s 循环，每段视觉保持 0.57s–1.14s，CRT 追踪框按半拍错峰切换、ASCII 与星座按节拍呼吸，去除刺眼 1 帧频闪）；另支持 `chill`（更舒缓零黑场）与 `original`（原片 240 帧高频闪切）。
- **完整 11 重视觉模式**：包含纯白主体定格、透视地砖切块展开、红/绿/青 CRT 垂直扫描线与 X 光反相追踪框、全场景绿码 ASCII 矩阵、炭黑水墨光流/多回波残影、纯白重力悬链线二进制拓扑网、Depth Anything V2 景深迷雾与彩色切片卡片连线、黑白 ASCII 故障闪切、纯白卡片拼贴、霓虹绿 Delaunay 星座点线网与透视菱形坍缩。
- **图片 & 视频双输入自适应**：
  - **图片输入（默认 ~20.4s + 动态运镜转场）**：自动校正 EXIF 旋转，默认开启深度双峰抠像 + 多尺度监控焦点分解 + 动态运镜转场（透视拉远、2.5D 景深视差、副歌特写切镜、卡片瀑布弹出、RGB 色散冲击与扫描线撕裂转场），让单张静图也能动感跑满完整 20.4s 原声与同步歌词。
  - **视频输入（不足 20s 按原时长 / 超 20s 自动裁切至 ~20.4s）**：自动校正视频旋转、支持静态镜头背景差分 + NanoDet 跨帧目标追踪 + Farneback 光流炭黑残影。
- **零 GenAI、全本地 CPU 极速渲染、极简容器依赖**：无需调用任何云端生图/生视频 API；随包内置的 **NanoDet-Plus + PP-HumanSeg V2 + U2NetP + FP16 量化版 Depth Anything V2 Small** 四个 ONNX 模型均支持 **OpenCV `cv2.dnn` 原生直推**，即使端内/云端容器**未安装 `onnxruntime` 和 `scipy`**、无 GPU 且无外网，仅凭 `numpy + opencv-python-headless + pillow + ffmpeg` 即可满血复刻全部 11 重视觉特效与真实单目景深。

## 目录结构
- [`SKILL.md`](./SKILL.md) — Agent 完整执行说明与参数规范
- [`scripts/render.py`](./scripts/render.py) — 主 CLI 渲染、音画封装与 9 宫格质检脚本
- [`scripts/vision.py`](./scripts/vision.py) — 本地视觉分析（NanoDet + PP-HumanSeg V2 + U2NetP + FP16 Depth Anything V2 Small + `cv2.dnn`/`onnxruntime` 双引擎 + 多目标追踪）
- [`scripts/effects.py`](./scripts/effects.py) — 11 重纯代码程序化特效渲染引擎
- [`assets/choreography.json`](./assets/choreography.json) — 240 帧节拍视觉模式编排表
- [`assets/reference.m4a`](./assets/reference.m4a) — 20.43 秒无损提取 AAC 原版配乐
- [`assets/reference_lyrics.json`](./assets/reference_lyrics.json) — 16 句原片逐帧同步中英双语歌词时间轴（支持 `--lyrics auto|reference|off`）
- [`assets/nanodet.onnx`](./assets/nanodet.onnx)、[`assets/pphumanseg.onnx`](./assets/pphumanseg.onnx)、[`assets/u2netp.onnx`](./assets/u2netp.onnx) & `assets/depth-anything-v2-small.onnx.part0~4` — Apache-2.0 轻量本地视觉与 FP16 量化单目景深模型（单文件 ≤ 10 MB，运行时纯内存拼装并校验 SHA-256，全部支持 OpenCV `cv2.dnn` 零 `onnxruntime` 直推）
- [`requirements.txt`](./requirements.txt) — Python 依赖

## 快速运行
```bash
pip install -r requirements.txt

# 1. 照片一键复刻抖音原片同款（9:16 + 20.43s 原版配乐）
python scripts/render.py --input photo.jpg --out out/matrix_photo --aspect 9:16

# 2. 单轮 8 秒高能循环
python scripts/render.py --input portrait.jpg --out out/matrix_8s --aspect 9:16 --duration 8.0

# 3. 叠加到用户视频（自动追踪目标与光流残影，保留原声并混音）
python scripts/render.py --input clip.mp4 --out out/matrix_video --fps 30 --audio mix --bgm-volume 0.8
```
输出 `output.mp4`（H.264 `yuv420p` + AAC）、`qa_keyframes.jpg`（9 大核心视觉模式质检接触表）与 `cover.png`。
