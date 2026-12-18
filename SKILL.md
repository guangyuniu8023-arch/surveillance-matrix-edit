---
name: surveillance-matrix-edit
description: 将抖音爆款「当我生活在无人在意我的一座城 / REPROGRAM 监控矩阵视觉剪辑」（源自 innervintagearts 视觉语言，参考视频 7709127084643224847）的 11 重 TouchDesigner 风格赛博监控视觉特效——纯白主体定格、透视地砖切块展开、红/绿/青 CRT 扫描线目标追踪框、绿色 ASCII 矩阵点阵、炭黑水墨动态残影、垂坠悬链线二进制拓扑网、Depth Anything V2 景深迷雾卡片连线、纯白悬链线切片拼贴、黑白高反差 ASCII 闪切、霓虹绿 Delaunay 星座点线网与菱形坍缩——纯本地代码零生图/零生视频直出高清 H.264 MP4 与 9 宫格质检图。支持任意图片或视频输入。当用户想把照片或视频做成“赛博监控框 / REPROGRAM 追踪框 / 矩阵代码闪切 / 悬链线人物卡片 / TouchDesigner 视觉 / 无人在意我的一座城同款”效果时触发本 Skill。
---

# 监控矩阵视觉剪辑 · Surveillance Matrix Edit

将源自抖音参考视频（`7709127084643224847`）的 **240 帧（8.00 秒 @ 30fps）无缝循环节拍编舞**与 **11 重赛博监控视觉模式**，纯用本地代码（**不调用任何生图模型或生视频模型**）应用到用户上传的**任意照片或视频**上，离线直出高清 H.264 MP4（含原版 20.43s AAC 配乐）与 9 宫格视觉质检图。

## 11 重内置视觉特效（严格按原片 240 帧节拍表编排）

1. **纯白主体定格 (`HERO_WHITE`)**：自动分离画面核心主体置于纯白画布中央，叠加细红/绿监控追踪框与微闪 CRT 填充。
2. **黑底荧光绿 ASCII 主体 (`HERO_GREEN_ASCII`)**：纯黑底上仅保留核心主体的等宽绿色矩阵字符轮廓闪烁。
3. **透视切块地面展开 (`TILE_EXPAND_WHITE`)**：以主体脚下为中心，按透视石板网格逐块切开并露出周围目标，站立人物自然浮出于纯白天空之上并弹出闪烁红/绿/青 CRT 扫描线追踪框。
4. **全场景绿码矩阵 (`FULL_GREEN_MATRIX`)**：全画幅高速矢量化等宽绿色 ASCII 矩阵字符场，保留深色人物剪影空洞与荧光辉光。
5. **纯黑独立绿码人物 (`SUBJECTS_GREEN_ASCII`)**：屏蔽背景，仅令所有检测到的前景目标在纯黑中以荧光绿 ASCII 闪烁。
6. **炭黑水墨动态残影 (`INK_SMEAR_BW`)**：纯白画纸上的极高反差炭黑主体剪影（保留白色高光镂空）叠加光流/多回波竖纹炭笔动态涂抹拖尾。
7. **纯白悬链线二进制拓扑网 (`NETWORK_WEB_WHITE` & `CONTOUR_WEB_WHITE`)**：纯白底上用自然重力下垂的二次贝塞尔悬链线连接所有追踪节点，配光泽黑点、跳动二进制遥测码与斑驳墨迹轮廓。
8. **景深迷雾与彩色切片卡片 (`DEPTH_SILHOUETTE` → `DEPTH_CARDS_WIRES`)**：本地 ONNX 单目景深图（远景纯黑→近景银灰迷雾），叠入所有目标的全彩黑框实景卡片、`REPROGRAM` 故障标签与半透明白色垂坠连线。
9. **高潮全场景 CRT 扫描线追踪框 (`FULL_SCENE_RGB_BOXES`) + 黑白 ASCII 闪切 (`BW_ASCII_GLITCH`)**：实景画面上密集高频切换红/绿垂直荧光栅 CRT 扫描框、青色 X 光反相框与故障标签，穿插单帧黑白 ASCII 故障闪切。
10. **纯白悬链线切片拼贴 (`WHITE_CARDS_WIRES`) + 暗夜幽灵轮廓 (`HERO_GHOST_DARK`)**：纯白画布上的全彩黑框监控卡片拼贴与灰色垂坠连线，过渡至纯黑背景中微弱呼吸的主体幽灵边线。
11. **霓虹绿 Delaunay 星座点线网 (`GREEN_CONSTELLATION` → `GREEN_CONSTELLATION_MATRIX`) + 菱形坍缩 (`GREEN_DIAMOND_COLLAPSE`)**：在每个目标内部提取结构特征点并做 Delaunay 三角剖分，叠加双层荧光绿辉光节点与微型遥测码，最后透视菱形迅速向主体中心坍缩归黑，无缝回环至第 0 帧。

## 工作流

1. **确认素材与意图**：需要用户提供至少 1 张照片（JPG/PNG/WebP/BMP/TIFF）或 1 段视频（MP4/MOV/MKV/WebM/AVI/GIF）。若用户未提供素材，请先让用户上传图片或视频。
2. **先看画面，按素材类型微调参数**：
   - **街拍 / 人群 / 城市视频或照片（与原片最贴近）**：直接默认参数即可，内置 NanoDet-Plus（80 类目标检测）+ 静态镜头时域背景差分会自动锁定画面中所有行人/车辆/目标；也可按需调整 `--density 1.2`。
   - **单人写真 / 情侣 / 萌宠照片或视频**：人像自动启用随包 **PP-HumanSeg V2** 实时人物分割（6.6ms 精抠黑发、深色皮衣与眼睛细节，无需景深大模型也不丢脸或黑衣），萌宠与静物自动切换 **U2NetP** 显著性抠像，并将超大主体框智能拆分为多尺度监控焦点卡片；图片输入默认自动开启 **`--camera-motion auto`** 动态运镜与踩点转场（透视拉远、2.5D 景深视差摇摆、副歌双拍推近特写切镜、卡片瀑布弹出、RGB 色散冲击与扫描线撕裂转场，且第 1/2 轮自动变换机位视角），让单张静态照片拥有多机位 MV 般的动态层次。
   - **纯风景 / 建筑夜景照**：自动避开边缘误检，围绕中心视觉地标构建完整 11 重视觉特效。
   - **自定义标签与歌词字幕**：默认标签为 `REPROGRAM`（自动产生原片同款字符错位故障感），可用 `--tag-text "SYSTEM"` 自定义；使用原版配乐时**默认自动叠入原视频逐帧同步的中英斜体双语歌词**（`assets/reference_lyrics.json`，16 句完整原词，如不需要可传 `--lyrics off` 关闭，或用 `--subtitle-text` / `--subtitle-zh` / `--subtitle-file` 替换为自定义字幕）。
3. **选择声音与时长**：
   - **图片输入**：默认输出完整原声时长 **~20.4 秒**（`assets/reference.m4a` + 同步 16 句原片双语歌词）；若只需短版预览，可显式传 `--duration 9.12`。
   - **视频输入**：默认时长规则为 **`min(原视频时长, ~20.4s)`**——原视频**不足 20s** 时严格以用户原视频长度为准（不强行循环拉长，原声自动平滑淡出）；原视频**超过 20s** 时默认自动裁切至 **~20.4s** 贴合原版配乐。如需保留用户视频原声传 `--audio original`；混音传 `--audio mix --bgm-volume 0.75`；静音传 `--audio mute`。
4. **单命令本地离线渲染（跨平台 Windows / Linux / macOS 通用）**：
   本 Skill 随包自带 4 个 Apache-2.0 轻量视觉模型（NanoDet-Plus 目标检测 + PP-HumanSeg V2 人像精抠 + U2NetP 通用前景分割 + **FP16 量化版 Depth Anything V2 Small 单目景深**）、编舞表、原声配乐与同步歌词（约 62 MB，单文件均 ≤ 10 MB 以兼容所有平台快速同步）。**全部 4 个 ONNX 模型均支持 OpenCV `cv2.dnn` 原生直接推理，即使端内/容器环境未安装 `onnxruntime`、未安装 `scipy` 且无 GPU / 无外网，也只需 `numpy + opencv-python-headless + pillow + ffmpeg` 即可全效果满血离线出片**（真正的 3D 景深迷雾 + 2.5D 视差 + 人像/萌宠精抠一步到位）。
   （在当前本地 Windows 开发工作区也可用 `.\.venv-3d\Scripts\python.exe` 运行。）

```text
python3 .agents/skills/surveillance-matrix-edit/scripts/render.py --input "<用户图片或视频路径>" --out "<输出目录或.mp4路径>"
```

常用参数示例：

```text
# 1. 照片一键复刻抖音原片同款（9:16 竖屏 + 20.43s 完整原版配乐与 11 重视觉循环）
python .agents/skills/surveillance-matrix-edit/scripts/render.py --input "street.jpg" --out "out/matrix_photo" --aspect 9:16

# 2. 单轮 8 秒高能预览（适合快速出片或单人写真）
python .agents/skills/surveillance-matrix-edit/scripts/render.py --input "portrait.jpg" --out "out/matrix_8s" --aspect 9:16 --duration 8.0

# 3. 上传任意视频做同款视觉特效（自动光流残影 + 跨帧目标追踪 + 混音）
python .agents/skills/surveillance-matrix-edit/scripts/render.py --input "walk_clip.mp4" --out "out/matrix_video" --fps 30 --audio mix --bgm-volume 0.8

# 4. 切换节奏预设（chill 更舒缓无黑场 / original 原片高频闪切）与自定义标签字幕
python .agents/skills/surveillance-matrix-edit/scripts/render.py --input "photo.jpg" --out "out/matrix_chill" --pace chill --tag-text "SIGNAL" --subtitle-text "day after day." --subtitle-zh "日复一日"
```

## 完整参数说明

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--input`, `-i` | 必填 | 用户上传的图片或视频路径（自动识别类型、自动校正 EXIF 与视频旋转） |
| `--out`, `-o` | 必填 | 输出目录（生成 `output.mp4`、`qa_keyframes.jpg`、`cover.png`）或直接指定 `.mp4` 文件路径 |
| `--aspect` | `original` | 画幅裁剪：`original`（保持原比例）、`9:16`、`3:4`、`1:1`、`16:9` |
| `--max-size` | `1920` | 长边上限像素（`0` 表示保持原始分辨率） |
| `--duration` | 自动 | 输出时长（秒）；默认图片输出完整原声 `~20.4s`；视频不足 `20.4s` 时按原视频时长输出，超过 `20.4s` 时默认裁切至 `~20.4s`（手动传值可覆盖） |
| `--fps` | 自动 | 输出帧率；图片默认 `30`，视频默认保持原视频帧率（建议 30fps 兼顾速度与原片质感） |
| `--pace` | `groove` | 节奏与动效频率预设：`groove`（默认，精准踩点原声 105.26 BPM 鼓点，16 拍/9.12s 舒展切换，框体半拍错峰切换、无刺眼 1 帧高频频闪）、`chill`（更舒缓的 24 拍画廊节奏，零黑场频闪，框体整拍切换）、`original`（1:1 复刻原片 240 帧极速高频闪切） |
| `--camera-motion` | `auto` | 动态运镜与踩点转场（推拉摇移 + 2.5D 景深视差 + 副歌特写切镜 + 卡片瀑布弹出 + RGB 色散/扫描撕裂转场）：`auto`（默认图片开启、视频关闭）、`on`、`off` |
| `--speed` | `1.0` | 编舞节奏倍速 |
| `--offset` | `0.0` | 编舞起始偏移秒数 |
| `--density` | `1.0` | 监控追踪框与拓扑节点密度倍率（`0.4~2.0`） |
| `--tag-text` | `REPROGRAM` | 追踪框顶部黑底故障标签基础文本 |
| `--intensity` | `full` | 闪切强度：`full`（100% 复刻原片黑场高频闪切）或 `soft`（更柔和的暗场过渡） |
| `--detector` | `auto` | 视觉检测引擎：`auto`（内置 NanoDet + PP-HumanSeg V2 + U2NetP + FP16 Depth Anything V2 Small，优先 `onnxruntime`、无 `onnxruntime` 时自动无缝使用 OpenCV `cv2.dnn` 推理）或 `cv`（纯传统 OpenCV 算法） |
| `--hero-box` | 空 | 可选手动锁定核心主体归一化坐标 `x1,y1,x2,y2`（如 `0.38,0.32,0.62,0.72`） |
| `--audio` | `reference` | 音频模式：`reference`（原版 BGM）、`original`（原视频声音）、`mix`（混音）、`mute`（静音） |
| `--soundtrack` | 空 | 自定义外部音频或视频作为配乐 |
| `--bgm-volume` | `1.0` | 配乐音量倍率 |
| `--lyrics` | `auto` | 原片同步中英双语歌词：`auto`（默认，使用原版配乐时自动开启）、`reference`（强制开启）、`off`（关闭歌词保持纯净画面） |
| `--subtitle-text` | 空 | 可选自定义主字幕行（覆盖 `--lyrics`） |
| `--subtitle-zh` | 空 | 可选自定义第二行中文字幕（覆盖 `--lyrics`） |
| `--subtitle-file` | 空 | 可选自定义时间轴字幕文件（`.srt` 或 `.json`，覆盖 `--lyrics`） |
| `--allow-depth-download` | 关 | 本地未缓存 Depth Anything V2 Small ONNX 时允许单次自动下载（离线默认回退至纯 OpenCV 景深估算） |
| `--crf` | `18` | H.264 编码质量参数 |
| `--no-qa` | 关 | 跳过生成 `qa_keyframes.jpg` 与 `cover.png` |

## 交付前质检

渲染完成后检查输出目录内的 `qa_keyframes.jpg`（9 宫格覆盖 9 大核心视觉模式）：
- **格 1 (`HERO_WHITE`)**：确认核心主体抠像完整自然（无面部/肢体缺失，无边缘小杂块误选为主体）。若照片中有多人且需指定特定人物，可通过 `--hero-box` 精确锁定。
- **格 2 (`TILE_EXPAND`) & 格 8 (`CRT_BOXES`)**：确认透视切块边界锐利、红/绿/青 CRT 垂直扫描线框清晰分布且未用单个巨框遮死整个人像。
- **格 3 (`GREEN_MATRIX`) & 格 9 (`CONSTELLATION`)**：确认绿色 ASCII 矩阵层次清晰、Delaunay 星座节点发光锐利、无全黑或过曝。
- **格 4 (`INK_SMEAR`) & 格 5 (`CATENARY_WEB`)**：确认炭黑水墨拖尾边缘有机自然无硬矩形方框，悬链线与二进制码排布清爽。
- **格 6 (`DEPTH_CARDS`) & 格 7 (`WHITE_CARDS`)**：确认景深层由远及近过渡平滑，彩色黑框卡片与垂坠连线层次分明。
- 交付最终 `output.mp4` 成片。

## 随包资源

- `assets/choreography.json`：从抖音参考视频 `7709127084643224847` 逐帧解析的 240 帧（8.00s @ 30fps）节拍模式表。
- `assets/reference.m4a`：从同一参考视频无损流复制提取的 20.43 秒 AAC 原声配乐。
- `assets/reference_lyrics.json`：从参考视频逐帧精确提取的 16 句原版中英双语同步歌词时间轴（0.40s–20.43s）。
- `assets/nanodet.onnx`（Apache-2.0，3.8 MB）：OpenCV Model Zoo NanoDet-Plus 80 类轻量目标检测模型（`onnxruntime` / `cv2.dnn` 双引擎原生推理）。
- `assets/pphumanseg.onnx`（Apache-2.0，6.1 MB）：OpenCV Model Zoo PP-HumanSeg V2 轻量人像分割模型（专门解决暗场夜景人像不丢黑衣/黑发/五官的问题，`onnxruntime` / `cv2.dnn` 双引擎原生推理）。
- `assets/u2netp.onnx`（Apache-2.0，4.5 MB）：轻量显著性前景分割模型（萌宠/静物/多目标通用抠像，`onnxruntime` / `cv2.dnn` 双引擎原生推理）。
- `assets/depth-anything-v2-small.onnx.part0~4`（Apache-2.0，共 47.2 MB FP16 量化版，按 10 MB 分片存储、运行时纯内存零写入拼装并校验 SHA-256）：单目景深估计模型（`onnxruntime` / `cv2.dnn` 双引擎原生推理，单张静图仅 ~190ms，为街拍建筑、人像与 2.5D 运镜提供真实单目深度图）。
