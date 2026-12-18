# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**PatchWork** — a PySide6 + QFluentWidgets desktop GUI that bundles PV defect-detection utilities into one tool. Target: developer + colleagues. Distributed as a single `.exe` via PyInstaller. UI strings and code comments are in Chinese.

## Tech Stack

- **Python >= 3.10** (conda env `patchwork`)
- **GUI**: PySide6 + QFluentWidgets (`PySide6-Fluent-Widgets`), FluentWindow navigation, light/dark theme toggle
- **ML**: ultralytics (YOLO/YOLOE/SAM) + supervision; also SAHI (`sahi`) for sliced inference; ICAFusion (external YOLOv5 TransFusion repo)
- **Text encoding**: mobileclip (auto-installed by ultralytics for YOLOE)
- **Video**: opencv-python (video extract, video tracking)
- **SSH**: paramiko (GPU monitor)
- **Packaging**: PyInstaller
- **Logging**: stdlib `logging` + Qt signal bridge (WARNING+ → popup) + `faulthandler` (segfault trace)

## Commands

```bash
conda activate patchwork
pip install -e .
python main.py
```

No automated tests. Verify changes by running `python main.py` and exercising the panel.

## Architecture

```
main.py                     # entry: QApplication, logging, crash handler, theme, MainWindow
app/
├── main_window.py          # FluentWindow: wraps each panel in ScrollArea, nav + theme toggle
├── adapters/               # unified inference interface for benchmark
│   ├── base.py             # InferenceAdapter ABC
│   ├── normal_adapter.py   # wraps InferenceEngine
│   ├── sahi_adapter.py     # wraps SahiInferenceService
│   └── tracking_adapter.py # wraps YOLO model.track()
├── widgets/                # one QWidget panel per feature; mutually independent
│   ├── home_panel.py       # home page: banner + module cards
│   ├── image_viewer.py     # QGraphicsView: zoom, pan, overlays, click signal, pick/pan modes
│   ├── thumbnail_list.py   # horizontal lazy-loading thumbnail strip (background thread)
│   ├── image_browser.py    # composable: ThumbnailList + ImageViewer + nav buttons
│   ├── path_browser.py     # reusable: label + LineEdit + browse btn + clear btn (file/save/dir)
│   ├── dataset_split.py    # F1: pairing check + train/val/test split (copy/move)
│   ├── model_infer.py      # F2: model load + click-to-infer + conf/iou controls
│   ├── label_preview.py    # F4: YOLO/COCO 预览 + 编辑 + 语义分割掩码预览 + 类别筛选/名称模糊搜索
│   ├── export_onnx.py      # F5: .pt → ONNX, imgsz/simplify/dynamic options
│   ├── gpu_monitor.py      # F6: remote GPU (nvidia-smi / gpustat / HTTP)
│   ├── xanylabeling.py     # F7: subprocess launch X-AnyLabeling
│   ├── video_extract.py    # F8: 视频抽帧（单文件 / 批量目录，批量按视频名建子文件夹）
│   ├── sahi_infer.py       # SAHI sliced inference panel
│   ├── benchmark.py        # multi-adapter evaluation + comparison table
│   ├── open_vocab_detect.py# YOLOE open-vocabulary: text prompts + zero-shot detect
│   ├── ndjson_convert.py   # NDJSON → YOLO format dataset conversion
│   ├── commons_collect.py  # Wikimedia Commons 图片采集: 关键词/分类/正则可配, 缓存续跑 + 下载
│   ├── image_synthesis.py  # SAM background removal + compositing (white/black-hot, blend)
│   ├── framediff_dataset.py# Frame Dynamics: 3-channel frame-diff dataset generation
│   ├── json_manager.py     # JSON annotation manager (interval delete / empty generate)
│   ├── presentation.py     # PPT 汇报: calls workspace make_slides.py (validate/inspect/build)
│   ├── pseudo_thermal.py   # pseudo-thermal IR style transfer (cosine transform)
│   ├── irvis_annotator.py  # IR-VIS control-point annotation (click-to-pair)
│   ├── icafusion_infer.py  # ICAFusion dual-stream VIS+IR inference panel
│   ├── sensenova_synth.py  # AI 目标合成: SenseNova U1.5 云端红框编辑 (draw box → API → save/export)
│   ├── sensenova_batch.py  # 批量目标合成: X-AnyLabeling 标注驱动 (读 JSON → 批量调 API → 导出)
│   ├── tif_clip.py         # TIF 裁剪: 正射影像上点顶点圈地块 → 裁出 <名称>.tif + .geojson
│   └── tts_preview.py      # TTS 试听: 扫描 tts-models -> 选音色/语种/语速 -> 后台合成 + 历史播放
├── services/               # pure logic, no Qt imports; safe from Worker threads
│   ├── splitter.py         # find_pairs() + split_dataset()
│   ├── inference.py        # InferenceEngine: detect + seg, conf/iou params
│   ├── open_vocab.py       # OpenVocabEngine: YOLOE + text prompt encoding
│   ├── label_reader.py     # parse_yolo_label(), CLASS_COLORS, get_color()
│   ├── label_editor.py     # LabelDocument: YOLO/COCO 读取、编辑状态、原子回写 (.bak 备份)
│   ├── mask_dataset.py     # 语义分割掩码(PNG 像素=类别 id): 类别名/配对/着色叠加/类别扫描
│   ├── exporter.py         # ONNXExporter wrapping model.export()
│   ├── gpu_client.py       # fetch_via_nvidia_smi / fetch_via_gpustat / fetch_via_http
│   ├── xanylabeling.py     # subprocess.Popen wrapper
│   ├── video_extractor.py  # cv2 frame extraction: extract_frames / extract_frames_batch / list_videos
│   ├── sahi_inference.py   # SahiInferenceService (AutoDetectionModel)
│   ├── benchmark.py        # BenchmarkRunner: iterate adapters × images → per-class metrics
│   ├── ndjson_converter.py # asyncio wrapper: convert_ndjson_to_yolo()
│   ├── metrics.py          # hand-written IoU matching per class → P/R/F1/AP50
│   ├── synthesis.py        # BackgroundRemover (SAM) + ImageCompositor (alpha/poisson/histogram)
│   ├── framediff.py        # build_frame_dynamics() + generate_framediff_dataset()
│   ├── json_manager.py     # scan/delete/generate X-AnyLabeling JSON by filename interval
│   ├── presentation.py     # PresentationService: subprocess make_slides.py wrapper
│   ├── pseudo_thermal.py   # PseudoThermalAug: cosine-transform RGB → pseudo-thermal
│   ├── irvis_annotator.py  # scan_pairs() + IRVISState + npz save/load
│   ├── icafusion_inference.py # ICAFusionEngine: YOLOv5 TransFusion dual-stream infer
│   ├── sensenova.py         # SenseNovaClient: 云端图片编辑 (resolve_key/draw_boxes/build_prompt/nearest_valid_size/edit_image; edit_image 支持 references 多图参考 + build_prompt 序数引用)
│   ├── sensenova_export.py  # export_yolo() / export_xanylabeling() (4 角点, 版本可配)
│   ├── sensenova_import.py  # parse_xanylabeling_json()(4角/2角兼容) / scan_batch_pairs() / collect_labels()
│   ├── sensenova_batch.py   # run_batch(): 批量循环调 edit_image (生成标签过滤/断点/限速/取消/进度)
│   ├── tif_clip.py          # probe_raster/read_preview/clip_polygons; rasterio 优先, gdalwarp 兜底
│   ├── tts.py               # scan_tts_models / SherpaTtsEngine / OnnxMatchaTtsEngine / synthesize_to_wav
│   ├── commons_collector.py # CommonsCollector: 分类递归/CirrusSearch 检索/多 Provider 汇总/下载/按内容去重 (无 Qt, 可取消)
│   ├── image_providers.py   # Openverse / Flickr 元数据来源 Provider (统一行结构, 限速/重试/缓存)
│   ├── commons_ai_config.py # Commons AI 提示词模板 + 约定 JSON 配置解析
│   └── tts_tokenizer/       # 自建中/英/粤文本前端 (jieba + pypinyin + ToJyutping, 与 mywork 训练同源)
└── utils/
    ├── worker.py           # Worker(QThread): override do_work(), signals finished/error/progress
    ├── disk.py             # 磁盘写入保护: check_disk_space / DiskGuard / atomic_write_*
    ├── logger.py           # logging setup + QtLogHandler (WARNING+ → popup)
    ├── message.py          # MessageBox wrappers: info/warning/error/confirm
    ├── config.py           # QSettings("PatchWork","PatchWork") get/set/remove for str/int/float/bool
    └── crash_handler.py    # sys.excepthook + Qt message handler + faulthandler → log files
```

## Key Patterns

- **Async via Worker.** Subclass `Worker`, put work in `do_work()`, connect `finished`/`error`/`progress` before `.start()`. Store on `self._worker` so it isn't GC'd. Use `progress_callback` parameter on services.
- **磁盘保护（所有写入流程必须遵守）.** `app/utils/disk.py` 提供 `check_disk_space(path, required_bytes=0, action=...)`、`DiskGuard(path, action=...)`（循环写入时每秒复检）、`atomic_write_text/bytes`。默认保留 256 MB 安全余量，空间不足抛 `DiskSpaceError`；`Worker.run` 会对其直接 emit 可读消息（不带 traceback）。新写任何落盘代码前先估算字节数并调用检查；批量循环用 `DiskGuard.check()`（每个文件循环顶部调用，异常分支里用 `guard.check(force=True)` 识别写满并中止）；GUI 线程直接写盘的地方要捕获 `DiskSpaceError` 弹 `error()`。文本/JSON/标签写盘优先 `atomic_write_text`，图片写入要检查 `cv2.imwrite` 返回值。
- **Annotation dict contract.**
  ```python
  {"type": "bbox",    "rect": QRectF, "class_id": int, "color": QColor, "label": str}
  {"type": "polygon", "points": [QPointF, ...], "class_id": int, "color": QColor, "label": str}
  ```
- **Colors.** `label_reader.get_color(class_id)` returns consistent per-class QColor from a 20-color list.
- **Logging as user alerts.** WARNING+ log records pop up as MessageDialogs via `QtLogHandler`. For intentional dialogs use `app.utils.message`. ⚠️ `crash_handler._qt_message_handler` 中 QtDebugMsg/QtInfoMsg 必须用 `logger.debug/info`，不能统一按 warning 记（否则 QtMultimedia 的 FFmpeg 初始化提示等信息会弹窗）。
- **Config persistence.** Every user setting saved via `app/utils/config.py` (QSettings). Restored in `_load_settings()`. Never persist SSH passwords.
- **Panels.** Each is a self-contained QWidget with unique `setObjectName()`. Registered in `MainWindow._register_navigation()` via `addSubInterface(self._placeholder[name], FIF.XXX, "标题", position=...)`. All panels are wrapped in a `ScrollArea` in `__init__` before registration — content overflows scroll instead of growing the main window.
- **Navigation position.** Home stays `NavigationItemPosition.TOP` (fixed, non-scrollable). All feature modules use `NavigationItemPosition.SCROLL` (scrollable). Theme toggle uses `BOTTOM`. TOP/BOTTOM items are NOT inside the scroll area — only SCROLL items are. Each module should have a unique `FIF.*` icon.
- **QLabel / QPushButton / QListWidget** can stay native — Fluent theme engine auto-styles them. Only use qfluentwidgets-specific controls (`CardWidget`, `BodyLabel`, `CheckBox`, `RadioButton`, `ComboBox`, `Slider`, `SpinBox`, `DoubleSpinBox`, `ScrollArea`, `FluentWindow`) when you need Fluent behavior.
- **ImageBrowser** (`thumbnail_list.py` + `image_browser.py`) is the shared component for image list + viewer + prev/next buttons. Use it in any panel that browses images.
- **PathBrowser** (`path_browser.py`) is the reusable file/directory selector. Use `PathBrowser(label="…", mode="file"|"save"|"dir", file_filter="…", config_key="…")` instead of manually wiring LineEdit + PushButton + QFileDialog. `mode="save"` uses `getSaveFileName` (allows non-existent filenames). A `×` clear button appears when a path is set — it clears the field and removes the QSettings key via `clear()`. Connect `path_changed` signal for side effects. Access via `.path` property. Set programmatically via `.path = "…"` (no signal emitted).
- **QThread 引用不能在运行中覆盖。** 换 worker 前必须先 `terminate()` + `wait()`，否则仍在跑的 `QThread` 被 GC 回收会让进程**硬崩溃**（无 Python 异常、无 traceback）。`tif_clip` 的「载入中途改选文件」就踩过：大图预览要几秒，用户等不及换一张图必现。所有换 worker 的地方照 `model_infer.py` 的写法加守卫。
- **QPixmap 只能在 GUI 线程使用。** 后台线程读图/缩略图一律用 `QImage`/`QImageReader`，回主线程再 `QPixmap.fromImage()`。`ThumbnailList._ThumbLoader` 曾在 worker 里直接 `QPixmap(...)`，在缩放后切换图片时触发 `Windows fatal exception: access violation`（见 `logs/crash_dump.log`）。同时：运行中的 loader 必须保活到 `finished`（`_retired_loaders`），列表版本用 `generation` 丢弃旧批次，退出时在 `aboutToQuit` 里 cancel + wait，不能只 `quit()`。
- **其他 Worker 线程也要检查。** `BenchmarkRunner` 曾用 `QPixmap` 读图片尺寸，已改为 `QImageReader`。新写后台任务时先确认没有 `QPixmap`/`QWidget` 调用。
- **GeoTIFF 裁剪要用 rasterio，不要用 Pillow。** Pillow `crop()` 后重存 TIFF **不更新 `ModelTiepoint`**，输出图的地理配准仍是原图原点 —— 下游会当成「还在原地」，比报错更危险。rasterio 也不做重投影（`rasterio.mask` 直接按栅格 CRS 解释多边形），而手工画的 GeoJSON 常无 `crs` 成员、走 GDAL 会被默认当成 WGS84 而报 `PROJ: tmerc: Invalid latitude`。若必须走 `gdalwarp`，务必显式加 `-cutline_srs EPSG:xxxx`。详见 `app/services/tif_clip.py` 文件头。
- **ImageViewer interaction modes.** `set_interaction_mode("pan"|"pick"|"draw"|"edit")` — `"pan"` (default): left-drag pans, wheel zooms. `"pick"`: left-click emits `clicked(QPointF)` with scene coords, middle-drag pans, wheel zooms; left-double-click emits `doubleClicked(QPointF)`. `"edit"` 需配合 `set_edit_enabled(True)` + `set_editable_annotations(list)`, 支持选中/拖动/8 向缩放/空白拖拽新建；`annotation_selected(int)` / `annotation_modified(int)` / `annotation_delete_requested(int)` 信号，`append_editable_annotation()` 追加、`update_annotation_style()` 改色/标签。可编辑项在松开鼠标时才把几何写回 annotation dict。Use `add_text(pos, text, color, size)` for plain-text labels, `add_bbox`/`add_polygon` for shapes, `clear_overlays()` to reset. ⚠️ Qt 的双击会先发一次 press（已 emit `clicked`）再发 `mouseDoubleClickEvent`，所以调用方会依次收到 `clicked(末点)` → `doubleClicked(同一点)` —— 正好是「落最后一个顶点 + 闭合」（`tif_clip` 靠这个做多边形闭合）。
- **Label 编辑回写.** `label_editor.LabelDocument` 持有当前图片标注（像素坐标）。`YoloDocument.save()` 写归一化 txt（box 用 4 值、分割用 6+ 偶数个值）；`CocoDocument.save()` 只重建当前 `image_id` 的 annotations，保留其他图片条目和未知字段，新标注自动分配 id。覆盖前自动写 `<文件>.bak`，再用临时文件原子替换。YOLO 类别名自动读标签目录的 `classes.txt`（行号=id），否则从已出现 id 生成 `class_N`。
- **Label 筛选 / 搜索.** 类别筛选会把缩略图列表过滤为「包含该类别的图片」，并在查看器里只渲染该类别的框；被隐藏的标注仍在 `doc.annotations` 中，保存不会丢失。面板用 `_visible_indices`（视图下标 → 文档下标）做映射，删除/改类/选中都经映射，不能直接用 viewer 下标操作 doc。筛选时新框固定使用筛选类别；选中框改类别后会立即从当前筛选隐藏，类别下拉框随后恢复为筛选类别。YOLO 的每图类别映射在首次按类别筛选时才扫描标签文件（有 `classes.txt` 时连类别列表都不需要扫描），避免大目录加载卡顿。名称搜索为 250ms 防抖，按空格分词，每个词做子串或子序列匹配（大小写不敏感）。`ImageBrowser.update_image_list()` 只换缩略图列表、不重载大图也不发 `image_selected`，用于筛选时保留当前图片缩放和未保存修改。`Delete`/`Backspace` 不要用面板级 QShortcut（会抢走搜索框输入），由 `ImageBrowser.keyPressEvent` 转发给 viewer。
- **YOLOE / OpenVocabEngine.** For open-vocabulary detection, use `OpenVocabEngine` (`open_vocab.py`). Flow: `load_model("yoloe-26n-seg.pt")` → `set_prompts(["person", "excavator"])` → `infer("img.jpg")`. `set_prompts()` calls `model.get_text_pe(names)` + `model.set_classes(names, tpe)` to encode text into detection head embeddings. Use non-pf model variants (e.g. `yoloe-26n-seg.pt`, not `-pf`). Text model `mobileclip2:b` auto-downloads on first use.
- **NDJSON conversion.** `ndjson_converter.py` wraps ultralytics `convert_ndjson_to_yolo()` with `asyncio.run()`. Panel uses Worker pattern for async conversion in background thread.
- **TTS 试听.** `tts.py` 扫描 `tts-models` 下的 `voice.json` 音色目录（默认 `I:\work\project\mywork\tts-models`）。`backend=onnx` 或粤语专用模型（`languages==["yue"]`）走 `OnnxMatchaTtsEngine`（onnxruntime + `tts_tokenizer`，按 `lang=zh/yue` 选拼音/粤拼）；其余走 `SherpaTtsEngine`（sherpa-onnx 官方 lexicon + rule_fsts，`matcha_zh_en` 必须用这个后端）。Matcha 模型 ONNX 图内含 `RandomNormalLike`，每次推理噪声不同；sherpa-onnx 不提供 seed 接口。⚠️ 不能把 `noise_scale` 设为 0 来固定结果：0 噪声是分布外输入，会导致发音含糊/内容错误。正确的「固定结果」实现是 `ensure_fixed_seed_model()`：用 onnx 把 `RandomNormalLike` 替换为形状跟随源张量的确定性 N(0,1) 子图（Box-Muller + sin hash），输入输出签名不变，补丁模型缓存到 `%TEMP%/PatchWork/tts_fixed_models`（按源文件路径/大小/mtime/补丁版本哈希），噪声强度仍用 `DEFAULT_NOISE_SCALE=0.667`；自然模式直接用原模型每次随机采样。切换开关会清空已加载引擎（stable 在引擎加载时生效）。粤语文案：`male_zh_en_yue` 的「粤语」复选框可切换 `zh/yue`；`male_yue` 勾选且锁定；其余模型禁用。合成在 `TtsSynthWorker` 后台线程执行，面板缓存单个已加载引擎，切模型时清空；`aboutToQuit` 里 terminate+wait 防止 QThread 退出崩溃。播放用 `QMediaPlayer` + `QAudioOutput` 播放临时 WAV（`%TEMP%/PatchWork/tts`），历史行可重复播放/停止，右侧 ✕ 可删除单条记录（同时停播并清理 WAV）；新记录追加在列表底部并自动滚动到底部。依赖：`onnxruntime`、`sherpa-onnx`、`jieba`、`pypinyin`、`ToJyutping`（已写入 pyproject）。

## Gotchas

- **No `app/formats/`.** That package was deleted. Format logic lives in `splitter.py` / `label_reader.py`.
- **exporter.py chdir.** ultralytics `model.export()` writes to CWD; ONNXExporter temporarily `os.chdir` and restores in `finally`.
- **YOLO version mismatch.** `InferenceEngine.load_model` catches `AttributeError` (qkv/AAttn) and re-raises RuntimeError with upgrade hint.
- **Benchmark do_work must return.** The method ends with `return results` — missing this line silently returns `None`.
- **Commits use Conventional Commits** (`fix:`, `feat:`, `refactor:`, etc.).
- **Theme toggle** uses `addItem(selectable=False, onClick=...)` at NavigationItemPosition.BOTTOM.
- **GPU monitoring** supports 3 modes selected by RadioButton: nvidia-smi (SSH + CSV), gpustat (SSH + `conda run`), HTTP (Flask API).
- **YOLOE requires non-pf model.** Open-vocabulary text prompts need `yoloe-*-seg.pt` (NOT `yoloe-*-seg-pf.pt` which is prompt-free and locked to training classes). If `get_text_pe` is missing, the model doesn't support text prompts.
- **`aiohttp` needed for NDJSON.** The NDJSON converter downloads remote images via aiohttp. Dependency listed in pyproject.toml.
- **`mobileclip` auto-install.** YOLOE text encoding requires mobileclip; ultralytics auto-downloads it on first `get_text_pe()` call.
- **PathBrowser config persistence.** When `config_key` is set, PathBrowser auto-saves on browse. Use `path = saved_value` in `_load_settings()` to restore (no signal emitted, unlike browsing). Clearing a path also removes the QSettings key via `remove_str()`.
- **ThumbnailList item text color.** Theme-aware via `_update_list_style()` connected to `qconfig.themeChanged`. Dark theme → white text, light theme → black text. New list-like widgets should follow the same pattern.
- **npz Chinese path garbling.** `np.savez_compressed` / `np.load` use C-level `fopen` that garbles Chinese paths on Windows. Write/read via `io.BytesIO` (`path.write_bytes(buf.getvalue())` / `np.load(io.BytesIO(path.read_bytes()))`). Also avoid storing Chinese paths *inside* the npz with numpy `dtype=str` — it garbles too. `irvis_annotator.py` stores only frame IDs + point coords (no paths).
- **IR-VIS pairing needs exact frame-number match.** `irvis_annotator.scan_pairs()` keys by `prefix + "_" + frame_number` (e.g. `DJI_..._0001_000042`), so different videos sharing frame numbers don't collide. IR and VIS must have *identical* frame numbers — they do NOT pair sequentially. If two cameras use different frame rates (mismatched frame numbers), nothing pairs; the data must be regenerated to align frame numbers.
- **IR-VIS coordinate scaling.** Annotation points are stored in *original-image* pixel space. The panel resizes images to 720px for display, so clicks are mapped back by `orig_h / 720` before saving, and mapped back to display space when drawing overlays. Downstream tools must scale points by `orig_h / display_h` accordingly.
- **Window sizing.** `FluentWindow` sizes to the largest page's `sizeHint()`, so `resize()` before `_register_navigation()` gets overridden. Fix: `self.setMinimumSize(900, 700)` in `__init__` (overrides layout minimum) and hide the nav scrollbar via `self.navigationInterface.panel.scrollArea.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)`.
