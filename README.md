# PatchWork

基于 **PySide6 + QFluentWidgets** 的视觉检测工具集成桌面应用，覆盖图像采集、数据集整理、标注预览/编辑、模型推理与评测、图像增强与合成、TTS 试听等日常视觉工作流。所有功能为独立面板，按需懒加载，支持浅色/深色主题切换。

<p align="center">
  <img src="docs/images/home.png" width="880" alt="PatchWork 首页" />
</p>

## 展示图

### Label 标注预览 / 编辑

支持 YOLO、COCO、语义分割掩码三种格式；自动读取 `classes.txt`（含数据集根目录上级）显示中文类别名，支持标注拖动/缩放/新建/删除、类别筛选与图片名模糊搜索。

<p align="center">
  <img src="docs/images/label_preview.png" width="860" alt="Label 标注预览 / 编辑" />
</p>

### 图像采集

基于 AI 提示词生成检索配置，可从 Wikimedia Commons、Openverse（聚合多来源 CC 图库）、Flickr 批量采集图片与许可元数据，支持子分类递归、CirrusSearch 语法、断点续跑、已有图片按内容去重。

<p align="center">
  <img src="docs/images/commons_collect.png" width="860" alt="图像采集" />
</p>

### TTS 试听

扫描本地 `tts-models` 音色目录，支持中/英/粤多音色合成、语速调节、固定随机种子与历史试听记录回放。

<p align="center">
  <img src="docs/images/tts_preview.png" width="760" alt="TTS 试听" />
</p>

## 功能模块

### 图像采集

| 模块 | 说明 |
|------|------|
| 图像采集 | AI 辅助生成检索配置（输入类别 → 生成提示词 → 识别 AI JSON 自动填入）；Wikimedia Commons 分类递归 + CirrusSearch；Openverse 多来源聚合（可选来源过滤，无需 Key 即可获取 Flickr 图）；Flickr API；正则过滤与 A/B 线索分级；最小宽高过滤；断点续跑、内容 SHA-256 去重、直链/元数据 CSV 导出 |

### 数据与标注

| 模块 | 说明 |
|------|------|
| 数据集划分 | 图片/标签配对检查 + train/val/test 划分（复制/移动，带磁盘空间保护） |
| Label 预览 | YOLO / COCO / 语义分割掩码预览；标注编辑与回写（.bak 备份）；类别筛选、名称模糊搜索；自动读取中文 `classes.txt` |
| NDJSON转换 | NDJSON 格式数据集 → YOLO 格式 |
| 视频抽帧 | 单文件 / 批量目录按时间或帧间隔抽帧，支持 jpg/png、中文路径 |
| 帧差数据集 | 三通道帧差数据集生成 |
| JSON 管理 | X-AnyLabeling JSON 按文件名区间删除 / 批量生成空 JSON |
| IR-VIS 标注 | 红外-可见光控制点配对标注，npz 保存/加载 |
| 回调捕获 | 内置 HTTP 回调记录面板，支持转储到文件 |
| PPT 汇报 | 调用工作区 `make_slides.py` 完成校验 / 检查 / 生成 PPT |
| X-AnyLabeling | 一键启动外部标注工具 |

### 图像处理与合成

| 模块 | 说明 |
|------|------|
| 目标合成器 | SAM 背景移除 + 目标合成（alpha / poisson / 直方图匹配） |
| 伪热红外增强 | 余弦变换将可见光图像转换为伪热红外风格，支持批量处理 |
| AI 目标合成 | 基于 SenseNova 云端 API 的红框编辑：画框 → 生成/去框 → 保存与 YOLO/X-AnyLabeling 导出 |
| 批量目标合成 | 读取 X-AnyLabeling 标注（图 + JSON）驱动批量生成，支持类别过滤、断点续跑与限速 |
| TIF 裁剪 | 在正射影像上圈出多边形地块，裁出带正确地理配准的 `<名称>.tif` + `.geojson`（rasterio 优先，gdalwarp 兜底） |

### 模型推理与导出

| 模块 | 说明 |
|------|------|
| 模型推理 | YOLO 模型加载 + 点击推理 + det/seg 叠加预览，支持 conf / iou 调节 |
| 开放词汇检测 | YOLOE 文本提示零样本检测，支持任意类别名 |
| SAHI 推理 | 高分辨率图片切片检测，小目标增强 |
| ICAFusion 数据准备 | IR 对齐 + VIS 裁剪，生成 ICAFusion 双流输入 |
| ICAFusion 推理 | VIS + IR 双流 TransFusion 推理面板 |
| 推理对比 | 多推理适配器（普通 / SAHI / 跟踪等）对比评测，输出每类 P/R/F1/AP50 |
| 导出 ONNX | YOLO `.pt` → ONNX，支持自定义 imgsz / simplify / dynamic |

### 远程与工具

| 模块 | 说明 |
|------|------|
| GPU监控 | 通过 nvidia-smi（SSH）/ gpustat（SSH）/ HTTP 三种方式远程监控 GPU |
| TTS 试听 | Matcha-TTS / Sherpa-ONNX 多音色试听，支持中文、英文、粤语与语速调节 |

## 技术栈

- **Python 3.10+**
- **GUI**: PySide6 + QFluentWidgets（Fluent Design，浅/深色主题，面板懒加载）
- **推理**: ultralytics（YOLO / YOLOE / SAM）+ supervision + SAHI + ICAFusion
- **文本编码**: mobileclip（YOLOE 开放词汇）
- **图像/视频**: OpenCV、Pillow、NumPy；视频抽帧与帧差数据集
- **地理栅格**: rasterio / GDAL（GeoTIFF 裁剪保留地理配准）
- **TTS**: onnxruntime、onnx、sherpa-onnx、jieba、pypinyin、ToJyutping
- **网络与远程**: paramiko（SSH）、aiohttp（NDJSON 转换）、urllib（Commons / Openverse / Flickr 采集）
- **打包**: PyInstaller

## 安装

```bash
conda create -n patchwork python=3.10
conda activate patchwork
pip install -e .
```

> 说明：`rasterio`、`onnxruntime`、`sherpa-onnx` 等依赖已在 `pyproject.toml` 中声明。
> TTS 试听默认扫描 `I:\work\project\mywork\tts-models`，可在面板中修改模型目录。
> 图像采集：Openverse 可匿名使用（约 20 次/分钟）；如需提速可设置环境变量 `OPENVERSE_CLIENT_ID` / `OPENVERSE_CLIENT_SECRET`；Flickr 可选填 API Key。

## 运行

```bash
python main.py
```

## 目录结构

```
PatchWork/
├── main.py                       # 入口：日志初始化、全局异常捕获、启动主窗口
├── pyproject.toml                # 依赖声明
├── docs/images/                  # README 展示图
├── resources/                    # Banner、图标等资源
└── app/
    ├── main_window.py            # FluentWindow 主窗口 + 导航 + 主题切换 + 面板懒加载
    ├── adapters/                 # 推理适配器（统一 Benchmark 接口）
    ├── widgets/                  # 各功能面板（每功能一个文件）+ 通用控件
    │   ├── home_panel.py         # 首页 Banner + 模块卡片
    │   ├── image_browser.py      # 通用：缩略图 + 大图查看 + 导航
    │   ├── thumbnail_list.py     # 通用：后台懒加载缩略图列表
    │   ├── image_viewer.py       # 通用：缩放 / 拖拽 / 叠加 / 可编辑标注
    │   ├── path_browser.py       # 通用：文件/目录选择控件
    │   └── ...                   # 各功能面板（数据集、标注、采集、推理、合成、TTS 等）
    ├── services/                 # 业务逻辑（无 Qt UI 依赖，可后台线程调用）
    │   ├── label_editor.py       # YOLO/COCO 标注读取、编辑、原子回写
    │   ├── mask_dataset.py       # 语义分割掩码读取与着色叠加
    │   ├── commons_collector.py  # Commons 采集器（分类递归/CirrusSearch/多来源汇总/下载/去重）
    │   ├── image_providers.py    # Openverse / Flickr 元数据来源
    │   ├── commons_ai_config.py  # 采集 AI 提示词模板与约定 JSON 解析
    │   ├── inference.py / open_vocab.py / sahi_inference.py / icafusion_inference.py
    │   ├── synthesis.py / pseudo_thermal.py / sensenova*.py
    │   ├── tif_clip.py / tts.py / tts_tokenizer/ ...
    └── utils/                    # 日志、配置持久化、Worker、磁盘保护、异常捕获等
```

## License

GPL-3.0
