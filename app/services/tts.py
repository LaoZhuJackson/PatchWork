"""TTS 试听服务：模型扫描、Matcha-TTS 推理与 WAV 导出。

模型目录结构（每个音色一个子目录）：

    <root>/<voice_dir>/
        voice.json            # 音色元信息（name/languages/文件名/rule_fsts/backend）
        model-steps-3.onnx    # Matcha 声学模型
        vocos-*.onnx          # Vocos 声码器（16k / 22.05k 配套）
        tokens.txt
        lexicon*.txt
        *.fst                 # 可选，数字/日期/电话归一化

两种后端：
  - ``sherpa``（默认）：sherpa-onnx 官方文本前端（lexicon + rule_fsts），
    适合中英模型；`matcha_zh_en` 只能用这个后端。
  - ``onnx``：自建分词器（``app.services.tts_tokenizer``）+ onnxruntime，
    支持中/英/粤多语种（按 ``lang`` 选拼音/粤拼）。粤语专用模型
    （languages 只有 yue）也走这个后端，因为 ToJyutping 比紧缩字典覆盖更全。
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.utils.disk import check_disk_space
from app.utils.logger import get_logger

logger = get_logger("tts")

DEFAULT_MODEL_ROOT = r"I:\work\project\mywork\tts-models"

SENTENCE_END = "。！？!?；;\n"
GAP_SECONDS = 0.08

# Matcha 训练默认噪声强度。不能设为 0：模型训练时噪声是 N(0,1)，
# 0 噪声属于分布外输入，会导致发音含糊/内容错误。
DEFAULT_NOISE_SCALE = 0.667

# 固定结果用的 ONNX 图补丁版本（改补丁逻辑时递增，旧缓存自动失效）
_FIXED_NOISE_PATCH_VERSION = 2


# ---------------------------------------------------------------------------
# 固定随机噪声（确定性推理）
# ---------------------------------------------------------------------------

def _fixed_seed_cache_dir() -> Path:
    import tempfile

    return Path(tempfile.gettempdir()) / "PatchWork" / "tts_fixed_models"


def ensure_fixed_seed_model(model_path: Path) -> Path:
    """生成/复用「固定噪声」版 ONNX 声学模型，返回模型路径。

    Matcha 声学模型图里只有一个 ``RandomNormalLike``（流匹配初始噪声）。
    sherpa-onnx 不支持设置随机种子，且 ``noise_scale=0`` 会严重劣化发音。
    这里把该节点替换为确定性的 N(0,1) 噪声子图（Box-Muller + sin hash），
    形状跟随原节点输入张量动态生成，模型输入输出签名完全不变：

    - 同文本/模型/语速每次得到完全相同的噪声 → 输出可复现
    - 噪声仍是标准正态分布，模型仍用 ``noise_scale=0.667`` → 音质与自然模式一致

    补丁结果缓存在临时目录（不修改用户原模型文件），sherpa 需要 ASCII 路径。
    """
    try:
        import onnx
        from onnx import TensorProto, helper, numpy_helper
    except ImportError as exc:
        raise RuntimeError(
            "固定结果模式需要 onnx 包，请安装：pip install onnx"
        ) from exc

    model_path = Path(model_path).resolve()
    st = model_path.stat()
    key = (
        f"{model_path}|{st.st_size}|{st.st_mtime_ns}|"
        f"v{_FIXED_NOISE_PATCH_VERSION}"
    )
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]

    cache_dir = _fixed_seed_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"{model_path.stem}_{digest}.onnx"
    if out_path.is_file() and out_path.stat().st_size > 0:
        return out_path

    model = onnx.load(str(model_path))
    graph = model.graph

    new_nodes: list = []
    # 保留原模型全部权重，再追加确定性噪声子图需要的小常量
    new_inits: list = list(graph.initializer)
    replaced = 0
    node_idx = 0
    for node in graph.node:
        if node.op_type != "RandomNormalLike":
            new_nodes.append(node)
            continue

        attrs = {a.name: a for a in node.attribute}
        dtype = attrs["dtype"].i if "dtype" in attrs else TensorProto.FLOAT
        if dtype != TensorProto.FLOAT:
            raise RuntimeError(
                f"暂不支持 dtype={dtype} 的 RandomNormalLike 确定性替换"
            )
        mean = float(attrs["mean"].f) if "mean" in attrs else 0.0
        scale = float(attrs["scale"].f) if "scale" in attrs else 1.0

        node_idx += 1
        replaced += 1
        src = node.input[0]
        out_name = node.output[0]
        pref = f"/fixed_noise/{node_idx}"
        offset = float(node_idx) * 17.123

        def nm(name: str) -> str:
            return f"{pref}/{name}"

        def init(name: str, arr) -> str:
            arr = np.asarray(arr)
            new_inits.append(numpy_helper.from_array(arr, name=name))
            return name

        zero_i = init(nm("zero_i64"), np.array(0, dtype=np.int64))
        one_i = init(nm("one_i64"), np.array(1, dtype=np.int64))
        idx = [
            init(nm(f"idx{d}"), np.array([d], dtype=np.int64))
            for d in range(3)
        ]
        sq_ax = init(nm("sq_ax"), np.array([0], dtype=np.int64))
        un_b = init(nm("un_b"), np.array([1, 2], dtype=np.int64))
        un_c = init(nm("un_c"), np.array([0, 2], dtype=np.int64))
        un_t = init(nm("un_t"), np.array([0, 1], dtype=np.int64))

        w1b = init(nm("w1b"), np.float32(12.9898 + offset))
        w1c = init(nm("w1c"), np.float32(78.233))
        w1t = init(nm("w1t"), np.float32(37.719))
        w2b = init(nm("w2b"), np.float32(93.9898 + offset))
        w2c = init(nm("w2c"), np.float32(67.345))
        w2t = init(nm("w2t"), np.float32(11.135))
        hs1 = init(nm("hs1"), np.float32(43758.5453))
        hs2 = init(nm("hs2"), np.float32(24634.6345))
        umin = init(nm("umin"), np.float32(1e-6))
        umax = init(nm("umax"), np.float32(1.0 - 1e-6))
        twopi = init(nm("twopi"), np.float32(6.283185307179586))
        mtwo = init(nm("mtwo"), np.float32(-2.0))
        f_scale = init(nm("f_scale"), np.float32(scale))
        f_mean = init(nm("f_mean"), np.float32(mean))

        # 由源张量形状动态生成 [B, C, T] 的坐标网格
        new_nodes.extend([
            helper.make_node("Shape", [src], [nm("shape")], name=nm("n_shape")),
            helper.make_node("Gather", [nm("shape"), idx[0]], [nm("B1")], name=nm("n_gB")),
            helper.make_node("Gather", [nm("shape"), idx[1]], [nm("C1")], name=nm("n_gC")),
            helper.make_node("Gather", [nm("shape"), idx[2]], [nm("T1")], name=nm("n_gT")),
            helper.make_node("Squeeze", [nm("B1"), sq_ax], [nm("B")], name=nm("n_sqB")),
            helper.make_node("Squeeze", [nm("C1"), sq_ax], [nm("C")], name=nm("n_sqC")),
            helper.make_node("Squeeze", [nm("T1"), sq_ax], [nm("T")], name=nm("n_sqT")),
            helper.make_node("Range", [zero_i, nm("B"), one_i], [nm("b_i")], name=nm("n_rB")),
            helper.make_node("Range", [zero_i, nm("C"), one_i], [nm("c_i")], name=nm("n_rC")),
            helper.make_node("Range", [zero_i, nm("T"), one_i], [nm("t_i")], name=nm("n_rT")),
            helper.make_node("Cast", [nm("b_i")], [nm("b_f")], name=nm("n_cB"), to=TensorProto.FLOAT),
            helper.make_node("Cast", [nm("c_i")], [nm("c_f")], name=nm("n_cC"), to=TensorProto.FLOAT),
            helper.make_node("Cast", [nm("t_i")], [nm("t_f")], name=nm("n_cT"), to=TensorProto.FLOAT),
            helper.make_node("Unsqueeze", [nm("b_f"), un_b], [nm("b")], name=nm("n_uB")),
            helper.make_node("Unsqueeze", [nm("c_f"), un_c], [nm("c")], name=nm("n_uC")),
            helper.make_node("Unsqueeze", [nm("t_f"), un_t], [nm("t")], name=nm("n_uT")),
            # 第一组 hash → u1 ∈ (0,1)
            helper.make_node("Mul", [nm("b"), w1b], [nm("p1b")], name=nm("n_h1b")),
            helper.make_node("Mul", [nm("c"), w1c], [nm("p1c")], name=nm("n_h1c")),
            helper.make_node("Mul", [nm("t"), w1t], [nm("p1t")], name=nm("n_h1t")),
            helper.make_node("Add", [nm("p1b"), nm("p1c")], [nm("p1bc")], name=nm("n_h1bc")),
            helper.make_node("Add", [nm("p1bc"), nm("p1t")], [nm("p1")], name=nm("n_h1sum")),
            helper.make_node("Sin", [nm("p1")], [nm("s1")], name=nm("n_h1sin")),
            helper.make_node("Mul", [nm("s1"), hs1], [nm("x1")], name=nm("n_h1mul")),
            helper.make_node("Floor", [nm("x1")], [nm("f1")], name=nm("n_h1floor")),
            helper.make_node("Sub", [nm("x1"), nm("f1")], [nm("u1")], name=nm("n_h1frac")),
            helper.make_node("Clip", [nm("u1"), umin, umax], [nm("u1c")], name=nm("n_h1clip")),
            # 第二组 hash → u2 ∈ [0,1)
            helper.make_node("Mul", [nm("b"), w2b], [nm("p2b")], name=nm("n_h2b")),
            helper.make_node("Mul", [nm("c"), w2c], [nm("p2c")], name=nm("n_h2c")),
            helper.make_node("Mul", [nm("t"), w2t], [nm("p2t")], name=nm("n_h2t")),
            helper.make_node("Add", [nm("p2b"), nm("p2c")], [nm("p2bc")], name=nm("n_h2bc")),
            helper.make_node("Add", [nm("p2bc"), nm("p2t")], [nm("p2")], name=nm("n_h2sum")),
            helper.make_node("Sin", [nm("p2")], [nm("s2")], name=nm("n_h2sin")),
            helper.make_node("Mul", [nm("s2"), hs2], [nm("x2")], name=nm("n_h2mul")),
            helper.make_node("Floor", [nm("x2")], [nm("f2")], name=nm("n_h2floor")),
            helper.make_node("Sub", [nm("x2"), nm("f2")], [nm("u2")], name=nm("n_h2frac")),
            # Box-Muller → N(0,1)
            helper.make_node("Log", [nm("u1c")], [nm("l")], name=nm("n_bm_log")),
            helper.make_node("Mul", [nm("l"), mtwo], [nm("l2")], name=nm("n_bm_mul")),
            helper.make_node("Sqrt", [nm("l2")], [nm("rad")], name=nm("n_bm_sqrt")),
            helper.make_node("Mul", [nm("u2"), twopi], [nm("ang")], name=nm("n_bm_ang")),
            helper.make_node("Cos", [nm("ang")], [nm("cs")], name=nm("n_bm_cos")),
            helper.make_node("Mul", [nm("rad"), nm("cs")], [nm("z")], name=nm("n_bm_z")),
        ])
        z_out = nm("z")
        if scale != 1.0:
            new_nodes.append(helper.make_node(
                "Mul", [z_out, f_scale], [nm("z_scaled")], name=nm("n_scale"),
            ))
            z_out = nm("z_scaled")
        if mean != 0.0:
            new_nodes.append(helper.make_node(
                "Add", [z_out, f_mean], [out_name], name=nm("n_mean"),
            ))
        else:
            new_nodes.append(helper.make_node(
                "Identity", [z_out], [out_name], name=nm("n_out"),
            ))

    if replaced == 0:
        logger.info("模型 %s 不含 RandomNormalLike，直接使用原模型", model_path.name)
        return model_path

    graph.ClearField("node")
    graph.node.extend(new_nodes)
    graph.ClearField("initializer")
    graph.initializer.extend(new_inits)

    tmp_path = cache_dir / f".{out_path.name}.{uuid.uuid4().hex[:6]}.tmp"
    try:
        try:
            required = Path(model_path).stat().st_size
        except OSError:
            required = 0
        check_disk_space(tmp_path, required, action="写入固定噪声模型缓存")
        onnx.save(model, str(tmp_path))
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    logger.info("已生成固定噪声模型缓存: %s", out_path)
    return out_path

# Matcha / Vocos 的 STFT 参数（22.05k 与 16k Vocos 均使用该 hop/win/n_fft）
HOP = 256
WIN = 1024
N_FFT = 1024


# ---------------------------------------------------------------------------
# 模型描述 / 扫描
# ---------------------------------------------------------------------------

@dataclass
class TtsModel:
    model_dir: Path
    dir_name: str
    voice_id: str
    name: str
    engine: str
    backend: str
    languages: list[str]
    sample_rate: int
    num_threads: int
    default_speed: float
    acoustic_model: Path
    vocoder: Path
    lexicon: Path | None
    tokens: Path
    rule_fsts: list[Path] = field(default_factory=list)

    @property
    def supports_yue(self) -> bool:
        return "yue" in self.languages

    @property
    def yue_only(self) -> bool:
        return self.supports_yue and not any(
            lang != "yue" for lang in self.languages
        )

    @property
    def use_custom_engine(self) -> bool:
        """是否走自建 onnx 前端（backend=onnx 或粤语专用模型）。"""
        return self.backend == "onnx" or self.yue_only

    @property
    def display_name(self) -> str:
        return f"{self.name} ({self.dir_name})"

    def resolve_lang(self, yue: bool) -> str:
        """自建前端的 lang 参数（sherpa 后端返回空串表示忽略）。"""
        if not self.use_custom_engine:
            return ""
        return "yue" if (yue or self.yue_only) else "zh"


def _resolve(base: Path, value: str | None) -> Path | None:
    if not value:
        return None
    p = Path(value)
    return (p if p.is_absolute() else base / p).resolve()


def scan_tts_models(root: Path | str | None) -> list[TtsModel]:
    """扫描模型根目录下所有带 voice.json 的音色子目录。"""
    if not root:
        return []
    root_path = Path(root)
    if not root_path.is_dir():
        return []

    models: list[TtsModel] = []
    for d in sorted(root_path.iterdir()):
        if not d.is_dir():
            continue
        voice_json = d / "voice.json"
        if not voice_json.is_file():
            continue
        try:
            data = json.loads(voice_json.read_text(encoding="utf-8"))
        except Exception:
            logger.info("跳过无法解析的 voice.json: %s", voice_json)
            continue
        if not isinstance(data, dict):
            continue

        engine = str(data.get("engine", "matcha")).lower()
        if engine != "matcha":
            logger.info("跳过非 matcha 音色: %s (%s)", d.name, engine)
            continue

        backend = str(data.get("backend", "sherpa")).lower()
        acoustic = _resolve(d, data.get("acoustic_model", "model-steps-3.onnx"))
        vocoder = _resolve(d, data.get("vocoder", ""))
        tokens = _resolve(d, data.get("tokens", "tokens.txt"))
        lexicon = _resolve(d, data.get("lexicon", ""))

        # vocoder 缺失时尝试按文件名自动找
        if vocoder is None or not vocoder.is_file():
            candidates = sorted(d.glob("vocos-*.onnx"))
            if candidates:
                vocoder = candidates[0].resolve()

        required = [acoustic, vocoder, tokens]
        if backend == "sherpa":
            required.append(lexicon)
        if any(p is None or not p.is_file() for p in required):
            logger.info("跳过缺少模型文件的音色: %s", d.name)
            continue

        rule_fsts_raw = data.get("rule_fsts") or []
        if isinstance(rule_fsts_raw, str):
            rule_fsts_raw = [
                x.strip() for x in rule_fsts_raw.split(",") if x.strip()
            ]
        rule_fsts: list[Path] = []
        for f in rule_fsts_raw:
            p = _resolve(d, str(f))
            if p is not None and p.is_file():
                rule_fsts.append(p)

        languages_raw = data.get("languages") or ["zh"]
        if isinstance(languages_raw, str):
            languages_raw = [languages_raw]
        languages = [str(x).lower() for x in languages_raw]

        try:
            sample_rate = int(data.get("sample_rate", 22050))
            num_threads = int(data.get("num_threads", 4))
            default_speed = float(data.get("default_speed", 1.0))
        except (TypeError, ValueError):
            sample_rate, num_threads, default_speed = 22050, 4, 1.0

        voice_id = str(data.get("voice_id") or d.name)
        models.append(TtsModel(
            model_dir=d.resolve(),
            dir_name=d.name,
            voice_id=voice_id,
            name=str(data.get("name") or voice_id),
            engine=engine,
            backend=backend,
            languages=languages,
            sample_rate=sample_rate,
            num_threads=max(1, num_threads),
            default_speed=default_speed,
            acoustic_model=acoustic,
            vocoder=vocoder,
            lexicon=lexicon,
            tokens=tokens,
            rule_fsts=rule_fsts,
        ))
    logger.info("扫描到 %d 个 TTS 模型: %s", len(models), [m.dir_name for m in models])
    return models


def tokens_support_custom_engine(tokens_path: Path | None) -> bool:
    """自建 TokenMap 需要 tokens.txt 中存在 pad token ``_``。"""
    if tokens_path is None or not tokens_path.is_file():
        return False
    try:
        for line in tokens_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] == "_":
                return True
    except OSError:
        return False
    return False


# ---------------------------------------------------------------------------
# 文本 / 音频工具
# ---------------------------------------------------------------------------

def split_sentences(text: str) -> list[str]:
    """按中英文句末标点切句，保留标点；空句丢弃。"""
    parts: list[str] = []
    cur = ""
    for ch in text:
        cur += ch
        if ch in SENTENCE_END:
            if cur.strip():
                parts.append(cur.strip())
            cur = ""
    if cur.strip():
        parts.append(cur.strip())
    return parts or ([text.strip()] if text.strip() else [])


def join_audio(chunks: list[np.ndarray], sample_rate: int) -> np.ndarray:
    """按句拼接音频，句间补 80ms 静音。"""
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    if len(chunks) == 1:
        return np.asarray(chunks[0], dtype=np.float32)
    gap = np.zeros(int(sample_rate * GAP_SECONDS), dtype=np.float32)
    out: list[np.ndarray] = []
    for i, chunk in enumerate(chunks):
        if i:
            out.append(gap)
        out.append(np.asarray(chunk, dtype=np.float32))
    return np.concatenate(out)


def _periodic_hann(n: int) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)


def istft_from_spec(mag: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Vocos 输出 (mag, cos, sin) → 波形（librosa.istft 语义，hop=256/win=1024）。"""
    spec = np.asarray(mag) * (np.asarray(cos) + 1j * np.asarray(sin))  # (freq, frames)
    frames = np.fft.irfft(spec.T, n=N_FFT, axis=1)                      # (frames, N_FFT)
    window = _periodic_hann(WIN)
    n_frames = frames.shape[0]
    total = WIN + HOP * (n_frames - 1)
    y = np.zeros(total, dtype=np.float64)
    wsum = np.zeros(total, dtype=np.float64)
    win_sq = window ** 2
    for i in range(n_frames):
        s = i * HOP
        y[s:s + WIN] += frames[i][:WIN] * window
        wsum[s:s + WIN] += win_sq
    y = y / np.maximum(wsum, 1e-11)
    pad = N_FFT // 2
    return y[pad:-pad].astype(np.float32)


# ---------------------------------------------------------------------------
# 推理引擎
# ---------------------------------------------------------------------------

class BaseTtsEngine:
    def load(self) -> None:
        raise NotImplementedError

    def synthesize(
        self, text: str, speed: float = 1.0, lang: str = ""
    ) -> tuple[np.ndarray, int]:
        raise NotImplementedError


class SherpaTtsEngine(BaseTtsEngine):
    """sherpa-onnx 官方 Matcha 文本前端（lexicon + rule_fsts）。"""

    def __init__(
        self,
        model: TtsModel,
        stable: bool = True,
    ) -> None:
        self.model = model
        self.stable = bool(stable)
        self.noise_scale = DEFAULT_NOISE_SCALE
        self._tts = None

    def load(self) -> None:
        if self._tts is not None:
            return
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise RuntimeError(
                "当前环境缺少 sherpa-onnx，请安装：pip install sherpa-onnx"
            ) from exc

        m = self.model
        acoustic = (
            ensure_fixed_seed_model(m.acoustic_model)
            if self.stable
            else m.acoustic_model
        )
        matcha = sherpa_onnx.OfflineTtsMatchaModelConfig(
            acoustic_model=str(acoustic),
            vocoder=str(m.vocoder),
            lexicon=str(m.lexicon) if m.lexicon else "",
            tokens=str(m.tokens),
            noise_scale=self.noise_scale,
        )
        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                matcha=matcha,
                num_threads=m.num_threads,
                provider="cpu",
                debug=False,
            ),
            rule_fsts=(
                ",".join(str(p) for p in m.rule_fsts) if m.rule_fsts else ""
            ),
            max_num_sentences=1,
        )
        if not cfg.validate():
            raise RuntimeError(f"模型配置校验失败: {m.dir_name}")
        self._tts = sherpa_onnx.OfflineTts(cfg)

    def synthesize(
        self, text: str, speed: float = 1.0, lang: str = ""
    ) -> tuple[np.ndarray, int]:
        if self._tts is None:
            self.load()
        sample_rate = int(
            getattr(self._tts, "sample_rate", self.model.sample_rate)
            or self.model.sample_rate
        )
        chunks: list[np.ndarray] = []
        for sent in split_sentences(text):
            audio = self._tts.generate(sent, speed=float(speed))
            samples = np.asarray(audio.samples, dtype=np.float32)
            if samples.size:
                chunks.append(samples)
        if not chunks:
            raise RuntimeError("合成结果为空，请检查输入文本")
        return join_audio(chunks, sample_rate), sample_rate


class OnnxMatchaTtsEngine(BaseTtsEngine):
    """自建文本前端（中/英/粤）+ onnxruntime 推理的 Matcha 引擎。"""

    def __init__(
        self,
        model: TtsModel,
        stable: bool = True,
    ) -> None:
        self.model = model
        self.stable = bool(stable)
        self.noise_scale = DEFAULT_NOISE_SCALE
        self._acoustic = None
        self._vocoder = None

    def load(self) -> None:
        if self._acoustic is not None:
            return
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "当前环境缺少 onnxruntime，请安装：pip install onnxruntime"
            ) from exc
        try:
            from app.services.tts_tokenizer import get_tokenizer  # noqa: F401
        except Exception as exc:
            raise RuntimeError(f"无法加载文本前端模块: {exc}") from exc

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.model.num_threads
        opts.log_severity_level = 3

        acoustic_path = (
            ensure_fixed_seed_model(self.model.acoustic_model)
            if self.stable
            else self.model.acoustic_model
        )
        self._acoustic = ort.InferenceSession(
            str(acoustic_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._vocoder = ort.InferenceSession(
            str(self.model.vocoder),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def synthesize(
        self, text: str, speed: float = 1.0, lang: str = "zh"
    ) -> tuple[np.ndarray, int]:
        if self._acoustic is None:
            self.load()
        from app.services.tts_tokenizer import get_tokenizer, normalize

        lang = (lang or "zh").lower()
        if lang not in ("zh", "en", "yue"):
            lang = "zh"
        try:
            tok = get_tokenizer(
                lang,
                str(self.model.tokens),
                "",
                str(self.model.lexicon) if self.model.lexicon else "",
                "auto",
            )
        except ImportError as exc:
            hint = "jieba / pypinyin" + (" / ToJyutping" if lang == "yue" else "")
            raise RuntimeError(
                f"文本前端缺少依赖（{hint}）：{exc}"
            ) from exc

        length_scale = 1.0 / max(float(speed), 0.1)
        chunks: list[np.ndarray] = []
        for sent in split_sentences(normalize(text, lang)):
            try:
                tokens = tok.to_tokens(sent)
            except ImportError as exc:
                hint = "jieba / pypinyin" + (" / ToJyutping" if lang == "yue" else "")
                raise RuntimeError(
                    f"文本前端缺少依赖（{hint}）：{exc}"
                ) from exc
            ids = tok.map.to_ids(tokens)
            if len(ids) <= 1:
                continue
            mel = self._acoustic.run(
                None,
                {
                    "x": np.asarray([ids], dtype=np.int64),
                    "x_length": np.asarray([len(ids)], dtype=np.int64),
                    "noise_scale": np.asarray([self.noise_scale], dtype=np.float32),
                    "length_scale": np.asarray([length_scale], dtype=np.float32),
                },
            )[0]
            mag, cos, sin = self._vocoder.run(
                None, {"mels": mel.astype(np.float32)}
            )
            chunks.append(istft_from_spec(mag[0], cos[0], sin[0]))

        if not chunks:
            raise RuntimeError("合成结果为空，请检查输入文本")

        sample_rate = self.model.sample_rate
        audio = join_audio(chunks, sample_rate)
        peak = float(np.abs(audio).max()) or 1.0
        return (audio / peak * 0.9).astype(np.float32), sample_rate


def create_tts_engine(
    model: TtsModel,
    stable: bool = True,
) -> BaseTtsEngine:
    """按模型元信息选择推理引擎。stable=True 时使用固定随机噪声。"""
    if model.use_custom_engine:
        return OnnxMatchaTtsEngine(model, stable=stable)
    try:
        import sherpa_onnx  # noqa: F401
    except ImportError:
        if tokens_support_custom_engine(model.tokens):
            logger.info("sherpa-onnx 不可用，%s 回退到 onnx 自建前端", model.dir_name)
            return OnnxMatchaTtsEngine(model, stable=stable)
        raise RuntimeError(
            "该模型需要 sherpa-onnx 作为文本前端，请先安装：pip install sherpa-onnx"
        )
    return SherpaTtsEngine(model, stable=stable)


# ---------------------------------------------------------------------------
# 合成到 WAV
# ---------------------------------------------------------------------------

@dataclass
class TtsResult:
    wav_path: Path
    duration: float
    sample_rate: int
    voice_name: str
    voice_id: str
    model_dir: str
    speed: float
    lang: str
    text: str
    synth_seconds: float

    @property
    def rtf(self) -> float:
        """实时率 RTF = 合成耗时 / 音频时长（不含模型加载时间）"""
        return self.synth_seconds / self.duration if self.duration > 0 else 0.0


def get_tts_output_dir() -> Path:
    import tempfile

    out_dir = Path(tempfile.gettempdir()) / "PatchWork" / "tts"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def save_wav(path: Path, samples: np.ndarray, sample_rate: int) -> float:
    """写 16-bit 单声道 WAV，返回时长（秒）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(samples, dtype=np.float32)
    data = np.nan_to_num(data, nan=0.0, posinf=1.0, neginf=-1.0)
    data = np.clip(data, -1.0, 1.0)
    pcm = (data * 32767.0).astype("<i2")
    check_disk_space(path, int(pcm.nbytes) + 64, action="保存试听音频")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.tobytes())
    return data.size / float(sample_rate)


def synthesize_to_wav(
    engine: BaseTtsEngine,
    model: TtsModel,
    text: str,
    speed: float = 1.0,
    lang: str = "",
    out_dir: Path | None = None,
) -> TtsResult:
    text = text.strip()
    if not text:
        raise RuntimeError("输入文本为空")
    speed = min(max(float(speed), 0.1), 4.0)
    out_dir = Path(out_dir) if out_dir is not None else get_tts_output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 模型加载不计入合成耗时/RTF（首次加载可能需数秒）
    engine.load()
    t0 = time.perf_counter()
    samples, sample_rate = engine.synthesize(text, speed=speed, lang=lang)
    synth_seconds = time.perf_counter() - t0

    stamp = time.strftime("%H%M%S")
    wav_path = out_dir / f"{model.voice_id}_{stamp}_{uuid.uuid4().hex[:6]}.wav"
    duration = save_wav(wav_path, samples, sample_rate)

    return TtsResult(
        wav_path=wav_path,
        duration=duration,
        sample_rate=sample_rate,
        voice_name=model.name,
        voice_id=model.voice_id,
        model_dir=str(model.model_dir),
        speed=speed,
        lang=lang,
        text=text,
        synth_seconds=synth_seconds,
    )
