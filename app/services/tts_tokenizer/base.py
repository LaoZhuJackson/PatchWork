"""词表与 token 序列工具。

训练侧（`local/convert_text_to_tokens_*.py`）与推理侧共用同一套词表约定，
避免"训练一种切分、推理另一种切分"。

关键约定：
    - `tokens.txt` 每行 `token id`（空格 token 只有 id）——必须与模型 embedding 对齐
    - 送进 Matcha 的序列要**插空**：``[pad, t0, pad, t1, ..., pad]``
      （icefall 训练时 ``intersperse_blank=True``）
"""

from __future__ import annotations

from pathlib import Path


class TokenMap:
    """`tokens.txt` → token↔id，负责插空。"""

    def __init__(self, tokens_path: str | Path) -> None:
        self.path = Path(tokens_path)
        if not self.path.is_file():
            raise FileNotFoundError(f"tokens 文件不存在: {self.path}")
        self.token2id: dict[str, int] = {}
        for line in self.path.read_text(encoding="utf-8").splitlines():
            f = line.split()
            if not f:
                continue
            if len(f) == 1:
                self.token2id[" "] = int(f[0])
            else:
                self.token2id[f[0]] = int(f[1])
        if "_" not in self.token2id:
            raise ValueError(f"{self.path} 缺少 pad token `_`")
        self.pad_id = self.token2id["_"]

    def __len__(self) -> int:
        return max(self.token2id.values()) + 1

    def __contains__(self, token: str) -> bool:
        return token in self.token2id

    def to_ids(self, tokens: list[str], intersperse_blank: bool = True) -> list[int]:
        """token 串 → id 串。不在词表里的 token 直接跳过（调用方应自行记账）。"""
        if not intersperse_blank:
            return [self.token2id[t] for t in tokens if t in self.token2id]
        out = [self.pad_id]
        for t in tokens:
            tid = self.token2id.get(t)
            if tid is None:
                continue
            out.append(tid)
            out.append(self.pad_id)
        return out
