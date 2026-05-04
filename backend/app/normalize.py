"""簡繁正規化：embedding / reranker 內部統一成简体，DB 仍存原文。

選用 OpenCC `tw2sp` profile：
  - 字級：員工 → 员工
  - 詞彙：軟體 → 软件、網際網路 → 互联网（兩岸用詞差異也對齊）
  - 已是简体的輸入不變、英文/數字 pass through

對 query 和 chunk 套同一規則，兩邊一致才能跨腳本檢索。
模型 lazy-load 一次，後續呼叫只是字典查表，效能無感。
"""
import logging
from opencc import OpenCC

log = logging.getLogger(__name__)

_converter_inst: OpenCC | None = None


def _converter() -> OpenCC:
    global _converter_inst
    if _converter_inst is None:
        _converter_inst = OpenCC("tw2sp")
        log.info("opencc: loaded tw2sp converter (字級+詞彙)")
    return _converter_inst


def to_simplified(text: str) -> str:
    """繁體 → 简体（字級）。簡體 / 英文 / 數字直接 pass through。"""
    if not text:
        return text
    return _converter().convert(text)


def to_simplified_batch(texts: list[str]) -> list[str]:
    """Batch 版本。OpenCC 沒有 batch API，但 list-comp 已經夠快。"""
    cc = _converter()
    return [cc.convert(t) if t else t for t in texts]
