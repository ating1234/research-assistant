"""LLM-based document summarization.

For each newly-ingested document we ask the LLM to write a brief Chinese
summary (150–300 chars). Stored in `documents.summary` for KB-list preview
and (future) virtual-chunk retrieval.

Strategy: take the first 6000 chars + last 1500 chars of the document. This
covers intro + conclusion for long PDFs / annual reports without blowing
the context window or token budget.
"""
import logging
import time
from .config import settings
from .rag import llm_client

log = logging.getLogger(__name__)

# 預算控制：head + tail 取樣，避免長文件 (annual report) 把 context 灌爆
HEAD_CHARS = 6000
TAIL_CHARS = 1500
# 太短的文件不必摘要（KB list 已經顯示得下原文）
MIN_LEN = 300

SUMMARY_PROMPT = """你是一個研究助理。請為下面這份文件寫一段繁體中文摘要，需要：

1. 第一句話直接點出文件主題（這是什麼類型的文件、講什麼）
2. 接下來 2-4 句涵蓋核心內容、關鍵數據 / 名稱 / 結論
3. 全文 150-280 字之間
4. 不要有「本文 / 這份文件 / 文件中提到」這類贅詞，直接寫
5. 不要編造文件中沒有的資訊

文件內容（可能是節錄）：
---
{content}
---

請直接給出摘要文字，不要加標題、引號、或前綴。"""


def _sample_text(text: str) -> str:
    """Take head + tail to fit in LLM context."""
    if len(text) <= HEAD_CHARS + TAIL_CHARS:
        return text
    head = text[:HEAD_CHARS]
    tail = text[-TAIL_CHARS:]
    return f"{head}\n\n... [中段省略] ...\n\n{tail}"


def summarize_document(text: str) -> str | None:
    """Return a short Chinese summary, or None if document is too short / fails."""
    text = (text or "").strip()
    if len(text) < MIN_LEN:
        return None

    sampled = _sample_text(text)
    prompt = SUMMARY_PROMPT.format(content=sampled)

    t0 = time.time()
    try:
        client = llm_client()
        if settings.llm_provider == "anthropic":
            resp = client.messages.create(
                model=settings.anthropic_model,
                max_tokens=600,
                messages=[{"role": "user", "content": prompt}],
            )
            summary = "".join(b.text for b in resp.content if hasattr(b, "text")).strip()
        else:
            # groq / openai 共用 OpenAI SDK
            model = settings.openai_model if settings.llm_provider == "openai" else settings.groq_model
            resp = client.chat.completions.create(
                model=model,
                max_tokens=600,
                messages=[{"role": "user", "content": prompt}],
            )
            summary = (resp.choices[0].message.content or "").strip()
    except Exception as e:
        log.warning("summary failed: %s", e)
        return None

    if not summary:
        return None
    log.info("summary: %d chars in %.1fs", len(summary), time.time() - t0)
    return summary
