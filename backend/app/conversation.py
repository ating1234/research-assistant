"""Conversation history persisted in the `messages` table.

Replaces the previous in-memory dict so history survives backend restarts
and is shared safely across multiple uvicorn workers.
"""
import logging
from .db import db

log = logging.getLogger(__name__)

MAX_HISTORY_PAIRS = 10  # how many user+assistant pairs to feed back to the LLM


def load_history(conversation_id: str, max_pairs: int = MAX_HISTORY_PAIRS) -> list[dict]:
    """Return the latest history as `[{"role":..., "content":...}, ...]` in chronological order."""
    if not conversation_id:
        return []
    with db() as conn:
        rows = conn.execute(
            """
            SELECT role, content FROM messages
            WHERE conversation_id = %s
            ORDER BY id DESC
            LIMIT %s
            """,
            (conversation_id, max_pairs * 2),
        ).fetchall()
    # rows came back newest-first; reverse so the LLM sees chronological order
    return [{"role": r[0], "content": r[1]} for r in reversed(rows)]


def append_turn(
    conversation_id: str,
    user_msg: str,
    assistant_msg: str,
    *,
    cited_doc_ids: list[int] | None = None,
) -> int | None:
    """Persist one (user, assistant) exchange. Returns the assistant message id.

    `cited_doc_ids` is the de-duplicated list of KB document IDs that this
    answer drew from — used for the citation stats DataViz.
    """
    if not conversation_id or not assistant_msg:
        return None
    cited = cited_doc_ids if cited_doc_ids else None
    with db() as conn:
        # 兩筆分別 insert，第二筆要拿到 RETURNING id
        conn.execute(
            "INSERT INTO messages (conversation_id, role, content) VALUES (%s, %s, %s)",
            (conversation_id, "user", user_msg),
        )
        asst_id = conn.execute(
            """
            INSERT INTO messages (conversation_id, role, content, cited_doc_ids)
            VALUES (%s, %s, %s, %s)
            RETURNING id
            """,
            (conversation_id, "assistant", assistant_msg, cited),
        ).fetchone()[0]
    log.debug("history: appended pair conv=%s asst_id=%s", conversation_id, asst_id)
    return asst_id


def clear(conversation_id: str) -> int:
    """Delete all messages for a conversation. Returns rows deleted."""
    if not conversation_id:
        return 0
    with db() as conn:
        cur = conn.execute(
            "DELETE FROM messages WHERE conversation_id = %s",
            (conversation_id,),
        )
        n = cur.rowcount
    log.info("history: cleared conv=%s rows=%d", conversation_id, n)
    return n
