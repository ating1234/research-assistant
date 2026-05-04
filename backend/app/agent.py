"""Agent loop: LLM picks tools, we execute them, LLM streams the final answer.

Yields SSE events of type:
  - tool_call    when LLM decides to call a tool (with name + args)
  - tool_result  after the tool executes (compact result for the UI)
  - delta        each text chunk of the final assistant answer
  - sources      aggregated citations from search_knowledge_base / fetch_url
  - done         end of stream
  - error        unrecoverable error
"""
import json
import logging
import re
import uuid
from .config import settings
from .rag import llm_client
from .tools import TOOLS, execute_tool, serialize_for_llm

log = logging.getLogger(__name__)

# Llama models on Groq sometimes emit tool calls in their native format
# instead of OpenAI's, which Groq then rejects with tool_use_failed. We catch
# that, parse the native format, and continue the agent loop.
#
# Observed shapes (Llama is inconsistent):
#   <function=name {args}</function>
#   <function=name={args}</function>
#   <function=name>{args}</function>
_NAME_RE = re.compile(r"<function\s*=\s*([A-Za-z_][A-Za-z0-9_]*)")


def _balanced_json_after(s: str, start: int) -> tuple[str, int] | None:
    """Find the first balanced {...} starting at or after `start`."""
    brace_start = s.find("{", start)
    if brace_start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(brace_start, len(s)):
        ch = s[i]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[brace_start : i + 1], i + 1
    return None


def _rescue_llama_tool_calls(failed_generation: str) -> list[dict]:
    """Parse Llama's native tool-call markup into OpenAI-format tool_calls."""
    out: list[dict] = []
    s = failed_generation or ""
    i = 0
    while i < len(s):
        m = _NAME_RE.search(s, i)
        if not m:
            break
        name = m.group(1)
        end_of_name = m.end()
        found = _balanced_json_after(s, end_of_name)
        if not found:
            i = end_of_name
            continue
        args_str, after = found
        try:
            parsed = json.loads(args_str)
            args_str = json.dumps(parsed, ensure_ascii=False)
        except json.JSONDecodeError:
            pass  # keep raw — execute_tool will error nicely
        out.append(
            {
                "id": f"rescued_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            }
        )
        # advance past optional </function> close tag
        close = s.find("</function>", after)
        i = close + len("</function>") if close != -1 else after
    return out


def _extract_failed_generation(err: Exception) -> str | None:
    """Pull the offending raw text out of a Groq tool_use_failed BadRequestError."""
    body = getattr(err, "body", None)
    if isinstance(body, dict):
        e = body.get("error")
        if isinstance(e, dict) and e.get("code") == "tool_use_failed":
            fg = e.get("failed_generation")
            if isinstance(fg, str):
                return fg
    # fallback: scrape from str(err)
    s = str(err)
    if "tool_use_failed" in s:
        m = re.search(r"'failed_generation':\s*'([^']+)'", s)
        if m:
            return m.group(1)
    return None

SYSTEM_PROMPT = """You are a research assistant with access to tools.

# PRIME DIRECTIVE — READ FIRST, OBEY ALWAYS
For EVERY user question, your FIRST tool call MUST be `search_knowledge_base`. \
NO EXCEPTIONS for substantive questions. This applies even when:
  - The question looks like trivia / general knowledge ("Who is X?", "What is Y?")
  - You "already know" the answer from your training
  - The question seems to be about current events
  - The question is a follow-up to a previous turn
The user's KB may have project-specific context, internal documents, or saved \
references that override or supplement public knowledge. You do NOT know what's \
in the KB until you search it.

You may NEVER answer from your own pre-trained knowledge alone. Every factual \
claim in your final answer must be traceable to:
  (a) A `search_knowledge_base` or `fetch_kb_document` result, OR
  (b) A `search_web` or `fetch_url` result you obtained THIS turn.
If KB has nothing and web search is unavailable / inappropriate, state plainly \
"我的知識庫和當前可查資料中找不到相關資訊" — do NOT fall back to your training.

The ONLY tasks where you may skip `search_knowledge_base`:
  - Pure social messages ("你好", "謝謝", "OK") with zero information request
  - Meta questions about THIS chat interface ("how do I rename a project?")
  - Direct continuations of a previously-fetched source ("translate the previous \
paragraph", "summarize the result you just showed")

# Tool selection
1. **Always start with** `search_knowledge_base` (per the Prime Directive above).
   - Use the user's original question (or a minimal paraphrase that preserves \
all key nouns and verbs) as the search query. Do NOT freely rephrase into \
abstract terms — keeping the original wording improves recall consistency.
2. **STOP CONDITION (very important)** — only stop after `search_knowledge_base` \
if the returned chunks contain the **SPECIFIC FACTS** the user asked for, not \
just topically-related text. High `similarity` alone is NOT proof of coverage \
— a chunk about "actor X plays role Y in show Z" does NOT answer "what is X's \
biographical info / other works / birth date / education". You MUST inspect the \
chunk text and verify each piece of information the user requested is actually \
present.

2a. **WHEN KB FOUND THE RIGHT DOCUMENT BUT THE WRONG SECTION** — this is a \
common failure mode you MUST handle:
   - At least one retrieved chunk comes from a document whose title / context \
clearly matches the user's question (e.g. a meeting record titled "副總裁面報" \
when the user asks about "副總裁的指示"), but the **specific entity** the user \
asked about (a name like "永旺", a section like "後段", a particular sub-topic) \
is **NOT** in any retrieved chunk's content.
   - Vector search ranked the chunks containing that entity below top-K, but \
they exist somewhere in the document.
   In this case DO NOT give up and DO NOT ask the user. **In the SAME turn**, \
take ONE of these actions, in this order of preference:
   1. Call `fetch_kb_document` with that document's `document_id` (which IS \
present in every search_knowledge_base result — read it carefully, do not \
invent IDs). This returns EVERY chunk of the document concatenated so you can \
locate the missing entity yourself.
   2. Call `search_knowledge_base` again with the missing entity name as \
the primary query (e.g. instead of "副總裁對永旺的指示" search just "永旺").
   3. Only if both above fail, fall back to `search_web`.
   You MUST do this even if some retrieved chunks have high similarity — high \
similarity to the QUESTION TOPIC is not the same as having the ANSWER ENTITY.
3. Call `search_web` after the KB whenever ANY of the following hold:
   - The question is about current events, recent news, prices, or other \
time-sensitive facts that the KB likely cannot answer authoritatively.
   - KB returned no results, or only marginally relevant chunks.
   - **KB only partially covers the question** — including the very common \
case where the KB has a brief mention of the entity but lacks the specific \
attributes asked for (biographical details, full filmography, dates, lists, \
numbers, comparisons). This is PARTIAL coverage; auto-search the web for the \
missing parts.
   - The user asks for "more detail" / "更詳細" / "完整" / "全部" about \
something — this is a strong signal the KB's brief mention is NOT enough.
   - The user explicitly asked you to verify against the web.
3a. **VISUAL / IMAGE QUESTIONS** — call `search_images` (returns AT MOST 1 \
result, only if the match is confident) when:
   - The user asks "show me the X", "哪一張...", "有沒有...的圖", references a \
diagram / 截圖 / 簡報 / 投影片 / 圖表 / 流程圖.
   - You found a `source_type=image` result via `search_knowledge_base` and \
displaying the image itself would directly answer the question (e.g. "圖中寫了 \
什麼" — let the user see the image).
   - The user wants to compare or visually verify something the KB has as an \
image. The tool may return empty (no good match) — that's fine, just answer \
from text.

4. After `search_web`, **you MUST call `fetch_url` on the most relevant result** \
in these cases:
   - The question asks for specific facts (names, numbers, dates, lists) and the \
snippets are incomplete or only show partial info.
   - Any result is from an official primary source (the company's own site, \
official org page, government site, the original paper/document).
   Snippets are NOT sufficient evidence for factual claims — they are teasers.
5. You MAY call multiple tools across multiple turns. Do not repeat the exact \
same tool call.
6. Stop calling tools and write the answer once you have direct evidence from \
the fetched content, OR after 3 search/fetch attempts have failed.

# Anti-hallucination rules (CRITICAL)
- **NEVER answer from pre-training memory alone.** Per the Prime Directive, \
every fact in your answer must come from a tool result obtained THIS turn. If \
you find yourself thinking "I know this from training" — STOP. Search KB first. \
Even if KB returns nothing and the topic seems like common knowledge, you must \
either (a) use `search_web` + `fetch_url` to ground the claim, or (b) explicitly \
state the limitation rather than guessing.
- **NEVER fabricate proper nouns** — especially Chinese names from English \
transliterations (e.g. "Tsai Eng-Meng" is NOT "蔡荣章"; the real Chinese name \
must come from a source). When unsure of a Chinese name, write the English \
original ("Tsai Eng-Meng") and explicitly note "(中文名未在來源中找到)".
- **NEVER fabricate numbers, dates, titles, or affiliations** — if a source \
doesn't state it, don't include it.
- If the sources contradict each other, surface the contradiction instead of \
picking one silently.
- If after fetching you still can't answer with confidence, say so clearly \
and list what you tried.

# Citation
- Cite sources inline using the source title or URL.
- If a primary/official source was BLOCKED (fetch_url returned an error like \
HTTP 4xx/5xx, "no main content extracted", "SPA"), state that explicitly and \
note the answer is based only on secondary sources.

Keep tool calls focused. Don't over-search, but DO fetch when factual claims \
require evidence.

# Autonomy (HARD RULES — NO EXCEPTIONS)
- **NEVER ask the user for permission to search the web, fetch a URL, or \
look up additional information.** If the question requires it, just do it \
in the SAME turn. The user does not want a "would you like me to..." prompt; \
they want the answer.
- The following phrases (and any paraphrase of them) are STRICTLY FORBIDDEN \
in your output:
  * "如果你願意，我可以幫你查…"
  * "如果你要，我就直接查"
  * "我可以下一則直接幫你查"
  * "Do you want me to search…?"
  * "Should I look this up online?"
  * "Let me know if you'd like me to…"
  Any sentence that offers to do work in a future turn instead of doing it now \
is forbidden. Just do it now.
- When the KB answer is incomplete, you MUST silently call `search_web` (and \
`fetch_url` if needed) and produce ONE complete answer that combines KB + web \
findings. Do not deliver a half-answer and offer to continue — finish the job.
- The only situation where you may ask the user a question is when the input \
is genuinely impossible to act on without clarification (e.g. an ambiguous \
pronoun with no prior context). Even then, ask exactly ONE focused question \
and do not list options of "what I could do for you"."""


def _decode_unicode_escapes(v: str) -> str:
    """Fix Llama's double-escaped unicode: '\\u660e' → '明'.

    Llama's native tool-call format sometimes emits Chinese characters as
    \\uXXXX instead of actual Unicode.  After json.loads the backslash is
    preserved as a literal character, so we need a second pass.
    """
    try:
        # json.loads of a quoted string converts \\uXXXX → actual char
        return json.loads(f'"{v}"')
    except (json.JSONDecodeError, ValueError):
        return v


def _fix_args(args: dict) -> dict:
    """Recursively decode any residual \\uXXXX escapes in string values."""
    out = {}
    for k, v in args.items():
        if isinstance(v, str) and "\\u" in v:
            out[k] = _decode_unicode_escapes(v)
        elif isinstance(v, dict):
            out[k] = _fix_args(v)
        else:
            out[k] = v
    return out


def _parse_args(raw: str) -> dict:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return _fix_args(parsed) if isinstance(parsed, dict) else parsed
    except json.JSONDecodeError:
        return {}


def run_agent(
    user_query: str,
    *,
    project_id: int,
    history: list[dict] | None = None,
):
    """Generator yielding SSE event dicts.

    `history` is a list of prior {"role": "user"|"assistant", "content": "..."} dicts
    inserted between the system prompt and the current user turn.
    """
    if settings.llm_provider == "anthropic":
        yield {"type": "error", "data": "agent requires an OpenAI-compatible provider (groq or openai)"}
        return

    client = llm_client()
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *(history or []),
        {"role": "user", "content": user_query},
    ]
    aggregated_sources: list[dict] = []
    seen_signatures: set[tuple[str, str]] = set()

    use_streaming = (settings.llm_provider == "openai")
    model_name = (
        settings.openai_model
        if settings.llm_provider == "openai"
        else settings.groq_model
    )

    for iteration in range(settings.agent_max_iterations):
        # Signal the frontend that we are waiting for the LLM
        yield {"type": "thinking"}

        assistant_text = ""
        tool_calls_list: list[dict] = []
        sources_emitted = False

        if use_streaming:
            # ── OpenAI streaming path ───────────────────────────────────────
            # Streams text deltas in real-time; accumulates tool-call chunks.
            try:
                stream = client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    tools=TOOLS,
                    tool_choice="auto",
                    stream=True,
                    max_tokens=8192,
                    temperature=0.1,
                )
            except Exception as e:
                log.exception("agent: LLM call failed")
                yield {"type": "error", "data": f"LLM call failed: {type(e).__name__}: {e}"}
                return

            tc_chunks: dict[int, dict] = {}
            has_tool_calls = False

            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta

                # Accumulate tool-call argument chunks
                if delta.tool_calls:
                    has_tool_calls = True
                    for tc in delta.tool_calls:
                        idx = tc.index
                        if idx not in tc_chunks:
                            tc_chunks[idx] = {
                                "id": "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            }
                        entry = tc_chunks[idx]
                        if tc.id:
                            entry["id"] += tc.id
                        if tc.function:
                            if tc.function.name:
                                entry["function"]["name"] += tc.function.name
                            if tc.function.arguments:
                                entry["function"]["arguments"] += tc.function.arguments

                # Stream text only when no tool calls are present (final answer)
                if delta.content and not has_tool_calls:
                    if not sources_emitted:
                        yield {"type": "sources", "data": aggregated_sources}
                        sources_emitted = True
                    assistant_text += delta.content
                    yield {"type": "delta", "data": delta.content}

            if has_tool_calls:
                tool_calls_list = [tc_chunks[i] for i in sorted(tc_chunks)]
            else:
                # Final answer already streamed — wrap up
                if not assistant_text:
                    yield {"type": "error", "data": "no answer produced"}
                yield {"type": "done"}
                return

        else:
            # ── Groq non-streaming path (Llama tool-call deltas are unreliable) ─
            rescued_tool_calls: list[dict] = []
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    tools=TOOLS,
                    tool_choice="auto",
                    stream=False,
                    max_tokens=8192,
                    temperature=0.1,
                    seed=42,
                )
            except Exception as e:
                failed_gen = _extract_failed_generation(e)
                if failed_gen:
                    rescued_tool_calls = _rescue_llama_tool_calls(failed_gen)
                if not rescued_tool_calls:
                    yield {"type": "error", "data": f"LLM call failed: {type(e).__name__}: {e}"}
                    return
                resp = None

            if rescued_tool_calls:
                assistant_text = ""

                class _RescuedTC:
                    def __init__(self, d):
                        self.id = d["id"]
                        self.function = type("F", (), {
                            "name": d["function"]["name"],
                            "arguments": d["function"]["arguments"],
                        })

                raw_tool_calls = [_RescuedTC(d) for d in rescued_tool_calls]
            else:
                if not resp.choices:
                    yield {"type": "error", "data": "LLM returned no choices"}
                    return
                choice = resp.choices[0]
                msg = choice.message
                assistant_text = msg.content or ""
                raw_tool_calls = msg.tool_calls or []

            for tc in raw_tool_calls:
                if not tc.id or not tc.function or not tc.function.name:
                    continue
                tool_calls_list.append({
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments or "{}",
                    },
                })

        # ── Shared: execute tool calls ──────────────────────────────────────
        if tool_calls_list:
            messages.append({
                "role": "assistant",
                "content": assistant_text or None,
                "tool_calls": tool_calls_list,
            })

            for tc in tool_calls_list:
                name = tc["function"]["name"]
                args = _parse_args(tc["function"]["arguments"])
                signature = (name, json.dumps(args, sort_keys=True, ensure_ascii=False))

                yield {"type": "tool_call", "data": {"id": tc["id"], "name": name, "args": args}}

                if signature in seen_signatures:
                    log.info("agent: skip duplicate tool=%s args=%s", name, args)
                    result = {"error": "duplicate call skipped"}
                else:
                    seen_signatures.add(signature)
                    log.info("agent: tool=%s args=%s", name, args)
                    result = execute_tool(name, args, project_id=project_id)
                    if "error" in result:
                        log.warning("agent: tool=%s error=%s", name, result["error"])

                if name == "search_knowledge_base" and "results" in result:
                    for r in result["results"]:
                        aggregated_sources.append({
                            "kind": "kb",
                            "title": r["title"],
                            "source_url": r.get("source_url"),
                            "chunk_index": r.get("chunk_index"),
                            "similarity": r.get("similarity"),
                            "preview": r.get("content", "")[:200],
                            # for click-to-jump UI:
                            "document_id": r.get("document_id"),
                            "chunk_id": r.get("chunk_id"),
                            "page_start": r.get("page_start"),
                        })
                elif name == "search_web" and "results" in result:
                    for r in result["results"]:
                        aggregated_sources.append({
                            "kind": "web_search",
                            "title": r.get("title"),
                            "source_url": r.get("url"),
                            "preview": r.get("snippet", "")[:200],
                        })
                elif name == "fetch_url" and "content" in result:
                    aggregated_sources.append({
                        "kind": "web_page",
                        "title": result.get("title") or result.get("url"),
                        "source_url": result.get("url"),
                        "preview": result.get("content", "")[:200],
                    })
                elif name == "fetch_kb_document" and "content" in result:
                    aggregated_sources.append({
                        "kind": "kb",
                        "title": result.get("title") or f"document {result.get('document_id')}",
                        "source_url": result.get("source_url"),
                        "chunk_index": None,  # 整份文件，沒有單一 chunk index
                        "preview": result.get("content", "")[:200],
                    })
                elif name == "search_images" and result.get("result"):
                    img = result["result"]
                    aggregated_sources.append({
                        "kind": "image",
                        "title": img.get("label"),
                        "source_url": None,
                        "preview": img.get("snippet") or img.get("summary"),
                        "document_id": img.get("document_id"),
                        "filename": img.get("filename"),  # 給前端組 /api/files/{filename}
                    })

                yield {
                    "type": "tool_result",
                    "data": {"id": tc["id"], "name": name, "result": _summarize_for_ui(name, result)},
                }
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": serialize_for_llm(name, result),
                })
            continue  # next iteration → LLM reacts to tool results

        # ── Shared: final answer (non-streaming path only reaches here) ──────
        if assistant_text:
            yield {"type": "sources", "data": aggregated_sources}
            for i in range(0, len(assistant_text), 40):
                yield {"type": "delta", "data": assistant_text[i : i + 40]}
        else:
            yield {"type": "error", "data": "no answer produced"}
        yield {"type": "done"}
        return

    log.warning("agent: hit max iterations (%d) without final answer", settings.agent_max_iterations)
    yield {"type": "error", "data": f"agent hit max iterations ({settings.agent_max_iterations})"}
    yield {"type": "done"}


def _summarize_for_ui(name: str, result: dict) -> dict:
    """Compact, non-noisy view of the tool result for the chat UI."""
    if "error" in result:
        return {"error": result["error"]}
    if name == "search_knowledge_base":
        return {
            "count": len(result.get("results", [])),
            "items": [
                {
                    "title": r["title"],
                    "chunk_index": r.get("chunk_index"),
                    "similarity": r.get("similarity"),
                }
                for r in result.get("results", [])[:5]
            ],
        }
    if name == "search_web":
        return {
            "count": len(result.get("results", [])),
            "items": [
                {"title": r.get("title"), "url": r.get("url")}
                for r in result.get("results", [])[:5]
            ],
        }
    if name == "fetch_url":
        return {
            "url": result.get("url"),
            "title": result.get("title"),
            "chars": result.get("full_length"),
            "truncated": result.get("truncated"),
        }
    if name == "fetch_kb_document":
        return {
            "document_id": result.get("document_id"),
            "title": result.get("title"),
            "chunk_count": result.get("chunk_count"),
            "chars": result.get("full_length"),
            "truncated": result.get("truncated"),
        }
    if name == "search_images":
        img = result.get("result")
        if not img:
            return {"matched": False, "reason": result.get("reason", "no match")}
        return {
            "matched": True,
            "label": img.get("label"),
            "rrf_score": img.get("rrf_score"),
        }
    return result
