"use client";

import { useCallback, useEffect, useRef, useState } from "react";

const API = process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000";

// 範例問題池：在空對話時隨機顯示幾題，點擊後填入輸入框。
// 使用者可以透過 UI 自行新增 / 修改 / 刪除，存放在 localStorage。
const SUGGESTION_POOL_KEY = "suggestionPool.v1";

const DEFAULT_SUGGESTION_POOL: string[] = [
  "請幫我總結目前知識庫裡文件的重點",
  "這份文件的核心論點是什麼？",
  "比較不同文件中對同一主題的描述差異",
  "知識庫裡涵蓋了哪些主題？",
  "解釋 RAG 的運作流程",
  "Reranker 在檢索流程中的作用是什麼？",
  "Vector search 與 keyword search 的差異",
  "什麼情況下需要重新切分文件 (re-chunking)？",
  "Embedding model 該如何挑選？",
  "Agent 的 tool calling 是怎麼運作的？",
  "幫我列出文件裡提到的關鍵技術名詞",
  "最近在 LLM 領域有哪些值得關注的進展？",
  "Chunk size 與 overlap 設定的取捨原則",
  "為什麼 RAG 有時候會檢索到不相關的內容？",
  "如何評估一套 RAG 系統的檢索品質？",
  "SSE 串流回覆和一次性回覆的差別",
  "如何降低 LLM 的 hallucination？",
  "多輪對話 history 應該保留多少 token？",
  "Vector index 中 HNSW 與 IVF 的差異",
  "Tavily、Serper、Brave Search 等網路搜尋 API 怎麼選？",
];

function loadSuggestionPool(): string[] {
  if (typeof window === "undefined") return DEFAULT_SUGGESTION_POOL;
  try {
    const raw = localStorage.getItem(SUGGESTION_POOL_KEY);
    if (!raw) return DEFAULT_SUGGESTION_POOL;
    const arr = JSON.parse(raw);
    if (Array.isArray(arr) && arr.every((x) => typeof x === "string")) {
      return arr.length > 0 ? arr : DEFAULT_SUGGESTION_POOL;
    }
  } catch {
    /* fall through to default */
  }
  return DEFAULT_SUGGESTION_POOL;
}

function saveSuggestionPool(pool: string[]): void {
  if (typeof window === "undefined") return;
  localStorage.setItem(SUGGESTION_POOL_KEY, JSON.stringify(pool));
}

function pickSuggestions(pool: string[], n: number): string[] {
  // Fisher-Yates shuffle，避免 sort-based shuffle 的偏差
  const arr = [...pool];
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr.slice(0, n);
}

type Doc = {
  id: number;
  filename: string;
  title: string | null;
  source_type: string;
  source_url: string | null;
  created_at: string;
  chunk_count: number;
  chunk_size?: number | null;
  chunk_overlap?: number | null;
  summary?: string | null;
};

type AppSettings = {
  chunk_size: number;
  chunk_overlap: number;
  top_k: number;
  reranker_enabled: boolean;
  reranker_model: string;
  reranker_fetch_k: number;
  embedding_model: string;
  llm_provider: string;
  llm_model: string;        // active model for current provider
  groq_model: string;       // legacy — backend kept for backward compat
};

type Project = {
  id: number;
  name: string;
  description: string | null;
  created_at: string;
  doc_count: number;
  chunk_count: number;
};

type Source = {
  index?: number;
  document_id?: number;
  chunk_id?: number;          // for click-to-jump UI
  page_start?: number | null; // PDF only
  filename?: string;          // disk filename — used to build /api/files/{filename} for image kind
  chunk_index?: number;
  similarity?: number;
  title?: string | null;
  source_type?: string;
  source_url?: string | null;
  preview?: string;
  kind?: "kb" | "web_search" | "web_page" | "image";
};

type ContextChunk = {
  id: number;
  chunk_index: number;
  content: string;
  page_start: number | null;
};

type ChunkContext = {
  document: {
    id: number;
    title: string | null;
    filename: string;
    source_type: string;
    source_url: string | null;
    chunk_count: number;
  };
  anchor_chunk_id: number;
  anchor_chunk_index: number;
  anchor_page_start: number | null;
  chunks: ContextChunk[];
};

type AgentStep = {
  id: string;
  name: string;
  args: Record<string, unknown>;
  result?: Record<string, unknown>;
  startedAt?: number;
  endedAt?: number;
};

type ActivityEntry = {
  id: string;
  // "query" for the overall request, otherwise the tool name
  kind: "query" | "tool";
  name: string;
  args?: Record<string, unknown>;
  result?: Record<string, unknown>;
  startedAt: number;
  endedAt?: number;
  status: "running" | "done" | "error";
  errorMsg?: string;
};

type Turn = {
  role: "user" | "assistant";
  text: string;
  sources?: Source[];
  steps?: AgentStep[];
  thinking?: boolean;            // LLM 正在處理，尚未輸出任何內容
  message_id?: number;           // assistant message DB id (for feedback)
  feedback_rating?: 1 | -1 | null;
};

type Conversation = {
  id: string;
  msg_count: number;
  last_at: string | null;
  preview: string | null;
  title: string | null;       // user-set custom title (overrides preview when present)
  pinned: boolean;
};

type ProbeStage = {
  name: string;
  ok: boolean;
  status_code?: number;
  content_type?: string;
  content_length?: number;
  final_url?: string;
  title?: string | null;
  text_length?: number;
  preview?: string;
  error?: string;
};

type ProbeResult = {
  url: string;
  stages: ProbeStage[];
};

const TOOL_LABELS: Record<string, { icon: string; label: string }> = {
  search_knowledge_base: { icon: "📚", label: "Searching knowledge base" },
  search_web: { icon: "🌐", label: "Searching web" },
  fetch_url: { icon: "📄", label: "Fetching page" },
};

function AgentStepsView({ steps, active }: { steps: AgentStep[]; active: boolean }) {
  return (
    <div className="space-y-1.5">
      {steps.map((s, i) => {
        const label = TOOL_LABELS[s.name] ?? { icon: "🔧", label: s.name };
        const inProgress = active && !s.result && i === steps.length - 1;
        const argSummary = renderArgs(s.args);
        const resultSummary = s.result ? renderResult(s.name, s.result) : null;
        return (
          <details
            key={s.id}
            className="rounded border border-zinc-200 bg-zinc-50 p-2 text-xs dark:border-zinc-800 dark:bg-zinc-950"
          >
            <summary className="cursor-pointer">
              <span className="mr-1">{label.icon}</span>
              <span className="font-medium">{label.label}</span>
              {inProgress && <span className="ml-2 text-zinc-500">…</span>}
              {argSummary && (
                <span className="ml-2 text-zinc-500">{argSummary}</span>
              )}
              {resultSummary && (
                <span className="ml-2 text-zinc-500">→ {resultSummary}</span>
              )}
            </summary>
            <pre className="mt-2 max-h-48 overflow-auto whitespace-pre-wrap break-all text-[11px] text-zinc-600 dark:text-zinc-400">
              {JSON.stringify({ args: s.args, result: s.result }, null, 2)}
            </pre>
          </details>
        );
      })}
    </div>
  );
}

function renderArgs(args: Record<string, unknown>): string {
  if ("query" in args) return `"${String(args.query)}"`;
  if ("url" in args) return String(args.url);
  return "";
}

function renderResult(name: string, result: Record<string, unknown>): string {
  if ("error" in result) return `error: ${String(result.error)}`;
  if (name === "search_knowledge_base" || name === "search_web") {
    return `${result.count ?? 0} results`;
  }
  if (name === "fetch_url") {
    const chars = result.chars ?? 0;
    return `${chars} chars`;
  }
  return "";
}

function ImageAttachments({ items }: { items: Source[] }) {
  if (items.length === 0) return null;
  return (
    <div className="space-y-2">
      {items.map((s, i) => {
        const label = s.title || s.filename || "(image)";
        return (
          <div
            key={i}
            className="overflow-hidden rounded-lg border border-zinc-200 bg-white dark:border-zinc-700 dark:bg-zinc-900"
          >
            <a
              href={`${API}/api/files/${s.filename}`}
              target="_blank"
              rel="noreferrer"
              className="block"
              title="點擊看原圖"
            >
              <img
                src={`${API}/api/files/${s.filename}`}
                alt={label}
                className="block h-auto max-h-[480px] w-full bg-zinc-50 object-contain dark:bg-zinc-950"
                loading="lazy"
              />
            </a>
            <div className="border-t border-zinc-200 px-3 py-2 dark:border-zinc-700">
              <div className="flex items-center gap-1.5">
                <span className="rounded bg-purple-100 px-1.5 py-0.5 text-[10px] font-medium text-purple-700 dark:bg-purple-900/40 dark:text-purple-300">
                  image
                </span>
                <span className="truncate text-xs font-medium" title={label}>
                  {label}
                </span>
              </div>
              {s.preview && (
                <p className="mt-1 line-clamp-2 text-[11px] text-zinc-600 dark:text-zinc-400">
                  {s.preview}…
                </p>
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
}


function SourcesView({
  sources,
  onPickKbChunk,
}: {
  sources: Source[];
  onPickKbChunk: (chunkId: number) => void;
}) {
  // image sources 已透過 <ImageAttachments> 大張顯示在答案下方，這裡只列文字 sources
  const textSources = sources.filter((s) => s.kind !== "image");
  if (textSources.length === 0) return null;
  return (
    <details className="rounded border border-zinc-200 bg-zinc-50 p-2 text-xs dark:border-zinc-800 dark:bg-zinc-950">
      <summary className="cursor-pointer text-zinc-500">
        {textSources.length} sources
      </summary>
      <ul className="mt-2 space-y-2">
        {textSources.map((s, i) => {
          const kindBadge =
            s.kind === "web_search"
              ? "search"
              : s.kind === "web_page"
              ? "web"
              : s.kind === "image"
              ? "image"
              : s.kind === "kb"
              ? "kb"
              : s.source_type;
          const label = s.title || s.filename || s.source_url || "(untitled)";
          const isClickableKb = s.kind === "kb" && typeof s.chunk_id === "number";
          // Image source: render thumbnail inline (the agent only surfaces the most relevant one)
          if (s.kind === "image" && s.filename) {
            return (
              <li key={i} className="space-y-1">
                <div className="font-medium">
                  <span className="mr-1.5 inline-block rounded bg-purple-100 px-1.5 py-0.5 text-[10px] font-medium text-purple-700 dark:bg-purple-900/40 dark:text-purple-300">
                    image
                  </span>
                  <span>{label}</span>
                </div>
                <a
                  href={`${API}/api/files/${s.filename}`}
                  target="_blank"
                  rel="noreferrer"
                  className="block max-w-md overflow-hidden rounded border border-zinc-200 hover:border-zinc-400 dark:border-zinc-700"
                >
                  <img
                    src={`${API}/api/files/${s.filename}`}
                    alt={label}
                    className="block h-auto w-full"
                    loading="lazy"
                  />
                </a>
                {s.preview && (
                  <div className="text-zinc-600 dark:text-zinc-400">{s.preview}…</div>
                )}
              </li>
            );
          }
          return (
            <li key={i} className="space-y-1">
              <div className="font-medium">
                {kindBadge && (
                  <span className="mr-1.5 inline-block rounded bg-zinc-200 px-1.5 py-0.5 text-[10px] font-medium text-zinc-700 dark:bg-zinc-800 dark:text-zinc-300">
                    {kindBadge}
                  </span>
                )}
                {isClickableKb ? (
                  <button
                    type="button"
                    onClick={() => onPickKbChunk(s.chunk_id!)}
                    className="text-blue-600 hover:underline dark:text-blue-400"
                    title="點擊查看完整段落與前後文"
                  >
                    {label}
                  </button>
                ) : s.source_url ? (
                  <a
                    href={s.source_url}
                    target="_blank"
                    rel="noreferrer"
                    className="text-blue-600 hover:underline dark:text-blue-400"
                  >
                    {label}
                  </a>
                ) : (
                  <span>{label}</span>
                )}
                {s.chunk_index !== undefined && (
                  <span className="ml-1 text-zinc-500">
                    · chunk {s.chunk_index}
                    {s.page_start ? ` · p.${s.page_start}` : ""}
                    {s.similarity !== undefined && ` · sim ${s.similarity.toFixed(3)}`}
                  </span>
                )}
              </div>
              {s.preview && (
                <div className="text-zinc-600 dark:text-zinc-400">{s.preview}…</div>
              )}
            </li>
          );
        })}
      </ul>
    </details>
  );
}


function AssistantActions({
  text,
  isLastTurn,
  streaming,
  feedbackRating,
  hasMessageId,
  onRegenerate,
  onFeedback,
}: {
  text: string;
  isLastTurn: boolean;
  streaming: boolean;
  feedbackRating: 1 | -1 | null | undefined;
  hasMessageId: boolean;
  onRegenerate: () => void;
  onFeedback: (rating: 1 | -1) => void;
}) {
  const [copied, setCopied] = useState(false);
  async function copy() {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch { /* ignore — clipboard blocked */ }
  }
  const upActive = feedbackRating === 1;
  const downActive = feedbackRating === -1;
  const cls = "rounded px-1.5 py-0.5 hover:bg-zinc-100 hover:text-zinc-700 dark:hover:bg-zinc-800 dark:hover:text-zinc-200";
  const activeCls = " bg-zinc-200 text-zinc-900 dark:bg-zinc-700 dark:text-zinc-100";
  return (
    <div className="flex items-center gap-1 text-xs text-zinc-400">
      <button type="button" onClick={copy} className={cls} title="複製答案">
        {copied ? "✓ 已複製" : "📋 複製"}
      </button>
      {hasMessageId && (
        <>
          <button
            type="button"
            onClick={() => onFeedback(1)}
            className={cls + (upActive ? activeCls : "")}
            title={upActive ? "取消讚" : "讚（這個答案很好）"}
          >
            {upActive ? "👍" : "👍"}
          </button>
          <button
            type="button"
            onClick={() => onFeedback(-1)}
            className={cls + (downActive ? activeCls : "")}
            title={downActive ? "取消倒讚" : "倒讚（這個答案有問題）"}
          >
            👎
          </button>
        </>
      )}
      {isLastTurn && !streaming && (
        <button
          type="button"
          onClick={onRegenerate}
          className={cls}
          title="重新生成回答"
        >
          ↻ 重新生成
        </button>
      )}
    </div>
  );
}


function CitationModal({
  ctx,
  loading,
  onClose,
  onJump,
}: {
  ctx: ChunkContext | null;
  loading: boolean;
  onClose: () => void;
  onJump: (chunkId: number) => void;
}) {
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4"
      onClick={onClose}
    >
      <div
        className="flex max-h-[85vh] w-full max-w-3xl flex-col rounded-lg bg-white shadow-xl dark:bg-zinc-900"
        onClick={(e) => e.stopPropagation()}
      >
        {/* header */}
        <div className="flex items-start justify-between gap-4 border-b border-zinc-200 px-5 py-3 dark:border-zinc-800">
          <div className="min-w-0 flex-1">
            <h2 className="truncate text-base font-semibold">
              {loading ? "Loading…" : ctx?.document.title || ctx?.document.filename || "Citation"}
            </h2>
            {ctx && (
              <p className="text-xs text-zinc-500">
                {ctx.document.source_type} ·
                {" "}chunk {ctx.anchor_chunk_index + 1} / {ctx.document.chunk_count}
                {ctx.anchor_page_start ? ` · p.${ctx.anchor_page_start}` : ""}
                {ctx.document.source_url && (
                  <>
                    {" · "}
                    <a
                      href={ctx.document.source_url}
                      target="_blank"
                      rel="noreferrer"
                      className="text-blue-600 hover:underline dark:text-blue-400"
                    >
                      原始連結 ↗
                    </a>
                  </>
                )}
              </p>
            )}
          </div>
          <button
            type="button"
            onClick={onClose}
            className="shrink-0 text-2xl text-zinc-400 hover:text-zinc-700 dark:hover:text-zinc-200"
            title="關閉"
          >
            ×
          </button>
        </div>

        {/* body */}
        <div className="flex-1 space-y-3 overflow-y-auto p-5">
          {loading && <p className="text-sm text-zinc-500">讀取中…</p>}
          {ctx && ctx.chunks.map((c) => {
            const isAnchor = c.id === ctx.anchor_chunk_id;
            return (
              <div
                key={c.id}
                className={
                  "rounded border p-3 text-sm whitespace-pre-wrap " +
                  (isAnchor
                    ? "border-blue-400 bg-blue-50 dark:border-blue-600 dark:bg-blue-950/30"
                    : "border-zinc-200 bg-zinc-50 dark:border-zinc-800 dark:bg-zinc-950")
                }
              >
                <div className="mb-1 flex items-center justify-between text-xs text-zinc-500">
                  <span>
                    chunk {c.chunk_index + 1}
                    {c.page_start ? ` · p.${c.page_start}` : ""}
                    {isAnchor && <span className="ml-2 font-medium text-blue-700 dark:text-blue-300">← 引文</span>}
                  </span>
                </div>
                <div className="text-zinc-800 dark:text-zinc-200">{c.content}</div>
              </div>
            );
          })}
        </div>

        {/* footer: prev/next */}
        {ctx && (
          <div className="flex items-center justify-between gap-2 border-t border-zinc-200 px-5 py-3 dark:border-zinc-800">
            <button
              type="button"
              disabled={ctx.anchor_chunk_index === 0 || loading}
              onClick={() => onJump(ctx.chunks.find((c) => c.chunk_index === ctx.anchor_chunk_index - 1)?.id ?? -1)}
              className="rounded border border-zinc-300 px-3 py-1.5 text-xs disabled:opacity-40 dark:border-zinc-700"
            >
              ← 前一段
            </button>
            <span className="text-xs text-zinc-500">
              ESC 或點背景關閉
            </span>
            <button
              type="button"
              disabled={ctx.anchor_chunk_index >= ctx.document.chunk_count - 1 || loading}
              onClick={() => onJump(ctx.chunks.find((c) => c.chunk_index === ctx.anchor_chunk_index + 1)?.id ?? -1)}
              className="rounded border border-zinc-300 px-3 py-1.5 text-xs disabled:opacity-40 dark:border-zinc-700"
            >
              下一段 →
            </button>
          </div>
        )}
      </div>
    </div>
  );
}

function fmtDuration(ms: number): string {
  if (ms < 1000) return `${ms}ms`;
  return `${(ms / 1000).toFixed(2)}s`;
}

function fmtTime(ts: number): string {
  const d = new Date(ts);
  return d.toLocaleTimeString("en-GB", { hour12: false }) +
    "." + String(d.getMilliseconds()).padStart(3, "0");
}

function ActivityPanel({
  entries,
  now,
  streaming,
}: {
  entries: ActivityEntry[];
  now: number;
  streaming: boolean;
}) {
  return (
    <div className="flex h-full flex-col rounded-lg border border-zinc-200 bg-white dark:border-zinc-800 dark:bg-zinc-900">
      <div className="flex items-center justify-between border-b border-zinc-200 px-4 py-2 dark:border-zinc-800">
        <h2 className="text-sm font-medium">Activity</h2>
        <span className="text-xs text-zinc-500">
          {streaming ? "● live" : entries.length === 0 ? "idle" : "done"}
        </span>
      </div>
      <div className="flex-1 space-y-2 overflow-y-auto p-3 text-xs">
        {entries.length === 0 ? (
          <p className="text-zinc-500">No activity yet. Ask a question to see steps execute.</p>
        ) : (
          entries.map((e) => {
            const dur = (e.endedAt ?? now) - e.startedAt;
            const statusColor =
              e.status === "running"
                ? "text-blue-600 dark:text-blue-400"
                : e.status === "error"
                ? "text-red-600 dark:text-red-400"
                : "text-green-600 dark:text-green-400";
            const statusGlyph =
              e.status === "running" ? "●" : e.status === "error" ? "✗" : "✓";
            const tool = e.kind === "tool" ? TOOL_LABELS[e.name] : null;
            const label = tool ? `${tool.icon} ${tool.label}` :
              e.kind === "query" ? "💬 Query" : `🔧 ${e.name}`;
            const argSummary = e.args ? renderArgs(e.args) : "";
            const resultSummary =
              e.kind === "tool" && e.result ? renderResult(e.name, e.result) : null;
            return (
              <div
                key={e.id}
                className="rounded border border-zinc-200 bg-zinc-50 p-2 dark:border-zinc-800 dark:bg-zinc-950"
              >
                <div className="flex items-baseline justify-between gap-2">
                  <div className="min-w-0 flex-1">
                    <span className={`mr-1 font-mono ${statusColor}`}>{statusGlyph}</span>
                    <span className="font-medium">{label}</span>
                  </div>
                  <span className="shrink-0 font-mono text-zinc-500">
                    {fmtDuration(dur)}
                  </span>
                </div>
                <div className="mt-0.5 font-mono text-[10px] text-zinc-500">
                  {fmtTime(e.startedAt)}
                  {e.endedAt && ` → ${fmtTime(e.endedAt)}`}
                </div>
                {argSummary && (
                  <div className="mt-1 break-all text-zinc-600 dark:text-zinc-400">
                    {argSummary}
                  </div>
                )}
                {resultSummary && (
                  <div className="mt-0.5 text-zinc-600 dark:text-zinc-400">
                    → {resultSummary}
                  </div>
                )}
                {e.errorMsg && (
                  <div className="mt-1 break-all text-red-600 dark:text-red-400">
                    {e.errorMsg}
                  </div>
                )}
                {e.result && (
                  <details className="mt-1">
                    <summary className="cursor-pointer text-zinc-500">raw</summary>
                    <pre className="mt-1 max-h-40 overflow-auto whitespace-pre-wrap break-all text-[10px] text-zinc-600 dark:text-zinc-400">
                      {JSON.stringify(e.result, null, 2)}
                    </pre>
                  </details>
                )}
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}

function ProbeResultView({ result }: { result: ProbeResult }) {
  const fetchStage = result.stages.find((s) => s.name === "fetch");
  const extractStage = result.stages.find((s) => s.name === "extract");
  return (
    <div className="space-y-1.5 rounded border border-zinc-200 bg-zinc-50 p-2 text-xs dark:border-zinc-800 dark:bg-zinc-950">
      {fetchStage && (
        <div>
          <span
            className={
              fetchStage.ok
                ? "font-medium text-green-600 dark:text-green-400"
                : "font-medium text-red-600 dark:text-red-400"
            }
          >
            {fetchStage.ok ? "✓" : "✗"} Fetch
          </span>{" "}
          {fetchStage.ok ? (
            <span className="text-zinc-500">
              HTTP {fetchStage.status_code} ·{" "}
              {((fetchStage.content_length ?? 0) / 1024).toFixed(1)}KB ·{" "}
              {fetchStage.content_type?.split(";")[0]}
            </span>
          ) : (
            <span className="break-all text-zinc-600 dark:text-zinc-400">
              {fetchStage.error}
            </span>
          )}
        </div>
      )}
      {extractStage && (
        <div>
          <span
            className={
              extractStage.ok
                ? "font-medium text-green-600 dark:text-green-400"
                : "font-medium text-red-600 dark:text-red-400"
            }
          >
            {extractStage.ok ? "✓" : "✗"} Extract
          </span>{" "}
          {extractStage.ok ? (
            <span className="text-zinc-500">
              {extractStage.title ? `"${extractStage.title}"` : "(no title)"} ·{" "}
              {extractStage.text_length} chars
            </span>
          ) : (
            <span className="break-all text-zinc-600 dark:text-zinc-400">
              {extractStage.error}
            </span>
          )}
        </div>
      )}
      {extractStage?.preview && (
        <details className="pt-1">
          <summary className="cursor-pointer text-zinc-500">preview</summary>
          <p className="mt-1 max-h-32 overflow-y-auto whitespace-pre-wrap text-zinc-600 dark:text-zinc-400">
            {extractStage.preview}…
          </p>
        </details>
      )}
    </div>
  );
}

function SuggestionManager({
  pool,
  onSave,
  onClose,
}: {
  pool: string[];
  onSave: (next: string[]) => void;
  onClose: () => void;
}) {
  // 編輯時用 local state，按「儲存」才寫回，按「取消」直接丟掉
  const [draft, setDraft] = useState<string[]>(pool);

  function updateAt(i: number, value: string) {
    setDraft((arr) => arr.map((v, idx) => (idx === i ? value : v)));
  }
  function removeAt(i: number) {
    setDraft((arr) => arr.filter((_, idx) => idx !== i));
  }
  function addNew() {
    setDraft((arr) => [...arr, ""]);
  }
  function resetDefault() {
    if (confirm("確定要重設為預設範例嗎？目前的修改會被清掉。")) {
      setDraft(DEFAULT_SUGGESTION_POOL);
    }
  }
  function save() {
    // 過濾掉空字串和重複項
    const cleaned = Array.from(
      new Set(draft.map((s) => s.trim()).filter((s) => s.length > 0))
    );
    onSave(cleaned);
    onClose();
  }

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4"
      onClick={onClose}
    >
      <div
        className="flex max-h-[85vh] w-full max-w-xl flex-col rounded-lg bg-white shadow-xl dark:bg-zinc-900"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-zinc-200 px-5 py-3 dark:border-zinc-800">
          <h2 className="text-base font-semibold">管理範例問題</h2>
          <span className="text-xs text-zinc-500">{draft.length} 題</span>
        </div>

        <div className="flex-1 space-y-2 overflow-y-auto p-5">
          {draft.length === 0 && (
            <p className="text-center text-sm text-zinc-500">
              尚無範例問題。點下方「新增」開始加入。
            </p>
          )}
          {draft.map((q, i) => (
            <div key={i} className="flex gap-2">
              <span className="w-6 pt-2 text-right text-xs text-zinc-400">{i + 1}.</span>
              <input
                value={q}
                onChange={(e) => updateAt(i, e.target.value)}
                placeholder="輸入範例問題…"
                className="flex-1 rounded border border-zinc-300 bg-white px-3 py-2 text-sm dark:border-zinc-700 dark:bg-zinc-950"
              />
              <button
                type="button"
                onClick={() => removeAt(i)}
                className="rounded border border-zinc-300 px-2 text-xs text-zinc-600 hover:border-red-400 hover:text-red-600 dark:border-zinc-700 dark:text-zinc-400 dark:hover:border-red-500 dark:hover:text-red-400"
                title="刪除"
              >
                ✕
              </button>
            </div>
          ))}
        </div>

        <div className="flex items-center justify-between gap-2 border-t border-zinc-200 px-5 py-3 dark:border-zinc-800">
          <div className="flex gap-2">
            <button
              type="button"
              onClick={addNew}
              className="rounded border border-zinc-300 bg-white px-3 py-1.5 text-xs hover:bg-zinc-50 dark:border-zinc-700 dark:bg-zinc-900 dark:hover:bg-zinc-800"
            >
              + 新增
            </button>
            <button
              type="button"
              onClick={resetDefault}
              className="rounded border border-zinc-300 bg-white px-3 py-1.5 text-xs text-zinc-600 hover:bg-zinc-50 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-400 dark:hover:bg-zinc-800"
            >
              重設為預設
            </button>
          </div>
          <div className="flex gap-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded px-3 py-1.5 text-xs text-zinc-600 hover:bg-zinc-100 dark:text-zinc-400 dark:hover:bg-zinc-800"
            >
              取消
            </button>
            <button
              type="button"
              onClick={save}
              className="rounded bg-zinc-900 px-4 py-1.5 text-xs text-white hover:bg-zinc-800 dark:bg-zinc-100 dark:text-zinc-900 dark:hover:bg-zinc-200"
            >
              儲存
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

export default function Home() {
  const [projects, setProjects] = useState<Project[]>([]);
  const [currentProjectId, setCurrentProjectId] = useState<number | null>(null);
  const [creatingProject, setCreatingProject] = useState(false);
  const [docs, setDocs] = useState<Doc[]>([]);
  const [uploading, setUploading] = useState(false);
  const [uploadMsg, setUploadMsg] = useState<string | null>(null);
  const [urlInput, setUrlInput] = useState("");
  const [ingesting, setIngesting] = useState(false);
  const [ingestMsg, setIngestMsg] = useState<string | null>(null);
  const [probing, setProbing] = useState(false);
  const [probeResult, setProbeResult] = useState<ProbeResult | null>(null);
  const [query, setQuery] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [streaming, setStreaming] = useState(false);
  // Start empty; useEffect below hydrates from localStorage after mount so
  // SSR doesn't lock us into a server-generated UUID that overrides storage.
  const [conversationId, setConversationId] = useState<string>("");
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [appSettings, setAppSettings] = useState<AppSettings | null>(null);
  const [citationStats, setCitationStats] = useState<{ id: number; label: string; source_type: string; citation_count: number }[]>([]);
  const [rechunking, setRechunking] = useState(false);
  const [backfilling, setBackfilling] = useState(false);
  const [backfillMsg, setBackfillMsg] = useState<string | null>(null);
  const [rechunkMsg, setRechunkMsg] = useState<string | null>(null);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [activity, setActivity] = useState<ActivityEntry[]>([]);
  const [now, setNow] = useState(() => Date.now());
  // 範例問題：先空陣列以避免 SSR hydration mismatch，掛載後才在 client 端讀 localStorage 並隨機挑選
  const [suggestionPool, setSuggestionPool] = useState<string[]>([]);
  const [suggestions, setSuggestions] = useState<string[]>([]);
  const [showSuggestionManager, setShowSuggestionManager] = useState(false);
  // Citation modal — clicked KB source → fetch chunk + neighbors → render
  const [citation, setCitation] = useState<ChunkContext | null>(null);
  const [citationLoading, setCitationLoading] = useState(false);
  const [citationOpen, setCitationOpen] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const pool = loadSuggestionPool();
    setSuggestionPool(pool);
    setSuggestions(pickSuggestions(pool, 4));
  }, []);

  // 使用者編輯完池子之後：存到 localStorage 並重新隨機挑一輪 chips
  const persistSuggestionPool = useCallback((next: string[]) => {
    setSuggestionPool(next);
    saveSuggestionPool(next);
    setSuggestions(pickSuggestions(next, 4));
  }, []);

  // 匯出當前對話為 Markdown，下載 .md 檔
  const exportConversation = useCallback(() => {
    if (turns.length === 0) return;
    const lines: string[] = [];
    const ts = new Date().toISOString().slice(0, 19).replace("T", " ");
    lines.push(`# 對話匯出`);
    lines.push(`> 時間：${ts}　·　Conversation ID：${conversationId}`);
    lines.push("");
    let qNum = 0;
    turns.forEach((t) => {
      if (t.role === "user") {
        qNum += 1;
        lines.push(`## Q${qNum}：${t.text.replace(/\n+/g, " ").slice(0, 120)}`);
        lines.push("");
        lines.push(t.text);
        lines.push("");
      } else {
        const ratingTag =
          t.feedback_rating === 1 ? "👍 " :
          t.feedback_rating === -1 ? "👎 " : "";
        lines.push(`### ${ratingTag}回答`);
        lines.push("");
        lines.push(t.text);
        lines.push("");
        if (t.sources && t.sources.length > 0) {
          lines.push("#### 來源");
          t.sources.forEach((s, idx) => {
            const label = s.title || s.filename || s.source_url || "(untitled)";
            const meta: string[] = [];
            if (s.source_type) meta.push(s.source_type);
            if (typeof s.chunk_index === "number") meta.push(`chunk ${s.chunk_index}`);
            if (s.page_start) meta.push(`p.${s.page_start}`);
            const url = s.source_url ? ` <${s.source_url}>` : "";
            lines.push(`${idx + 1}. **${label}**${url}` + (meta.length ? `  *(${meta.join(" · ")})*` : ""));
            if (s.preview) lines.push(`   > ${s.preview.replace(/\n+/g, " ")}`);
          });
          lines.push("");
        }
      }
    });
    const blob = new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const safeFn = `conversation_${ts.replace(/[: ]/g, "-")}.md`;
    a.href = url;
    a.download = safeFn;
    a.click();
    URL.revokeObjectURL(url);
  }, [turns, conversationId]);

  // 👍 / 👎：對某 assistant message 設評價（再按一次同樣的可清除）
  const setFeedback = useCallback(async (turnIndex: number, rating: 1 | -1) => {
    const t = turns[turnIndex];
    if (!t || !t.message_id) return;
    const newRating = t.feedback_rating === rating ? 0 : rating;
    // optimistic update
    setTurns((prev) => {
      const copy = [...prev];
      copy[turnIndex] = { ...copy[turnIndex], feedback_rating: newRating === 0 ? null : (newRating as 1 | -1) };
      return copy;
    });
    try {
      await fetch(`${API}/api/messages/${t.message_id}/feedback`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ rating: newRating }),
      });
    } catch { /* ignore */ }
  }, [turns]);

  // Citation modal: 點擊 KB source 後抓 chunk 全文 + 前後鄰居
  const openCitation = useCallback(async (chunkId: number) => {
    setCitationOpen(true);
    setCitationLoading(true);
    setCitation(null);
    try {
      const r = await fetch(`${API}/api/chunks/${chunkId}/context?neighbors=2`);
      if (r.ok) {
        setCitation(await r.json());
      }
    } catch { /* ignore */ }
    finally {
      setCitationLoading(false);
    }
  }, []);

  // ESC 關閉 modal
  useEffect(() => {
    if (!citationOpen) return;
    const handler = (e: KeyboardEvent) => { if (e.key === "Escape") setCitationOpen(false); };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [citationOpen]);

  const refreshSettings = useCallback(async () => {
    try {
      const r = await fetch(`${API}/api/settings`);
      if (r.ok) setAppSettings(await r.json());
    } catch { /* ignore */ }
  }, []);

  async function refreshProjects() {
    try {
      const r = await fetch(`${API}/api/projects`);
      if (!r.ok) {
        setBackendError(`Backend returned ${r.status}`);
        return;
      }
      const list: Project[] = await r.json();
      setProjects(list);
      setBackendError(null);
      if (currentProjectId === null && list.length > 0) {
        const stored = Number(localStorage.getItem("currentProjectId"));
        const initial = list.find((p) => p.id === stored)?.id ?? list[0].id;
        setCurrentProjectId(initial);
      }
    } catch (err: unknown) {
      setBackendError(
        `Cannot reach backend at ${API} — start it with: ` +
        `cd backend && .venv/bin/uvicorn app.main:app --reload`
      );
    }
  }

  async function refreshDocs() {
    if (currentProjectId === null) return;
    try {
      const r = await fetch(`${API}/api/documents?project_id=${currentProjectId}`);
      if (r.ok) setDocs(await r.json());
    } catch {
      // ignore
    }
  }

  const refreshCitationStats = useCallback(async (projectId: number) => {
    try {
      const r = await fetch(`${API}/api/projects/${projectId}/citation_stats?limit=8`);
      if (r.ok) setCitationStats(await r.json());
    } catch { /* ignore */ }
  }, []);

  const refreshConversations = useCallback(async () => {
    try {
      const r = await fetch(`${API}/api/conversations`);
      if (!r.ok) return;
      const list: Conversation[] = await r.json();
      // Defensive sort: pinned first, then last_at DESC.
      list.sort((a, b) => {
        if (a.pinned !== b.pinned) return a.pinned ? -1 : 1;
        const ta = a.last_at ? Date.parse(a.last_at) : 0;
        const tb = b.last_at ? Date.parse(b.last_at) : 0;
        return tb - ta;
      });
      setConversations(list);
    } catch {
      // ignore
    }
  }, []);

  const loadConversation = useCallback(async (id: string) => {
    try {
      const r = await fetch(`${API}/api/conversations/${id}/messages`);
      if (!r.ok) return;
      const msgs: Array<{
        id: number;
        role: string;
        content: string;
        feedback_rating: 1 | -1 | null;
      }> = await r.json();
      setTurns(
        msgs.map((m): Turn => ({
          role: m.role === "assistant" ? "assistant" : "user",
          text: m.content,
          message_id: m.id,
          feedback_rating: m.feedback_rating ?? null,
        }))
      );
    } catch {
      // ignore — leave the chat empty
    }
  }, []);

  useEffect(() => {
    refreshProjects();
    refreshSettings();
    refreshConversations();

    // Hydrate conversationId from localStorage (or mint a new one) AFTER mount
    // so we don't get clobbered by SSR's initial value.
    const stored = window.localStorage.getItem("conversationId");
    const cid = stored || crypto.randomUUID();
    if (!stored) window.localStorage.setItem("conversationId", cid);
    setConversationId(cid);
    loadConversation(cid);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // True only on the very first time currentProjectId becomes non-null.
  // Used to avoid clobbering the conversationId we just restored from localStorage.
  const projectInitialised = useRef(false);

  useEffect(() => {
    if (currentProjectId === null) return;
    localStorage.setItem("currentProjectId", String(currentProjectId));
    refreshDocs();
    refreshCitationStats(currentProjectId);
    if (!projectInitialised.current) {
      projectInitialised.current = true;
      return;  // first time — keep the restored conversation
    }
    // Genuine project switch — start a fresh chat
    setTurns([]);
    setActivity([]);
    const fresh = crypto.randomUUID();
    setConversationId(fresh);
    if (typeof window !== "undefined") window.localStorage.setItem("conversationId", fresh);
    setRechunkMsg(null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [currentProjectId]);

  async function onCreateProject() {
    const name = prompt("New project name?");
    if (!name || !name.trim()) return;
    setCreatingProject(true);
    try {
      const r = await fetch(`${API}/api/projects`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: name.trim() }),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || "create failed");
      await refreshProjects();
      setCurrentProjectId(data.id);
    } catch (err: unknown) {
      alert(err instanceof Error ? err.message : String(err));
    } finally {
      setCreatingProject(false);
    }
  }

  async function onDeleteProject(id: number) {
    const target = projects.find((p) => p.id === id);
    if (!target) return;
    if (!confirm(`Delete project "${target.name}" and all its documents?`)) return;
    const r = await fetch(`${API}/api/projects/${id}`, { method: "DELETE" });
    if (!r.ok) {
      const data = await r.json().catch(() => ({}));
      alert(data.detail || "delete failed");
      return;
    }
    if (currentProjectId === id) setCurrentProjectId(null);
    await refreshProjects();
  }

  async function onRenameProject(id: number) {
    const target = projects.find((p) => p.id === id);
    if (!target) return;
    const name = prompt("Rename project:", target.name);
    if (!name || !name.trim() || name === target.name) return;
    await fetch(`${API}/api/projects/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: name.trim() }),
    });
    refreshProjects();
  }

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [turns]);

  // tick `now` while streaming so running entries show a live duration
  useEffect(() => {
    if (!streaming) return;
    const id = setInterval(() => setNow(Date.now()), 100);
    return () => clearInterval(id);
  }, [streaming]);

  async function onUpload(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const files = fileRef.current?.files;
    if (!files || files.length === 0) {
      setUploadMsg("✗ Pick at least one PDF first.");
      return;
    }
    if (currentProjectId === null) {
      setUploadMsg(
        backendError
          ? `✗ ${backendError}`
          : "✗ No project selected. Create one first."
      );
      return;
    }
    setUploading(true);
    setUploadMsg(`Uploading ${files.length} file(s)…`);
    const fd = new FormData();
    for (const f of Array.from(files)) fd.append("files", f);
    fd.append("project_id", String(currentProjectId));
    try {
      const r = await fetch(`${API}/api/documents/upload`, { method: "POST", body: fd });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || "upload failed");
      const lines: string[] = [
        `✓ ${data.uploaded} uploaded${data.failed ? `, ✗ ${data.failed} failed` : ""}`,
      ];
      for (const r of data.results as Array<{ filename: string; ok: boolean; chunk_count?: number; error?: string }>) {
        lines.push(
          r.ok
            ? `  ✓ ${r.filename} — ${r.chunk_count} chunks`
            : `  ✗ ${r.filename} — ${r.error}`
        );
      }
      setUploadMsg(lines.join("\n"));
      if (fileRef.current) fileRef.current.value = "";
      refreshDocs();
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setUploadMsg(`✗ ${msg}`);
    } finally {
      setUploading(false);
    }
  }

  async function onProbeUrl() {
    const url = urlInput.trim();
    if (!url) return;
    setProbing(true);
    setProbeResult(null);
    setIngestMsg(null);
    try {
      const r = await fetch(`${API}/api/web/probe?url=${encodeURIComponent(url)}`);
      const data = await r.json();
      setProbeResult(data);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setProbeResult({ url, stages: [{ name: "fetch", ok: false, error: msg }] });
    } finally {
      setProbing(false);
    }
  }

  async function onIngestUrl(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const url = urlInput.trim();
    if (!url || currentProjectId === null) return;
    setIngesting(true);
    setIngestMsg(null);
    try {
      const r = await fetch(`${API}/api/documents/ingest_url`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url, project_id: currentProjectId }),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || "ingest failed");
      const label = data.title || data.source_url;
      setIngestMsg(`✓ ${label} — ${data.chunk_count} chunks`);
      setUrlInput("");
      refreshDocs();
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setIngestMsg(`✗ ${msg}`);
    } finally {
      setIngesting(false);
    }
  }

  async function onDelete(id: number) {
    if (!confirm("Delete this document and all its chunks?")) return;
    await fetch(`${API}/api/documents/${id}`, { method: "DELETE" });
    refreshDocs();
  }

  function onNewChat() {
    if (streaming) return;
    const fresh = crypto.randomUUID();
    setConversationId(fresh);
    if (typeof window !== "undefined") window.localStorage.setItem("conversationId", fresh);
    setTurns([]);
    setActivity([]);
    // refresh list later when the user actually sends a message
  }

  // Regenerate: 找最近一筆 user message → 清掉 server 上的最後一對 → 重送該 query
  // 流程依賴 onAsk 的既有 streaming 邏輯，所以用 setQuery + 立即觸發 submit
  const onRegenerate = useCallback(async () => {
    if (streaming) return;
    if (!conversationId || turns.length === 0) return;

    // 找最後一個 user turn 的文字
    let lastUser = "";
    for (let i = turns.length - 1; i >= 0; i--) {
      if (turns[i].role === "user") { lastUser = turns[i].text; break; }
    }
    if (!lastUser) return;

    // 從 UI 上抹掉最後的 (user, assistant) 一對 — 等下會被 onAsk 重新加回去
    setTurns((prev) => {
      const copy = [...prev];
      // 從尾巴砍直到剛好砍掉那筆 user (最多 1 user + 後面 assistants)
      while (copy.length && copy[copy.length - 1].role !== "user") copy.pop();
      if (copy.length && copy[copy.length - 1].role === "user") copy.pop();
      return copy;
    });

    // 後端把那一對 messages 清掉，避免重生後 DB 重複
    try {
      await fetch(`${API}/api/conversations/${conversationId}/pop_last`, { method: "POST" });
    } catch { /* 即使失敗也讓使用者重送 */ }

    // 把 query 塞回輸入框，下個 micro-task 觸發 submit
    setQuery(lastUser);
    requestAnimationFrame(() => {
      document.querySelector<HTMLFormElement>("form[data-ask-form]")?.requestSubmit();
    });
  }, [streaming, conversationId, turns]);

  function switchConversation(id: string) {
    if (streaming || id === conversationId) return;
    setConversationId(id);
    if (typeof window !== "undefined") window.localStorage.setItem("conversationId", id);
    setTurns([]);
    setActivity([]);
    loadConversation(id);
  }

  async function deleteConversation(id: string) {
    if (streaming) return;
    if (!confirm("刪除這段對話？")) return;
    try {
      await fetch(`${API}/api/conversations/${id}`, { method: "DELETE" });
    } catch {
      // ignore
    }
    if (id === conversationId) {
      const fresh = crypto.randomUUID();
      setConversationId(fresh);
      if (typeof window !== "undefined") window.localStorage.setItem("conversationId", fresh);
      setTurns([]);
      setActivity([]);
    }
    refreshConversations();
  }

  async function renameConversation(id: string, currentLabel: string) {
    if (streaming) return;
    const next = window.prompt("重新命名對話：", currentLabel);
    if (next === null) return;  // 取消
    const trimmed = next.trim();
    try {
      await fetch(`${API}/api/conversations/${id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        // 空字串 → 清除 custom title 改回顯示最新提問
        body: JSON.stringify({ title: trimmed }),
      });
      refreshConversations();
    } catch { /* ignore */ }
  }

  async function togglePin(id: string, current: boolean) {
    if (streaming) return;
    try {
      await fetch(`${API}/api/conversations/${id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pinned: !current }),
      });
      refreshConversations();
    } catch { /* ignore */ }
  }

  async function onBackfill() {
    if (!currentProjectId) return;
    if (!confirm("補建這個 project 缺失的摘要 + 圖片 CLIP embedding？\n會打 LLM API、可能需要幾分鐘。")) return;
    setBackfilling(true);
    setBackfillMsg("處理中…");
    try {
      const [s, i] = await Promise.all([
        fetch(`${API}/api/projects/${currentProjectId}/backfill_summaries`, { method: "POST" }).then((r) => r.json()),
        fetch(`${API}/api/projects/${currentProjectId}/backfill_image_embeddings`, { method: "POST" }).then((r) => r.json()),
      ]);
      const sumPart = `摘要 ${s.succeeded}/${s.scanned}` + (s.failed ? ` (${s.failed} 失敗)` : "");
      const imgPart = `圖片 ${i.succeeded}/${i.scanned}`;
      setBackfillMsg(`✓ ${sumPart}　·　${imgPart}`);
      refreshDocs();
    } catch (err: unknown) {
      setBackfillMsg(`✗ ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setBackfilling(false);
    }
  }

  async function onRechunk() {
    if (!currentProjectId) return;
    if (!confirm("Re-chunk all documents in this project using current settings? This may take a while.")) return;
    setRechunking(true);
    setRechunkMsg(null);
    try {
      const r = await fetch(`${API}/api/projects/${currentProjectId}/rechunk`, { method: "POST" });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || "rechunk failed");
      setRechunkMsg(
        `✓ Re-chunked ${data.rechunked} doc(s) (chunk_size=${data.chunk_size})` +
          (data.failed > 0 ? ` · ${data.failed} failed` : "")
      );
      refreshDocs();
    } catch (err: unknown) {
      setRechunkMsg(`✗ ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setRechunking(false);
    }
  }

  async function onAsk(e: React.FormEvent) {
    e.preventDefault();
    const q = query.trim();
    if (!q || streaming || currentProjectId === null || !conversationId) return;
    setQuery("");
    setTurns((t) => [
      ...t,
      { role: "user", text: q },
      { role: "assistant", text: "", sources: [] },
    ]);
    setStreaming(true);

    // start a new activity log for this query
    const queryEntryId = `query_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    const queryStartedAt = Date.now();
    setActivity([
      {
        id: queryEntryId,
        kind: "query",
        name: "query",
        args: { query: q },
        startedAt: queryStartedAt,
        status: "running",
      },
    ]);

    const finishQuery = (status: "done" | "error", errorMsg?: string) => {
      const endedAt = Date.now();
      setActivity((a) =>
        a.map((e) =>
          e.id === queryEntryId
            ? { ...e, status, endedAt, errorMsg }
            : e.endedAt
              ? e
              : { ...e, endedAt, status: e.status === "running" ? status : e.status }
        )
      );
    };

    try {
      const r = await fetch(`${API}/api/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: q,
          project_id: currentProjectId,
          conversation_id: conversationId,
        }),
      });
      if (!r.ok || !r.body) throw new Error(`query failed: ${r.status}`);

      const reader = r.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const events = buf.split("\n\n");
        buf = events.pop() || "";
        for (const evt of events) {
          const line = evt.split("\n").find((l) => l.startsWith("data: "));
          if (!line) continue;
          const payload = JSON.parse(line.slice(6));
          if (payload.type === "thinking") {
            setTurns((t) => {
              const copy = [...t];
              copy[copy.length - 1] = { ...copy[copy.length - 1], thinking: true };
              return copy;
            });
          } else if (payload.type === "sources") {
            setTurns((t) => {
              const copy = [...t];
              copy[copy.length - 1] = {
                ...copy[copy.length - 1],
                sources: payload.data,
              };
              return copy;
            });
          } else if (payload.type === "delta") {
            setTurns((t) => {
              const copy = [...t];
              const last = copy[copy.length - 1];
              copy[copy.length - 1] = { ...last, thinking: false, text: last.text + payload.data };
              return copy;
            });
          } else if (payload.type === "persisted") {
            // 把 server 回傳的 assistant message_id 接到這輪 turn 上 (for 👍/👎)
            const msgId = payload.data?.assistant_message_id;
            if (typeof msgId === "number") {
              setTurns((t) => {
                const copy = [...t];
                copy[copy.length - 1] = { ...copy[copy.length - 1], message_id: msgId };
                return copy;
              });
            }
          } else if (payload.type === "tool_call") {
            const startedAt = Date.now();
            setTurns((t) => {
              const copy = [...t];
              const last = { ...copy[copy.length - 1], thinking: false };
              const steps = [...(last.steps || [])];
              steps.push({
                id: payload.data.id,
                name: payload.data.name,
                args: payload.data.args,
                startedAt,
              });
              last.steps = steps;
              copy[copy.length - 1] = last;
              return copy;
            });
            setActivity((a) => [
              ...a,
              {
                id: payload.data.id,
                kind: "tool",
                name: payload.data.name,
                args: payload.data.args,
                startedAt,
                status: "running",
              },
            ]);
          } else if (payload.type === "tool_result") {
            const endedAt = Date.now();
            setTurns((t) => {
              const copy = [...t];
              const last = { ...copy[copy.length - 1] };
              const steps = (last.steps || []).map((s) =>
                s.id === payload.data.id
                  ? { ...s, result: payload.data.result, endedAt }
                  : s
              );
              last.steps = steps;
              copy[copy.length - 1] = last;
              return copy;
            });
            setActivity((a) =>
              a.map((e) =>
                e.id === payload.data.id
                  ? {
                      ...e,
                      result: payload.data.result,
                      endedAt,
                      status: payload.data.result?.error ? "error" : "done",
                      errorMsg: payload.data.result?.error,
                    }
                  : e
              )
            );
          } else if (payload.type === "error") {
            setTurns((t) => {
              const copy = [...t];
              const last = copy[copy.length - 1];
              copy[copy.length - 1] = {
                ...last,
                text: (last.text ? last.text + "\n\n" : "") + `Error: ${payload.data}`,
              };
              return copy;
            });
            finishQuery("error", String(payload.data));
          }
        }
      }
      finishQuery("done");
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setTurns((t) => {
        const copy = [...t];
        copy[copy.length - 1] = { role: "assistant", text: `Error: ${msg}` };
        return copy;
      });
      finishQuery("error", msg);
    } finally {
      setStreaming(false);
      // pick up newly-created conversation + 引用統計
      refreshConversations();
      if (currentProjectId !== null) refreshCitationStats(currentProjectId);
    }
  }

  return (
    <div className="min-h-screen bg-zinc-50 text-zinc-900 dark:bg-zinc-950 dark:text-zinc-100">
      <div className="mx-auto grid max-w-[1400px] grid-cols-1 gap-6 p-6 md:grid-cols-[300px_1fr] xl:grid-cols-[300px_1fr_340px]">
        <aside className="space-y-4 md:sticky md:top-6 md:h-[calc(100vh-3rem)] md:self-start md:overflow-y-auto md:pr-1">
          <header>
            <h1 className="text-xl font-semibold">Research Assistant</h1>
            <p className="text-xs text-zinc-500">Phase 5 · Reranker + Playwright + History</p>
          </header>

          {backendError && (
            <div className="rounded border border-red-300 bg-red-50 p-3 text-xs text-red-700 dark:border-red-900 dark:bg-red-950/40 dark:text-red-300">
              <div className="font-medium">⚠ Backend unreachable</div>
              <pre className="mt-1 whitespace-pre-wrap break-all">{backendError}</pre>
            </div>
          )}

          <section className="rounded-lg border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900">
            <div className="mb-2 flex items-center justify-between">
              <h2 className="text-sm font-medium">Project</h2>
              <button
                onClick={onCreateProject}
                disabled={creatingProject}
                className="text-xs text-blue-600 hover:underline disabled:opacity-50 dark:text-blue-400"
              >
                + new
              </button>
            </div>
            <div className="space-y-1">
              {projects.map((p) => {
                const isActive = p.id === currentProjectId;
                return (
                  <div
                    key={p.id}
                    className={
                      isActive
                        ? "flex items-center justify-between gap-2 rounded bg-zinc-900 px-2 py-1.5 text-xs text-white dark:bg-zinc-100 dark:text-zinc-900"
                        : "flex items-center justify-between gap-2 rounded px-2 py-1.5 text-xs hover:bg-zinc-100 dark:hover:bg-zinc-800"
                    }
                  >
                    <button
                      onClick={() => setCurrentProjectId(p.id)}
                      className="min-w-0 flex-1 text-left"
                    >
                      <div className="truncate font-medium">{p.name}</div>
                      <div
                        className={
                          isActive
                            ? "text-zinc-300 dark:text-zinc-600"
                            : "text-zinc-500"
                        }
                      >
                        {p.doc_count} docs · {p.chunk_count} chunks
                      </div>
                    </button>
                    {isActive && (
                      <div className="flex shrink-0 gap-1.5">
                        <button
                          onClick={() => onRenameProject(p.id)}
                          className="text-zinc-400 hover:text-white dark:hover:text-zinc-900"
                          title="Rename"
                        >
                          ✎
                        </button>
                        {projects.length > 1 && (
                          <button
                            onClick={() => onDeleteProject(p.id)}
                            className="text-red-300 hover:text-red-100 dark:text-red-700 dark:hover:text-red-500"
                            title="Delete"
                          >
                            ×
                          </button>
                        )}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </section>

          <section className="rounded-lg border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900">
            <h2 className="mb-3 text-sm font-medium">Add to knowledge base</h2>

            <form onSubmit={onUpload} className="space-y-2">
              <label className="block text-xs text-zinc-500">
                Files (multi-select): PDF / Word / PowerPoint / Markdown / 圖片 / 音訊
              </label>
              <input
                ref={fileRef}
                type="file"
                accept="application/pdf,image/png,image/jpeg,image/webp,image/bmp,image/tiff,image/heic,image/heif,.heic,.heif,.docx,.pptx,.md,.markdown,.txt,audio/*,.mp3,.m4a,.wav,.flac,.ogg,.opus,.webm"
                multiple
                className="block w-full text-xs file:mr-2 file:rounded file:border-0 file:bg-zinc-900 file:px-3 file:py-1.5 file:text-white dark:file:bg-zinc-100 dark:file:text-zinc-900"
              />
              <p className="text-[11px] text-zinc-400">
                .pdf / .docx / .pptx / .md / .txt / .png / .jpg / .mp3 / .m4a — 音訊會跑 Whisper 轉錄
              </p>
              <button
                type="submit"
                disabled={uploading}
                className="w-full rounded bg-zinc-900 px-3 py-1.5 text-xs text-white disabled:opacity-50 dark:bg-zinc-100 dark:text-zinc-900"
              >
                {uploading ? "Uploading…" : "Upload & Index"}
              </button>
              {uploadMsg && (
                <pre className="whitespace-pre-wrap text-xs text-zinc-500">{uploadMsg}</pre>
              )}
            </form>

            <div className="my-3 border-t border-zinc-200 dark:border-zinc-800" />

            <form onSubmit={onIngestUrl} className="space-y-2">
              <label className="block text-xs text-zinc-500">From URL</label>
              <input
                type="url"
                value={urlInput}
                onChange={(e) => {
                  setUrlInput(e.target.value);
                  setProbeResult(null);
                  setIngestMsg(null);
                }}
                placeholder="https://example.com/article 或 https://youtu.be/... (YouTube 會自動轉錄)"
                className="block w-full rounded border border-zinc-300 bg-white px-2 py-1.5 text-xs dark:border-zinc-700 dark:bg-zinc-950"
              />
              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={onProbeUrl}
                  disabled={probing || ingesting || !urlInput.trim()}
                  className="flex-1 rounded border border-zinc-300 bg-white px-3 py-1.5 text-xs text-zinc-900 disabled:opacity-50 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100"
                  title="Test if this URL can be fetched and parsed before indexing"
                >
                  {probing ? "Testing…" : "Test"}
                </button>
                <button
                  type="submit"
                  disabled={ingesting || probing || !urlInput.trim()}
                  className="flex-1 rounded bg-zinc-900 px-3 py-1.5 text-xs text-white disabled:opacity-50 dark:bg-zinc-100 dark:text-zinc-900"
                >
                  {ingesting ? "Fetching…" : "Fetch & Index"}
                </button>
              </div>
              {ingestMsg && <p className="text-xs text-zinc-500">{ingestMsg}</p>}
              {probeResult && <ProbeResultView result={probeResult} />}
            </form>
          </section>

          {appSettings && (
            <section className="rounded-lg border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900">
              <h2 className="mb-2 text-sm font-medium">Settings</h2>
              <dl className="space-y-0.5 text-xs text-zinc-600 dark:text-zinc-400">
                <div className="flex justify-between">
                  <dt>chunk_size</dt>
                  <dd className="font-mono">{appSettings.chunk_size}</dd>
                </div>
                <div className="flex justify-between">
                  <dt>chunk_overlap</dt>
                  <dd className="font-mono">{appSettings.chunk_overlap}</dd>
                </div>
                <div className="flex justify-between">
                  <dt>top_k</dt>
                  <dd className="font-mono">{appSettings.top_k}</dd>
                </div>
                <div className="flex justify-between">
                  <dt>reranker</dt>
                  <dd className="font-mono">
                    {appSettings.reranker_enabled
                      ? `✓ top-${appSettings.reranker_fetch_k}→${appSettings.top_k}`
                      : "off"}
                  </dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt>LLM</dt>
                  <dd className="truncate font-mono" title={`${appSettings.llm_provider} · ${appSettings.llm_model}`}>
                    {appSettings.llm_model}
                  </dd>
                </div>
              </dl>
            </section>
          )}

          {citationStats.length > 0 && (
            <section className="rounded-lg border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900">
              <h2 className="mb-2 text-sm font-medium">Most cited</h2>
              <ul className="space-y-1">
                {(() => {
                  const max = Math.max(...citationStats.map((s) => s.citation_count));
                  return citationStats.map((s) => {
                    const pct = max > 0 ? Math.round((s.citation_count / max) * 100) : 0;
                    return (
                      <li key={s.id} className="text-xs">
                        <div className="flex items-center justify-between gap-2">
                          <span className="truncate" title={s.label}>
                            {s.label}
                          </span>
                          <span className="shrink-0 font-mono text-zinc-500">{s.citation_count}</span>
                        </div>
                        <div className="mt-0.5 h-1 w-full rounded bg-zinc-100 dark:bg-zinc-800">
                          <div
                            className="h-1 rounded bg-zinc-700 dark:bg-zinc-300"
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                      </li>
                    );
                  });
                })()}
              </ul>
            </section>
          )}

          <section className="rounded-lg border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900">
            <div className="mb-2 flex items-center justify-between">
              <h2 className="text-sm font-medium">Conversations</h2>
              <button
                onClick={onNewChat}
                disabled={streaming}
                className="text-xs text-zinc-500 hover:text-zinc-900 disabled:opacity-40 dark:hover:text-zinc-100"
              >
                + new
              </button>
            </div>
            {conversations.length === 0 ? (
              <p className="text-xs text-zinc-500">尚無對話。送出第一個問題後會出現在這裡。</p>
            ) : (
              <ul className="max-h-64 space-y-1 overflow-y-auto">
                {conversations.map((c) => {
                  const active = c.id === conversationId;
                  const when = c.last_at ? new Date(c.last_at) : null;
                  const whenLabel = when
                    ? when.toLocaleString("zh-TW", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" })
                    : "";
                  // Custom title 優先；沒設過就用最新提問做預覽
                  const label = c.title || c.preview || "(empty)";
                  return (
                    <li key={c.id}>
                      <div
                        className={
                          "group flex items-center gap-1 rounded px-2 py-1.5 text-xs " +
                          (active
                            ? "bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-900"
                            : "hover:bg-zinc-100 dark:hover:bg-zinc-800")
                        }
                      >
                        <button
                          onClick={() => switchConversation(c.id)}
                          disabled={streaming}
                          className="min-w-0 flex-1 text-left disabled:opacity-50"
                          title={label}
                        >
                          <div className="truncate font-medium">
                            {c.pinned && <span className="mr-1">📌</span>}
                            {label}
                          </div>
                          <div className={"truncate text-[10px] " + (active ? "text-zinc-300 dark:text-zinc-600" : "text-zinc-500")}>
                            {c.msg_count} 則 · {whenLabel}
                          </div>
                        </button>
                        <button
                          onClick={() => togglePin(c.id, c.pinned)}
                          disabled={streaming}
                          className={
                            "shrink-0 px-1 opacity-0 group-hover:opacity-100 disabled:cursor-not-allowed " +
                            (c.pinned ? "opacity-100 " : "") +
                            (active ? "text-zinc-300 hover:text-white" : "text-zinc-400 hover:text-zinc-900 dark:hover:text-zinc-100")
                          }
                          title={c.pinned ? "取消釘選" : "釘選到最上面"}
                        >
                          {c.pinned ? "📌" : "📍"}
                        </button>
                        <button
                          onClick={() => renameConversation(c.id, c.title || "")}
                          disabled={streaming}
                          className={
                            "shrink-0 px-1 opacity-0 group-hover:opacity-100 disabled:cursor-not-allowed " +
                            (active ? "text-zinc-300 hover:text-white" : "text-zinc-400 hover:text-zinc-900 dark:hover:text-zinc-100")
                          }
                          title="重新命名"
                        >
                          ✎
                        </button>
                        <button
                          onClick={() => deleteConversation(c.id)}
                          disabled={streaming}
                          className={
                            "shrink-0 px-1 opacity-0 group-hover:opacity-100 disabled:cursor-not-allowed " +
                            (active ? "text-zinc-300 hover:text-white" : "text-zinc-400 hover:text-red-600")
                          }
                          title="刪除"
                        >
                          ×
                        </button>
                      </div>
                    </li>
                  );
                })}
              </ul>
            )}
          </section>

          <section className="rounded-lg border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="text-sm font-medium">Knowledge base ({docs.length})</h2>
              {docs.length > 0 && (
                <div className="flex gap-2">
                  <button
                    onClick={onBackfill}
                    disabled={backfilling || rechunking}
                    className="text-xs text-zinc-500 hover:text-zinc-900 disabled:opacity-50 dark:hover:text-zinc-100"
                    title="補建缺失的摘要 + 圖片 CLIP embedding"
                  >
                    {backfilling ? "補建中…" : "補建 metadata"}
                  </button>
                  <button
                    onClick={onRechunk}
                    disabled={rechunking || backfilling}
                    className="text-xs text-zinc-500 hover:text-zinc-900 disabled:opacity-50 dark:hover:text-zinc-100"
                    title="Re-chunk all documents with current chunk_size settings"
                  >
                    {rechunking ? "Re-chunking…" : "Re-chunk all"}
                  </button>
                </div>
              )}
            </div>
            {rechunkMsg && <p className="mb-2 text-xs text-zinc-500">{rechunkMsg}</p>}
            {backfillMsg && <p className="mb-2 text-xs text-zinc-500">{backfillMsg}</p>}
            {docs.length === 0 ? (
              <p className="text-xs text-zinc-500">No documents yet.</p>
            ) : (
              <ul className="space-y-2">
                {docs.map((d) => {
                  const stale =
                    appSettings &&
                    d.chunk_size != null &&
                    (d.chunk_size !== appSettings.chunk_size ||
                      d.chunk_overlap !== appSettings.chunk_overlap);
                  return (
                    <li key={d.id} className="flex items-center justify-between gap-2 text-xs">
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-1.5">
                          <span
                            className={
                              d.source_type === "url"
                                ? "shrink-0 rounded bg-blue-100 px-1.5 py-0.5 text-[10px] font-medium text-blue-700 dark:bg-blue-900/40 dark:text-blue-300"
                                : "shrink-0 rounded bg-zinc-200 px-1.5 py-0.5 text-[10px] font-medium text-zinc-700 dark:bg-zinc-800 dark:text-zinc-300"
                            }
                          >
                            {d.source_type}
                          </span>
                          <span className="truncate font-medium">{d.title || d.filename}</span>
                          {stale && (
                            <span
                              className="shrink-0 rounded bg-amber-100 px-1 py-0.5 text-[10px] font-medium text-amber-700 dark:bg-amber-900/40 dark:text-amber-300"
                              title={`Indexed with chunk_size=${d.chunk_size}, current=${appSettings?.chunk_size}`}
                            >
                              stale
                            </span>
                          )}
                        </div>
                        <div className="text-zinc-500">
                          {d.chunk_count} chunks
                          {d.chunk_size != null && (
                            <span className="ml-1 font-mono text-[10px]">
                              (size={d.chunk_size})
                            </span>
                          )}
                          {d.source_url && (
                            <>
                              {" · "}
                              <a
                                href={d.source_url}
                                target="_blank"
                                rel="noreferrer"
                                className="text-blue-600 hover:underline dark:text-blue-400"
                              >
                                source
                              </a>
                            </>
                          )}
                        </div>
                        {d.summary && (
                          <details className="mt-1 text-[11px] text-zinc-600 dark:text-zinc-400">
                            <summary className="cursor-pointer text-zinc-500 hover:text-zinc-800 dark:hover:text-zinc-200">
                              📝 摘要
                            </summary>
                            <p className="mt-1 whitespace-pre-wrap leading-relaxed">{d.summary}</p>
                          </details>
                        )}
                      </div>
                      <button
                        onClick={() => onDelete(d.id)}
                        className="shrink-0 text-red-600 hover:underline"
                      >
                        delete
                      </button>
                    </li>
                  );
                })}
              </ul>
            )}
          </section>
        </aside>

        <main className="flex h-[calc(100vh-3rem)] flex-col self-start rounded-lg border border-zinc-200 bg-white md:sticky md:top-6 dark:border-zinc-800 dark:bg-zinc-900">
          <div className="flex items-center justify-between border-b border-zinc-200 px-5 py-2 dark:border-zinc-800">
            <span className="text-xs text-zinc-500">
              {turns.length > 0 ? `${Math.floor(turns.filter(t => t.role === "user").length)} turn(s)` : "New conversation"}
            </span>
            <div className="flex items-center gap-2">
              <button
                onClick={exportConversation}
                disabled={streaming || turns.length === 0}
                className="text-xs text-zinc-500 hover:text-zinc-900 disabled:opacity-40 dark:hover:text-zinc-100"
                title="匯出對話為 Markdown"
              >
                ⬇ 匯出
              </button>
              <button
                onClick={onNewChat}
                disabled={streaming || turns.length === 0}
                className="text-xs text-zinc-500 hover:text-zinc-900 disabled:opacity-40 dark:hover:text-zinc-100"
              >
                New chat
              </button>
            </div>
          </div>
          <div className="flex-1 space-y-4 overflow-y-auto p-5">
            {turns.length === 0 && (
              <div className="flex h-full flex-col items-center justify-center gap-4 text-sm text-zinc-500">
                <p>Ask a question about your uploaded documents.</p>
                {suggestions.length > 0 && (
                  <div className="flex max-w-xl flex-wrap justify-center gap-2 px-4">
                    {suggestions.map((s) => (
                      <button
                        key={s}
                        type="button"
                        onClick={() => setQuery(s)}
                        className="rounded-full border border-zinc-300 bg-white px-3 py-1.5 text-xs text-zinc-700 transition-colors hover:border-zinc-500 hover:bg-zinc-50 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-300 dark:hover:border-zinc-500 dark:hover:bg-zinc-800"
                      >
                        {s}
                      </button>
                    ))}
                  </div>
                )}
                <div className="flex items-center gap-3 text-xs text-zinc-400">
                  <button
                    type="button"
                    onClick={() => setSuggestions(pickSuggestions(suggestionPool, 4))}
                    disabled={suggestionPool.length === 0}
                    className="hover:text-zinc-700 disabled:opacity-40 dark:hover:text-zinc-200"
                  >
                    ↻ 換一批
                  </button>
                  <span>·</span>
                  <button
                    type="button"
                    onClick={() => setShowSuggestionManager(true)}
                    className="hover:text-zinc-700 dark:hover:text-zinc-200"
                  >
                    ✏️ 管理範例問題 ({suggestionPool.length})
                  </button>
                </div>
              </div>
            )}
            {turns.map((t, i) => (
              <div key={i} className={t.role === "user" ? "flex justify-end" : ""}>
                <div
                  className={
                    t.role === "user"
                      ? "max-w-[80%] rounded-lg bg-zinc-900 px-4 py-2 text-sm text-white dark:bg-zinc-100 dark:text-zinc-900"
                      : "max-w-[85%] space-y-3"
                  }
                >
                  {t.role === "assistant" && t.steps && t.steps.length > 0 && (
                    <AgentStepsView steps={t.steps} active={streaming && i === turns.length - 1} />
                  )}
                  {t.role === "assistant" && t.thinking && !t.text && (!t.steps || t.steps.length === 0) && (
                    <div className="flex items-center gap-1 py-1">
                      <span className="h-2 w-2 animate-bounce rounded-full bg-zinc-400 dark:bg-zinc-500" style={{ animationDelay: "0ms" }} />
                      <span className="h-2 w-2 animate-bounce rounded-full bg-zinc-400 dark:bg-zinc-500" style={{ animationDelay: "160ms" }} />
                      <span className="h-2 w-2 animate-bounce rounded-full bg-zinc-400 dark:bg-zinc-500" style={{ animationDelay: "320ms" }} />
                    </div>
                  )}
                  <div className="whitespace-pre-wrap text-sm leading-relaxed">
                    {t.text}
                  </div>
                  {t.role === "assistant" && t.text && !t.thinking && (
                    <AssistantActions
                      text={t.text}
                      isLastTurn={i === turns.length - 1}
                      streaming={streaming}
                      feedbackRating={t.feedback_rating}
                      hasMessageId={typeof t.message_id === "number"}
                      onRegenerate={onRegenerate}
                      onFeedback={(rating) => setFeedback(i, rating)}
                    />
                  )}
                  {t.sources && t.sources.some((s) => s.kind === "image" && s.filename) && (
                    <ImageAttachments items={t.sources.filter((s) => s.kind === "image" && s.filename)} />
                  )}
                  {t.sources && t.sources.length > 0 && (
                    <SourcesView sources={t.sources} onPickKbChunk={openCitation} />
                  )}
                </div>
              </div>
            ))}
            <div ref={endRef} />
          </div>

          <form
            data-ask-form
            onSubmit={onAsk}
            className="flex gap-2 border-t border-zinc-200 p-4 dark:border-zinc-800"
          >
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Ask about your documents or image"
              disabled={streaming}
              className="flex-1 rounded border border-zinc-300 bg-white px-3 py-2 text-sm dark:border-zinc-700 dark:bg-zinc-950"
            />
            <button
              type="submit"
              disabled={streaming || !query.trim()}
              className="rounded bg-zinc-900 px-4 py-2 text-sm text-white disabled:opacity-50 dark:bg-zinc-100 dark:text-zinc-900"
            >
              {streaming ? "…" : "Ask"}
            </button>
          </form>
        </main>

        <aside className="min-h-[calc(100vh-3rem)] xl:sticky xl:top-6 xl:h-[calc(100vh-3rem)]">
          <ActivityPanel entries={activity} now={now} streaming={streaming} />
        </aside>
      </div>

      {showSuggestionManager && (
        <SuggestionManager
          pool={suggestionPool}
          onSave={persistSuggestionPool}
          onClose={() => setShowSuggestionManager(false)}
        />
      )}

      {citationOpen && (
        <CitationModal
          ctx={citation}
          loading={citationLoading}
          onClose={() => setCitationOpen(false)}
          onJump={(chunkId) => { if (chunkId > 0) openCitation(chunkId); }}
        />
      )}
    </div>
  );
}
