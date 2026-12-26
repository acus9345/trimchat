import { countMessageTokens, type ChatMessage, type CountOptions } from "./tokens.js";

export interface FitOptions<M extends ChatMessage = ChatMessage> extends CountOptions {
  /** The model's context window (or any budget) in tokens. */
  maxTokens: number;
  /** Tokens to leave free for the model's reply. Default `0`. */
  reserve?: number;
  /** A system prompt passed separately (like Anthropic's `system`), counted against the budget. */
  system?: unknown;
  /** Never drop `system` / `developer` messages. Default `true`. */
  keepSystem?: boolean;
  /** Always keep this many messages (turns) from the start of the conversation. Default `0`. */
  keepFirst?: number;
  /** Always keep this many of the latest messages (turns). Default `1`. */
  keepLast?: number;
  /**
   * When dropping whole messages isn't enough, cut the middle out of the
   * longest kept messages' text. Default `true`.
   */
  truncate?: boolean;
  /**
   * Drop an assistant message left at the start of the conversation after
   * trimming, since some APIs (Anthropic) require the first message to be
   * from the user. Default `true`.
   */
  ensureUserFirst?: boolean;
  /** Builds a message that stands in for the dropped ones, like a summary or "12 earlier messages omitted". */
  placeholder?: (dropped: M[]) => M | undefined;
}

export interface FitResult<M extends ChatMessage = ChatMessage> {
  /** The messages that fit, in their original order. Input messages are never mutated. */
  messages: M[];
  /** Tokens the result takes, including `system`. */
  tokens: number;
  /** The budget it had to fit: `maxTokens - reserve`. */
  budget: number;
  /** Messages that were removed, in their original order. */
  dropped: M[];
  /** Whether any message's text was shortened. */
  truncated: boolean;
  /** `false` when even the protected messages don't fit (nothing more could be removed). */
  fits: boolean;
}

interface Group {
  start: number;
  end: number;
  tokens: number;
  system: boolean;
}

const TRUNCATION_MARKER = "\n\n[…]\n\n";

function isSystem(m: ChatMessage): boolean {
  return m.role === "system" || m.role === "developer";
}

/** Tool results must stay with the assistant message that made the call, or APIs reject the request. */
function isToolResult(m: ChatMessage): boolean {
  if (m.role === "tool" || m.role === "function") return true;
  return (
    Array.isArray(m.content) &&
    m.content.some((p: { type?: unknown } | null) => {
      const type = p?.type;
      return type === "tool_result" || type === "tool-result" || type === "function_call_output";
    })
  );
}

/**
 * Trims a chat history to fit a token budget: drops the oldest turns first,
 * keeps system prompts, the first and latest turns, and tool call / result
 * pairs together, then shortens text only if it must.
 *
 * ```ts
 * const { messages } = fitChat(history, { maxTokens: 128_000, reserve: 4_000 });
 * ```
 */
export function fitChat<M extends ChatMessage>(messages: readonly M[], options: FitOptions<M>): FitResult<M> {
  const {
    maxTokens,
    reserve = 0,
    system,
    keepSystem = true,
    keepFirst = 0,
    keepLast = 1,
    truncate = true,
    ensureUserFirst = true,
    placeholder,
  } = options;
  const count = (m: ChatMessage) => countMessageTokens(m, options);
  const budget = maxTokens - reserve;
  const systemTokens = system == null ? 0 : count({ role: "system", content: system });

  const groups: Group[] = [];
  messages.forEach((m, i) => {
    const last = groups.at(-1);
    if (last && !last.system && isToolResult(m)) {
      last.end = i + 1;
      last.tokens += count(m);
    } else {
      groups.push({ start: i, end: i + 1, tokens: count(m), system: keepSystem && isSystem(m) });
    }
  });

  const conversation = groups.filter((g) => !g.system);
  const head = Math.min(keepFirst, conversation.length);
  const tail = Math.max(head, conversation.length - keepLast);
  const droppable = conversation.slice(head, tail);
  const total = systemTokens + groups.reduce((n, g) => n + g.tokens, 0);

  const plan = (room: number) => {
    const dropped = new Set<Group>();
    let tokens = total;
    for (const g of droppable) {
      if (tokens <= room) break;
      dropped.add(g);
      tokens -= g.tokens;
    }
    if (ensureUserFirst && dropped.size > 0) {
      for (const g of conversation) {
        if (dropped.has(g)) continue;
        if (messages[g.start]!.role !== "assistant" || !droppable.includes(g)) break;
        dropped.add(g);
        tokens -= g.tokens;
      }
      // In an agent loop the latest turn is a tool call, which keepLast protects. Bring back the
      // user message it works on, if there's room, so the conversation still starts with one.
      const first = conversation.find((g) => !dropped.has(g));
      if (first && !placeholder && messages[first.start]!.role === "assistant") {
        const opener = droppable.findLast((g) => {
          const m = messages[g.start]!;
          return g.start < first.start && m.role === "user" && !isToolResult(m) && tokens + g.tokens <= room;
        });
        if (opener) {
          dropped.delete(opener);
          tokens += opener.tokens;
        }
      }
    }
    return { dropped, tokens };
  };

  let { dropped, tokens } = plan(budget);
  const collect = (set: Set<Group>) =>
    groups.filter((g) => set.has(g)).flatMap((g) => messages.slice(g.start, g.end));

  let filler: M | undefined;
  if (placeholder && dropped.size > 0) {
    filler = placeholder(collect(dropped));
    if (filler) {
      const extra = count(filler);
      if (tokens + extra > budget) {
        ({ dropped, tokens } = plan(budget - extra));
        filler = placeholder(collect(dropped));
      }
      if (filler) tokens += count(filler);
    }
  }

  const out: M[] = [];
  let fillerAt = -1;
  for (const g of groups) {
    if (dropped.has(g)) {
      if (fillerAt === -1) fillerAt = out.length;
      continue;
    }
    out.push(...messages.slice(g.start, g.end));
  }
  if (filler && fillerAt !== -1) out.splice(fillerAt, 0, filler);

  let truncated = false;
  if (truncate && tokens > budget) {
    const result = shorten(out, tokens - budget, options);
    truncated = result.changed;
    tokens -= result.saved;
  }

  return { messages: out, tokens, budget, dropped: collect(dropped), truncated, fits: tokens <= budget };
}

/** Finds the longest piece of text in a message: its string content or its longest text part. */
function longestText(m: ChatMessage): { text: string; set: (text: string) => ChatMessage } | undefined {
  if (typeof m.content === "string") return { text: m.content, set: (text) => ({ ...m, content: text }) };
  if (!Array.isArray(m.content)) return undefined;
  let best = -1;
  m.content.forEach((p: { text?: unknown } | null, i: number) => {
    if (typeof p?.text === "string" && (best === -1 || p.text.length > (m.content as Array<{ text: string }>)[best]!.text.length)) best = i;
  });
  if (best === -1) return undefined;
  const parts = m.content as Array<{ text: string }>;
  return {
    text: parts[best]!.text,
    set: (text) => ({ ...m, content: parts.map((p, i) => (i === best ? { ...p, text } : p)) }),
  };
}

/** Cuts the middle out of the longest non-system messages until `over` tokens are saved. */
function shorten(out: ChatMessage[], over: number, options: CountOptions): { changed: boolean; saved: number } {
  const count = (m: ChatMessage) => countMessageTokens(m, options);
  let saved = 0;
  let changed = false;
  const tried = new Set<number>();
  while (saved < over) {
    let pick = -1;
    let pickTokens = 0;
    out.forEach((m, i) => {
      if (tried.has(i) || isSystem(m) || !longestText(m)) return;
      const t = count(m);
      if (t > pickTokens) {
        pick = i;
        pickTokens = t;
      }
    });
    if (pick === -1) break;
    tried.add(pick);
    const m = out[pick]!;
    const { text, set } = longestText(m)!;
    const target = pickTokens - (over - saved);
    // Binary search the most text (head + tail) that keeps the message within target.
    let lo = 0;
    let hi = text.length;
    // Half an emoji (a lone surrogate) makes APIs reject the whole request, so leave it out.
    const cut = (keep: number) =>
      keep >= text.length
        ? text
        : text.slice(0, Math.ceil(keep / 2)).replace(/[\uD800-\uDBFF]$/, "") +
          TRUNCATION_MARKER +
          text.slice(text.length - Math.floor(keep / 2)).replace(/^[\uDC00-\uDFFF]/, "");
    while (lo < hi) {
      const mid = Math.ceil((lo + hi) / 2);
      if (count(set(cut(mid))) <= target) lo = mid;
      else hi = mid - 1;
    }
    const next = set(lo === 0 ? TRUNCATION_MARKER.trim() : cut(lo));
    const nextTokens = count(next);
    if (nextTokens >= pickTokens) continue;
    out[pick] = next;
    saved += pickTokens - nextTokens;
    changed = true;
  }
  return { changed, saved };
}
