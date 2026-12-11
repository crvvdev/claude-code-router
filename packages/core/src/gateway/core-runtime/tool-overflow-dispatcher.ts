import { Readable, Transform, pipeline } from "node:stream";
import { StringDecoder } from "node:string_decoder";
import { isReasoningModel } from "@ccr/core/gateway/core-runtime/unsupported-stop-sequences";
import { isRecord } from "@ccr/core/gateway/internal/value";

type UpstreamRequest = {
  body?: unknown;
  bodyEncoding?: "bytes" | "form" | "json" | "none" | "text";
  headers?: Record<string, string>;
  method?: string;
  url: string;
};

type ProviderInput = {
  targetProviderConfig?: {
    type?: string;
  };
};

export type ToolOverflowRequestInput = ProviderInput & {
  upstreamRequest: UpstreamRequest;
};

export type ToolOverflowResponseInput = ProviderInput & {
  streaming?: boolean;
  upstreamPayload: unknown;
  upstreamRequest?: UpstreamRequest;
};

export type ToolOverflowStreamInput = ProviderInput & {
  upstreamRequest?: UpstreamRequest;
  upstreamResponse: Response;
};

type Format = "anthropic" | "chat" | "responses";

type ToolSpec = {
  description: string;
  name: string;
  parameters: unknown;
};

/** OpenAI rejects more tools than this: "Invalid 'tools': array too long ... maximum length 128". */
export const OPENAI_MAX_TOOLS = 128;
export const DISPATCHER_TOOL_NAME = "ccr_call_tool";
const MAX_CATALOG_DESCRIPTION = 2000;

/**
 * OpenAI models (gpt-5 and later, o-series) reject requests with more than 128
 * tools, whichever API or gateway serves them. Claude Code sends hundreds once
 * many MCP servers are connected.
 *
 * For those models, 127 tools are sent directly, chosen in this order:
 *   1. tools the conversation already called, and a tool forced by tool_choice;
 *   2. tools that are not MCP tools (Claude Code built-ins, hosted tools);
 *   3. MCP tools, in the order the client sent them.
 * Every other tool goes behind one dispatcher tool, `ccr_call_tool`, whose
 * catalog (names, descriptions, parameter schemas) is added to the system
 * prompt. Calls to the dispatcher are rewritten back into calls to the real
 * tool in the response (see applyToolOverflowResponse / ...Stream), so the
 * client never sees the dispatcher.
 */
export function applyToolOverflowRequest(input: ToolOverflowRequestInput): UpstreamRequest {
  const upstreamRequest = input.upstreamRequest;
  const body = upstreamRequest.body;
  if ((upstreamRequest.bodyEncoding ?? "json") !== "json" || !isRecord(body) || !Array.isArray(body.tools)) {
    return upstreamRequest;
  }
  const tools = body.tools;
  if (tools.length <= OPENAI_MAX_TOOLS || !isReasoningModel(body.model)) {
    return upstreamRequest;
  }
  const format = requestFormat(input.targetProviderConfig?.type);

  const used = usedToolNames(body);
  const order = tools
    .map((tool, index) => ({ index, rank: toolRank(tool, used) }))
    .sort((left, right) => left.rank - right.rank || left.index - right.index);
  const directCount = format ? OPENAI_MAX_TOOLS - 1 : OPENAI_MAX_TOOLS;
  const direct = new Set(order.slice(0, directCount).map((entry) => entry.index));
  const kept = tools.filter((_tool, index) => direct.has(index));
  const overflow = tools.filter((_tool, index) => !direct.has(index));

  const specs = format ? overflow.map((tool) => toolSpec(tool, format)).filter((spec): spec is ToolSpec => Boolean(spec)) : [];
  const dropped = overflow.length - specs.length;
  if (dropped > 0) {
    console.debug(`[gateway] model ${String(body.model)} accepts at most ${OPENAI_MAX_TOOLS} tools; dropped ${dropped} tools that cannot be dispatched`);
  }
  if (!format || specs.length === 0) {
    return { ...upstreamRequest, body: { ...body, tools: kept } };
  }

  console.debug(
    `[gateway] model ${String(body.model)} accepts at most ${OPENAI_MAX_TOOLS} tools; ${specs.length} of ${tools.length} routed through ${DISPATCHER_TOOL_NAME}`
  );
  const withTools = { ...body, tools: [...kept, dispatcherTool(format, specs)] };
  return {
    ...upstreamRequest,
    body: withCatalog(withTools, format, catalogText(specs))
  };
}

/** Rewrites dispatcher calls in a non-streaming response into calls to the real tools. */
export function applyToolOverflowResponse(input: ToolOverflowResponseInput): unknown {
  const payload = input.upstreamPayload;
  if (input.streaming === true || !isRecord(payload) || !requestUsesDispatcher(input.upstreamRequest)) {
    return payload;
  }
  const format = requestFormat(input.targetProviderConfig?.type);
  if (format === "chat") return rewriteChatPayload(payload);
  if (format === "responses") return rewriteResponsesPayload(payload);
  if (format === "anthropic") return rewriteAnthropicPayload(payload);
  return payload;
}

/** Rewrites dispatcher calls in a streaming (SSE) response into calls to the real tools. */
export function applyToolOverflowStream(input: ToolOverflowStreamInput): Response | undefined {
  const response = input.upstreamResponse;
  if (!requestUsesDispatcher(input.upstreamRequest)) return undefined;
  if (!response.body || !response.headers.get("content-type")?.toLowerCase().includes("text/event-stream")) {
    return undefined;
  }
  const format = requestFormat(input.targetProviderConfig?.type);
  if (!format) return undefined;

  const source = Readable.fromWeb(response.body as unknown as Parameters<typeof Readable.fromWeb>[0]);
  const rewritten = new DispatcherSseTransform(streamRewriter(format));
  pipeline(source, rewritten, () => undefined);
  const headers = new Headers(response.headers);
  headers.delete("content-encoding");
  headers.delete("content-length");
  return new Response(Readable.toWeb(rewritten) as ReadableStream<Uint8Array>, {
    headers,
    status: response.status,
    statusText: response.statusText
  });
}

// ---------------------------------------------------------------------------
// Request helpers

function requestFormat(providerType: string | undefined): Format | undefined {
  const type = providerType?.trim().toLowerCase();
  if (type === "openai_chat_completions") return "chat";
  if (type === "openai_responses") return "responses";
  if (type === "anthropic_messages") return "anthropic";
  return undefined;
}

function requestUsesDispatcher(request: UpstreamRequest | undefined): boolean {
  const body = request?.body;
  return isRecord(body) && Array.isArray(body.tools) && body.tools.some((tool) => toolName(tool) === DISPATCHER_TOOL_NAME);
}

function toolRank(tool: unknown, used: Set<string>): number {
  const name = toolName(tool);
  if (name && used.has(name)) return 0;
  if (!name || !name.startsWith("mcp__")) return 1;
  return 2;
}

function toolName(tool: unknown): string | undefined {
  if (!isRecord(tool)) return undefined;
  if (isRecord(tool.function) && typeof tool.function.name === "string") return tool.function.name;
  return typeof tool.name === "string" ? tool.name : undefined;
}

function toolSpec(tool: unknown, format: Format): ToolSpec | undefined {
  if (!isRecord(tool)) return undefined;
  if (format === "chat") {
    if (tool.type !== "function" || !isRecord(tool.function) || typeof tool.function.name !== "string") return undefined;
    return { name: tool.function.name, description: stringOf(tool.function.description), parameters: tool.function.parameters ?? {} };
  }
  if (format === "responses") {
    if (tool.type !== "function" || typeof tool.name !== "string") return undefined;
    return { name: tool.name, description: stringOf(tool.description), parameters: tool.parameters ?? {} };
  }
  if (typeof tool.name !== "string" || (tool.type !== undefined && tool.type !== "custom") || !("input_schema" in tool)) return undefined;
  return { name: tool.name, description: stringOf(tool.description), parameters: tool.input_schema ?? {} };
}

function stringOf(value: unknown): string {
  return typeof value === "string" ? value : "";
}

function dispatcherTool(format: Format, specs: ToolSpec[]): Record<string, unknown> {
  const description =
    "Calls one of the additional tools listed in the system prompt under \"Additional tools\". " +
    "Use it whenever you need one of those tools: pass the tool's exact name and an arguments object that matches that tool's parameters.";
  const parameters = {
    type: "object",
    properties: {
      name: { type: "string", enum: specs.map((spec) => spec.name), description: "Exact name of the additional tool to call." },
      arguments: { type: "object", description: "Arguments for that tool, matching its parameters schema." }
    },
    required: ["name", "arguments"]
  };
  if (format === "chat") {
    return { type: "function", function: { name: DISPATCHER_TOOL_NAME, description, parameters } };
  }
  if (format === "responses") {
    return { type: "function", name: DISPATCHER_TOOL_NAME, description, parameters, strict: false };
  }
  return { name: DISPATCHER_TOOL_NAME, description, input_schema: parameters };
}

function catalogText(specs: ToolSpec[]): string {
  const entries = specs.map((spec) => {
    const description = spec.description.length > MAX_CATALOG_DESCRIPTION
      ? `${spec.description.slice(0, MAX_CATALOG_DESCRIPTION)}…`
      : spec.description;
    return `### ${spec.name}\n${description}\nParameters: ${JSON.stringify(spec.parameters)}`;
  });
  return [
    "# Additional tools",
    `More tools are available than can be declared directly. Call any tool below through the \`${DISPATCHER_TOOL_NAME}\` tool, ` +
      `with {"name": "<tool name>", "arguments": {...}}. Do not call these names directly.`,
    ...entries
  ].join("\n\n");
}

function withCatalog(body: Record<string, unknown>, format: Format, catalog: string): Record<string, unknown> {
  if (format === "chat") {
    const messages = Array.isArray(body.messages) ? body.messages : [];
    let insertAt = 0;
    while (insertAt < messages.length) {
      const message = messages[insertAt];
      if (!isRecord(message) || (message.role !== "system" && message.role !== "developer")) break;
      insertAt += 1;
    }
    return { ...body, messages: [...messages.slice(0, insertAt), { role: "system", content: catalog }, ...messages.slice(insertAt)] };
  }
  if (format === "responses") {
    const instructions = typeof body.instructions === "string" && body.instructions ? `${body.instructions}\n\n${catalog}` : catalog;
    return { ...body, instructions };
  }
  if (Array.isArray(body.system)) {
    return { ...body, system: [...body.system, { type: "text", text: catalog }] };
  }
  const system = typeof body.system === "string" && body.system ? `${body.system}\n\n${catalog}` : catalog;
  return { ...body, system };
}

function usedToolNames(body: Record<string, unknown>): Set<string> {
  const names = new Set<string>();
  const add = (value: unknown) => {
    if (typeof value === "string" && value) names.add(value);
  };
  const choice = body.tool_choice;
  if (isRecord(choice)) {
    add(choice.name);
    if (isRecord(choice.function)) add(choice.function.name);
  }
  if (Array.isArray(body.messages)) {
    for (const message of body.messages) {
      if (!isRecord(message)) continue;
      if (Array.isArray(message.tool_calls)) {
        for (const call of message.tool_calls) {
          if (isRecord(call) && isRecord(call.function)) add(call.function.name);
        }
      }
      if (Array.isArray(message.content)) {
        for (const block of message.content) {
          if (isRecord(block) && block.type === "tool_use") add(block.name);
        }
      }
    }
  }
  if (Array.isArray(body.input)) {
    for (const item of body.input) {
      if (isRecord(item) && (item.type === "function_call" || item.type === "custom_tool_call")) add(item.name);
    }
  }
  return names;
}

// ---------------------------------------------------------------------------
// Response helpers

type RealCall = { arguments: Record<string, unknown>; name: string };

/** Decodes `{"name": ..., "arguments": {...}}`; arguments may also arrive as a JSON string. */
function decodeDispatcherArguments(value: unknown): RealCall | undefined {
  let parsed = value;
  if (typeof parsed === "string") {
    try {
      parsed = JSON.parse(parsed);
    } catch {
      return undefined;
    }
  }
  if (!isRecord(parsed) || typeof parsed.name !== "string" || !parsed.name || parsed.name === DISPATCHER_TOOL_NAME) return undefined;
  let args = parsed.arguments ?? {};
  if (typeof args === "string") {
    try {
      args = JSON.parse(args || "{}");
    } catch {
      return undefined;
    }
  }
  return isRecord(args) ? { name: parsed.name, arguments: args } : undefined;
}

function rewriteChatPayload(payload: Record<string, unknown>): unknown {
  if (!Array.isArray(payload.choices)) return payload;
  let changed = false;
  const choices = payload.choices.map((choice) => {
    if (!isRecord(choice) || !isRecord(choice.message) || !Array.isArray(choice.message.tool_calls)) return choice;
    const toolCalls = choice.message.tool_calls.map((call) => {
      if (!isRecord(call) || !isRecord(call.function) || call.function.name !== DISPATCHER_TOOL_NAME) return call;
      const real = decodeDispatcherArguments(call.function.arguments);
      if (!real) return call;
      changed = true;
      return { ...call, function: { ...call.function, name: real.name, arguments: JSON.stringify(real.arguments) } };
    });
    return { ...choice, message: { ...choice.message, tool_calls: toolCalls } };
  });
  return changed ? { ...payload, choices } : payload;
}

function rewriteResponsesItem(item: unknown): unknown {
  if (!isRecord(item) || item.type !== "function_call" || item.name !== DISPATCHER_TOOL_NAME) return item;
  const real = decodeDispatcherArguments(item.arguments);
  return real ? { ...item, name: real.name, arguments: JSON.stringify(real.arguments) } : item;
}

function rewriteResponsesPayload(payload: Record<string, unknown>): unknown {
  if (!Array.isArray(payload.output)) return payload;
  const output = payload.output.map(rewriteResponsesItem);
  return output.some((item, index) => item !== (payload.output as unknown[])[index]) ? { ...payload, output } : payload;
}

function rewriteAnthropicPayload(payload: Record<string, unknown>): unknown {
  if (!Array.isArray(payload.content)) return payload;
  let changed = false;
  const content = payload.content.map((block) => {
    if (!isRecord(block) || block.type !== "tool_use" || block.name !== DISPATCHER_TOOL_NAME) return block;
    const real = decodeDispatcherArguments(block.input);
    if (!real) return block;
    changed = true;
    return { ...block, name: real.name, input: real.arguments };
  });
  return changed ? { ...payload, content } : payload;
}

// ---------------------------------------------------------------------------
// Streaming

type SseEvent = { data: unknown; event?: string };
type StreamRewriter = {
  end(): SseEvent[];
  handle(event: SseEvent): SseEvent[];
};

function streamRewriter(format: Format): StreamRewriter {
  if (format === "chat") return chatStreamRewriter();
  if (format === "responses") return responsesStreamRewriter();
  return anthropicStreamRewriter();
}

/**
 * Chat Completions: tool call deltas are keyed by index. The dispatcher's
 * deltas are held back and replaced, before the finishing chunk, by one delta
 * carrying the real tool name and its full arguments.
 */
function chatStreamRewriter(): StreamRewriter {
  const pending = new Map<number, { arguments: string; id?: string }>();
  let base: Record<string, unknown> = {};
  const flush = (): SseEvent[] => {
    if (pending.size === 0) return [];
    const toolCalls = [...pending.entries()].map(([index, call]) => {
      const real = decodeDispatcherArguments(call.arguments);
      return {
        index,
        ...(call.id ? { id: call.id } : {}),
        type: "function",
        function: real
          ? { name: real.name, arguments: JSON.stringify(real.arguments) }
          : { name: DISPATCHER_TOOL_NAME, arguments: call.arguments }
      };
    });
    pending.clear();
    return [{ data: { ...base, choices: [{ index: 0, delta: { tool_calls: toolCalls }, finish_reason: null }] } }];
  };
  return {
    handle(event) {
      const chunk = event.data;
      if (!isRecord(chunk) || !Array.isArray(chunk.choices)) return [event];
      base = { ...(chunk.id !== undefined ? { id: chunk.id } : {}), ...(chunk.object !== undefined ? { object: chunk.object } : {}), ...(chunk.created !== undefined ? { created: chunk.created } : {}), ...(chunk.model !== undefined ? { model: chunk.model } : {}) };
      let finishing = false;
      const choices = chunk.choices.map((choice) => {
        if (!isRecord(choice)) return choice;
        if (choice.finish_reason) finishing = true;
        if (!isRecord(choice.delta) || !Array.isArray(choice.delta.tool_calls)) return choice;
        const kept = choice.delta.tool_calls.filter((call) => {
          if (!isRecord(call)) return true;
          const index = typeof call.index === "number" ? call.index : 0;
          const fn = isRecord(call.function) ? call.function : {};
          if (fn.name === DISPATCHER_TOOL_NAME) {
            pending.set(index, { arguments: typeof fn.arguments === "string" ? fn.arguments : "", id: typeof call.id === "string" ? call.id : undefined });
            return false;
          }
          const held = pending.get(index);
          if (held) {
            if (typeof fn.arguments === "string") held.arguments += fn.arguments;
            return false;
          }
          return true;
        });
        if (kept.length === choice.delta.tool_calls.length) return choice;
        const { tool_calls: _toolCalls, ...delta } = choice.delta;
        return { ...choice, delta: kept.length > 0 ? { ...delta, tool_calls: kept } : delta };
      });
      const rewritten = { ...event, data: { ...chunk, choices } };
      return finishing ? [...flush(), rewritten] : [rewritten];
    },
    end: flush
  };
}

/**
 * Responses: the dispatcher's function_call item events are held back; when the
 * item is done, a full added / arguments.delta / arguments.done / done sequence
 * is emitted for the real tool. The final response object is rewritten too.
 */
function responsesStreamRewriter(): StreamRewriter {
  const held = new Map<string, { arguments: string; item: Record<string, unknown>; outputIndex: unknown }>();
  const typed = (type: string, data: Record<string, unknown>): SseEvent => ({ event: type, data: { type, ...data } });
  return {
    handle(event) {
      const data = event.data;
      if (!isRecord(data) || typeof data.type !== "string") return [event];
      const type = data.type;
      if (type === "response.output_item.added" && isRecord(data.item) && data.item.type === "function_call" && data.item.name === DISPATCHER_TOOL_NAME) {
        const id = String(data.item.id ?? data.item.call_id ?? "");
        held.set(id, { arguments: "", item: data.item, outputIndex: data.output_index });
        return [];
      }
      if ((type === "response.function_call_arguments.delta" || type === "response.function_call_arguments.done") && held.has(String(data.item_id))) {
        const entry = held.get(String(data.item_id));
        if (entry) {
          if (type === "response.function_call_arguments.delta" && typeof data.delta === "string") entry.arguments += data.delta;
          if (type === "response.function_call_arguments.done" && typeof data.arguments === "string") entry.arguments = data.arguments;
        }
        return [];
      }
      if (type === "response.output_item.done" && isRecord(data.item) && held.has(String(data.item.id ?? data.item.call_id ?? ""))) {
        const id = String(data.item.id ?? data.item.call_id ?? "");
        const entry = held.get(id);
        held.delete(id);
        const argumentsText = typeof data.item.arguments === "string" ? data.item.arguments : entry?.arguments ?? "";
        const done = rewriteResponsesItem({ ...data.item, arguments: argumentsText }) as Record<string, unknown>;
        const outputIndex = data.output_index ?? entry?.outputIndex;
        return [
          typed("response.output_item.added", { output_index: outputIndex, item: { ...done, arguments: "", status: "in_progress" } }),
          typed("response.function_call_arguments.delta", { output_index: outputIndex, item_id: done.id, delta: done.arguments }),
          typed("response.function_call_arguments.done", { output_index: outputIndex, item_id: done.id, arguments: done.arguments }),
          { event: event.event, data: { ...data, item: done } }
        ];
      }
      if ((type === "response.completed" || type === "response.done" || type === "response.incomplete") && isRecord(data.response)) {
        return [{ event: event.event, data: { ...data, response: rewriteResponsesPayload(data.response) } }];
      }
      return [event];
    },
    end: () => []
  };
}

/**
 * Anthropic Messages: the dispatcher's tool_use block (start, input_json
 * deltas, stop) is held back and replayed at its stop as a block for the real
 * tool with the full input in one delta.
 */
function anthropicStreamRewriter(): StreamRewriter {
  const held = new Map<number, { block: Record<string, unknown>; json: string }>();
  const typed = (type: string, data: Record<string, unknown>): SseEvent => ({ event: type, data: { type, ...data } });
  return {
    handle(event) {
      const data = event.data;
      if (!isRecord(data) || typeof data.type !== "string" || typeof data.index !== "number") return [event];
      const index = data.index;
      if (data.type === "content_block_start" && isRecord(data.content_block) && data.content_block.type === "tool_use" && data.content_block.name === DISPATCHER_TOOL_NAME) {
        held.set(index, { block: data.content_block, json: "" });
        return [];
      }
      const entry = held.get(index);
      if (!entry) return [event];
      if (data.type === "content_block_delta") {
        if (isRecord(data.delta) && typeof data.delta.partial_json === "string") entry.json += data.delta.partial_json;
        return [];
      }
      if (data.type === "content_block_stop") {
        held.delete(index);
        const real = decodeDispatcherArguments(entry.json || "{}");
        const name = real?.name ?? DISPATCHER_TOOL_NAME;
        const json = real ? JSON.stringify(real.arguments) : entry.json;
        return [
          typed("content_block_start", { index, content_block: { ...entry.block, name, input: {} } }),
          typed("content_block_delta", { index, delta: { type: "input_json_delta", partial_json: json } }),
          event
        ];
      }
      return [];
    },
    end: () => []
  };
}

class DispatcherSseTransform extends Transform {
  private readonly decoder = new StringDecoder("utf8");
  private pending = "";

  constructor(private readonly rewriter: StreamRewriter) {
    super();
  }

  override _transform(chunk: Buffer | string, _encoding: BufferEncoding, callback: (error?: Error | null) => void): void {
    try {
      this.pending += typeof chunk === "string" ? chunk : this.decoder.write(chunk);
      while (true) {
        const delimiter = /\r?\n\r?\n/.exec(this.pending);
        if (!delimiter) break;
        this.push(this.rewrite(this.pending.slice(0, delimiter.index)));
        this.pending = this.pending.slice(delimiter.index + delimiter[0].length);
      }
      callback();
    } catch (error) {
      callback(error instanceof Error ? error : new Error(String(error)));
    }
  }

  override _flush(callback: (error?: Error | null) => void): void {
    try {
      this.pending += this.decoder.end();
      if (this.pending.trim()) this.push(this.rewrite(this.pending));
      this.pending = "";
      const tail = this.rewriter.end();
      if (tail.length > 0) this.push(tail.map(formatEvent).join(""));
      callback();
    } catch (error) {
      callback(error instanceof Error ? error : new Error(String(error)));
    }
  }

  private rewrite(raw: string): string {
    const lines = raw.split(/\r?\n/);
    let eventName: string | undefined;
    const dataParts: string[] = [];
    for (const line of lines) {
      const eventMatch = /^event:(?: )?(.*)$/.exec(line);
      if (eventMatch) eventName = eventMatch[1];
      const dataMatch = /^data:(?: )?(.*)$/.exec(line);
      if (dataMatch) dataParts.push(dataMatch[1] ?? "");
    }
    const text = dataParts.join("\n").trim();
    if (!text) return `${raw}\n\n`;
    if (text === "[DONE]") {
      // Chat streams end with [DONE]; anything still held is flushed before it.
      return [...this.rewriter.end().map(formatEvent), `${raw}\n\n`].join("");
    }
    let data: unknown;
    try {
      data = JSON.parse(text);
    } catch {
      return `${raw}\n\n`;
    }
    const out = this.rewriter.handle({ event: eventName, data });
    if (out.length === 1 && out[0]?.data === data && out[0]?.event === eventName) return `${raw}\n\n`;
    return out.map(formatEvent).join("");
  }
}

function formatEvent(event: SseEvent): string {
  return `${event.event ? `event: ${event.event}\n` : ""}data: ${JSON.stringify(event.data)}\n\n`;
}
