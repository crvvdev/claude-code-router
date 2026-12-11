import { isRecord } from "@ccr/core/gateway/internal/value";

type UpstreamRequest = {
  body?: unknown;
  bodyEncoding?: "bytes" | "form" | "json" | "none" | "text";
  headers?: Record<string, string>;
  method?: string;
  url: string;
};

export type UnsupportedStopRequestInput = {
  targetProviderConfig?: {
    type?: string;
  };
  upstreamRequest: UpstreamRequest;
};

export type UnsupportedStopResponseInput = {
  request?: {
    body?: unknown;
  };
  standardRequest?: unknown;
  streaming?: boolean;
  targetProviderConfig?: {
    type?: string;
  };
  upstreamPayload: unknown;
  upstreamRequest?: UpstreamRequest;
};

type StopTarget = "anthropic" | "chat" | "responses";

/**
 * Some OpenAI targets reject stop sequences outright:
 * - The Responses API has no `stop` parameter ("Responses does not support
 *   stop sequences").
 * - Chat Completions rejects `stop` for reasoning models (gpt-5*, o1/o3/o4*).
 * - Anthropic-compatible endpoints that serve those models by translating to
 *   Responses (e.g. OpenCode Go's /messages) reject `stop_sequences` the same
 *   way, so they are dropped for gpt-5* / o-series models there too.
 *
 * Anthropic clients send `stop_sequences` anyway (Claude Code's auto-mode
 * classifier uses `["</block>"]`), and the gateway converts it to `stop`. The
 * parameter is dropped before the request goes upstream, so the call succeeds.
 */
export function applyUnsupportedStopRemoval(input: UnsupportedStopRequestInput): UpstreamRequest {
  const upstreamRequest = input.upstreamRequest;
  const body = upstreamRequest.body;
  if ((upstreamRequest.bodyEncoding ?? "json") !== "json" || !isRecord(body)) {
    return upstreamRequest;
  }
  if (!stopUnsupportedTarget(input.targetProviderConfig?.type, body.model)) {
    return upstreamRequest;
  }
  if (!("stop" in body) && !("stop_sequences" in body)) {
    return upstreamRequest;
  }
  const { stop: _stop, stop_sequences: _stopSequences, ...rest } = body;
  console.debug(
    `[gateway] dropped unsupported stop sequences for ${input.targetProviderConfig?.type} model ${String(body.model)}`
  );
  return {
    ...upstreamRequest,
    body: rest
  };
}

/**
 * Emulates the dropped stop sequences on non-streaming responses: text is cut
 * at the first stop sequence (the sequence itself is excluded, as Anthropic
 * does) and any output after it is discarded. Streaming responses pass through
 * unchanged.
 */
export function applyStopSequenceEmulation(input: UnsupportedStopResponseInput): unknown {
  const payload = input.upstreamPayload;
  if (input.streaming === true || !isRecord(payload)) {
    return payload;
  }
  const requestBody = input.upstreamRequest?.body;
  const target = stopUnsupportedTarget(
    input.targetProviderConfig?.type,
    isRecord(requestBody) ? requestBody.model : undefined
  );
  if (!target) {
    return payload;
  }
  if (isRecord(requestBody) && ("stop" in requestBody || "stop_sequences" in requestBody)) {
    // Stop sequences went upstream, so the provider applied them itself.
    return payload;
  }
  const stops = requestedStops(input);
  if (stops.length === 0) {
    return payload;
  }
  if (target === "anthropic") {
    return truncateAnthropicPayload(payload, stops);
  }
  return target === "responses"
    ? truncateResponsesPayload(payload, stops)
    : truncateChatPayload(payload, stops);
}

function stopUnsupportedTarget(providerType: string | undefined, model: unknown): StopTarget | undefined {
  const type = providerType?.trim().toLowerCase();
  if (type === "openai_responses") {
    return "responses";
  }
  if (type === "openai_chat_completions" && isReasoningModel(model)) {
    return "chat";
  }
  if (type === "anthropic_messages" && isReasoningModel(model)) {
    return "anthropic";
  }
  return undefined;
}

function isReasoningModel(model: unknown): boolean {
  if (typeof model !== "string") {
    return false;
  }
  const name = model.trim().toLowerCase().split("/").pop() ?? "";
  return /^(?:gpt-5|o[134])(?:[-._]|$)/.test(name);
}

function stopSequences(value: unknown): string[] {
  const list = Array.isArray(value) ? value : [value];
  return list.filter((item): item is string => typeof item === "string" && item.length > 0);
}

function requestedStops(input: UnsupportedStopResponseInput): string[] {
  const standard = isRecord(input.standardRequest) ? stopSequences(input.standardRequest.stop) : [];
  if (standard.length > 0) {
    return standard;
  }
  // Same-protocol passthrough has no standard request; read the client body.
  const body = input.request?.body;
  return isRecord(body) ? stopSequences(body.stop_sequences ?? body.stop) : [];
}

function findStopMatch(text: string, stops: string[]): { index: number; stop: string } | undefined {
  let match: { index: number; stop: string } | undefined;
  for (const stop of stops) {
    const index = text.indexOf(stop);
    if (index !== -1 && (!match || index < match.index)) {
      match = { index, stop };
    }
  }
  return match;
}

function truncateAnthropicPayload(payload: Record<string, unknown>, stops: string[]): unknown {
  if (!Array.isArray(payload.content)) {
    return payload;
  }
  const content: unknown[] = [];
  let matched: string | undefined;
  for (const block of payload.content) {
    if (isRecord(block) && block.type === "text" && typeof block.text === "string") {
      const match = findStopMatch(block.text, stops);
      if (match) {
        matched = match.stop;
        content.push({ ...block, text: block.text.slice(0, match.index) });
        break;
      }
    }
    content.push(block);
  }
  if (matched === undefined) {
    return payload;
  }
  return {
    ...payload,
    content,
    stop_reason: "stop_sequence",
    stop_sequence: matched
  };
}

function findStop(text: string, stops: string[]): number {
  let index = -1;
  for (const stop of stops) {
    const found = text.indexOf(stop);
    if (found !== -1 && (index === -1 || found < index)) {
      index = found;
    }
  }
  return index;
}

function truncateResponsesPayload(payload: Record<string, unknown>, stops: string[]): unknown {
  if (!Array.isArray(payload.output)) {
    return payload;
  }
  const output: unknown[] = [];
  let stopped = false;
  for (const item of payload.output) {
    if (stopped) {
      break;
    }
    if (!isRecord(item) || item.type !== "message" || !Array.isArray(item.content)) {
      output.push(item);
      continue;
    }
    const content: unknown[] = [];
    for (const part of item.content) {
      if (stopped) {
        break;
      }
      if (isRecord(part) && part.type === "output_text" && typeof part.text === "string") {
        const index = findStop(part.text, stops);
        if (index !== -1) {
          stopped = true;
          content.push({ ...part, text: part.text.slice(0, index) });
          continue;
        }
      }
      content.push(part);
    }
    output.push(stopped ? { ...item, content } : item);
  }
  if (!stopped) {
    return payload;
  }
  const next: Record<string, unknown> = { ...payload, output };
  if (typeof payload.output_text === "string") {
    const index = findStop(payload.output_text, stops);
    if (index !== -1) {
      next.output_text = payload.output_text.slice(0, index);
    }
  }
  return next;
}

function truncateChatPayload(payload: Record<string, unknown>, stops: string[]): unknown {
  if (!Array.isArray(payload.choices)) {
    return payload;
  }
  let changed = false;
  const choices = payload.choices.map((choice) => {
    if (!isRecord(choice) || !isRecord(choice.message) || typeof choice.message.content !== "string") {
      return choice;
    }
    const index = findStop(choice.message.content, stops);
    if (index === -1) {
      return choice;
    }
    changed = true;
    const { tool_calls: _toolCalls, ...message } = choice.message;
    return {
      ...choice,
      finish_reason: "stop",
      message: {
        ...message,
        content: choice.message.content.slice(0, index)
      }
    };
  });
  return changed ? { ...payload, choices } : payload;
}
