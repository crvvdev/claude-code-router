import { isOpenAiReasoningModel as isReasoningModel } from "@ccr/core/providers/openai-reasoning-models";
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

type StopTarget = "anthropic" | "chat" | "gemini" | "responses";

/**
 * Some OpenAI targets reject stop sequences outright:
 * - The Responses API has no `stop` parameter ("Responses does not support
 *   stop sequences").
 * - Chat Completions rejects `stop` for reasoning models (gpt-5 and later, o-series).
 * - Any other provider serving those models (e.g. OpenCode Go's Anthropic
 *   /messages endpoint, which translates to Responses) rejects them the same
 *   way, so they are dropped for gpt-5* / o-series models whatever the
 *   provider type.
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
  const model = requestModel(upstreamRequest);
  if (!stopUnsupported(input.targetProviderConfig?.type, model, upstreamRequest.url) || !hasStopFields(body)) {
    return upstreamRequest;
  }
  const { stop: _stop, stop_sequences: _stopSequences, stopSequences: _camel, ...rest } = body;
  if (isRecord(rest.generationConfig) && "stopSequences" in rest.generationConfig) {
    const { stopSequences: _gemini, ...generationConfig } = rest.generationConfig;
    rest.generationConfig = generationConfig;
  }
  console.debug(
    `[gateway] dropped unsupported stop sequences for ${input.targetProviderConfig?.type ?? "unknown"} model ${String(model)}`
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
  const target = payloadFormat(input.targetProviderConfig?.type);
  if (!target || !input.upstreamRequest || !stopUnsupported(input.targetProviderConfig?.type, requestModel(input.upstreamRequest), input.upstreamRequest.url)) {
    return payload;
  }
  if (isRecord(requestBody) && hasStopFields(requestBody)) {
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
  if (target === "gemini") {
    return truncateGeminiPayload(payload, stops);
  }
  return target === "responses"
    ? truncateResponsesPayload(payload, stops)
    : truncateChatPayload(payload, stops);
}

/**
 * Cuts a non-streaming payload of the given protocol at the first stop
 * sequence, as the provider would have done had it accepted them.
 */
export function truncatePayloadAtStopSequences(
  protocol: string | undefined,
  payload: unknown,
  stops: readonly string[]
): unknown {
  const target = payloadFormat(protocol);
  if (!target || !isRecord(payload) || stops.length === 0) {
    return payload;
  }
  const list = [...stops];
  if (target === "anthropic") {
    return truncateAnthropicPayload(payload, list);
  }
  if (target === "gemini") {
    return truncateGeminiPayload(payload, list);
  }
  return target === "responses"
    ? truncateResponsesPayload(payload, list)
    : truncateChatPayload(payload, list);
}

/**
 * The Responses API never takes stop sequences. Every other protocol is
 * judged by the model: OpenAI reasoning models reject them on Chat
 * Completions, and Anthropic- or Gemini-compatible gateways that serve those
 * models by translating to Responses reject them too.
 *
 * OpenCode (Zen/Console and Go) translates every text model to its native
 * API, and many of its models are served natively on Responses whatever their
 * name (Grok, Muse Ember, SubQ Savant, ...). Those reject stop sequences on
 * every endpoint with "stop: Responses does not support stop sequences", and
 * the model list changes too often to keep a name list, so stop sequences are
 * dropped (and emulated on non-streaming responses) for every request to an
 * official OpenCode endpoint.
 */
function stopUnsupported(providerType: string | undefined, model: unknown, url?: string): boolean {
  return providerType?.trim().toLowerCase() === "openai_responses" ||
    isReasoningModel(model) ||
    isOfficialOpenCodeInferenceUrl(url);
}

function isOfficialOpenCodeInferenceUrl(value: string | undefined): boolean {
  if (!value) {
    return false;
  }
  try {
    const url = new URL(value);
    return url.protocol === "https:" &&
      url.hostname === "opencode.ai" &&
      /^\/(?:zen|inference)(?:\/|$)/.test(url.pathname);
  } catch {
    return false;
  }
}

function payloadFormat(providerType: string | undefined): StopTarget | undefined {
  const type = providerType?.trim().toLowerCase() ?? "";
  if (type === "openai_responses") {
    return "responses";
  }
  if (type === "openai_chat_completions") {
    return "chat";
  }
  if (type === "anthropic_messages") {
    return "anthropic";
  }
  if (type.startsWith("gemini")) {
    return "gemini";
  }
  return undefined;
}

function requestModel(request: UpstreamRequest): unknown {
  if (isRecord(request.body) && typeof request.body.model === "string") {
    return request.body.model;
  }
  // Gemini carries the model in the URL: .../models/<model>:generateContent
  const match = /\/models\/([^/:?]+)/.exec(request.url);
  return match ? decodeURIComponent(match[1]) : undefined;
}

function hasStopFields(body: Record<string, unknown>): boolean {
  return "stop" in body ||
    "stop_sequences" in body ||
    "stopSequences" in body ||
    (isRecord(body.generationConfig) && "stopSequences" in body.generationConfig);
}

export { isOpenAiReasoningModel as isReasoningModel } from "@ccr/core/providers/openai-reasoning-models";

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

function truncateGeminiPayload(payload: Record<string, unknown>, stops: string[]): unknown {
  if (!Array.isArray(payload.candidates)) {
    return payload;
  }
  let changed = false;
  const candidates = payload.candidates.map((candidate) => {
    if (!isRecord(candidate) || !isRecord(candidate.content) || !Array.isArray(candidate.content.parts)) {
      return candidate;
    }
    const parts: unknown[] = [];
    let stopped = false;
    for (const part of candidate.content.parts) {
      if (isRecord(part) && typeof part.text === "string" && part.thought !== true) {
        const index = findStop(part.text, stops);
        if (index !== -1) {
          stopped = true;
          parts.push({ ...part, text: part.text.slice(0, index) });
          break;
        }
      }
      parts.push(part);
    }
    if (!stopped) {
      return candidate;
    }
    changed = true;
    return { ...candidate, finishReason: "STOP", content: { ...candidate.content, parts } };
  });
  return changed ? { ...payload, candidates } : payload;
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
