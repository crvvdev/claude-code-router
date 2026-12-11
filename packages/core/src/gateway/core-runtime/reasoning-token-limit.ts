import { isReasoningModel } from "@ccr/core/gateway/core-runtime/unsupported-stop-sequences";
import { isRecord } from "@ccr/core/gateway/internal/value";

type UpstreamRequest = {
  body?: unknown;
  bodyEncoding?: "bytes" | "form" | "json" | "none" | "text";
  headers?: Record<string, string>;
  method?: string;
  url: string;
};

export type ReasoningTokenLimitInput = {
  targetProviderConfig?: {
    type?: string;
  };
  upstreamRequest: UpstreamRequest;
};

/**
 * OpenAI reasoning models (gpt-5 and later, o-series) reject `max_tokens` on
 * Chat Completions: "Unsupported parameter: 'max_tokens' is not supported with
 * this model. Use 'max_completion_tokens' instead." The gateway always maps
 * Anthropic `max_tokens` to Chat `max_tokens`, so it is renamed here for those
 * models. Other models keep `max_tokens`, since many OpenAI-compatible
 * providers do not accept `max_completion_tokens`.
 */
export function applyReasoningTokenLimit(input: ReasoningTokenLimitInput): UpstreamRequest {
  const upstreamRequest = input.upstreamRequest;
  const body = upstreamRequest.body;
  if (input.targetProviderConfig?.type?.trim().toLowerCase() !== "openai_chat_completions") {
    return upstreamRequest;
  }
  if ((upstreamRequest.bodyEncoding ?? "json") !== "json" || !isRecord(body) || !("max_tokens" in body)) {
    return upstreamRequest;
  }
  if (!isReasoningModel(body.model)) {
    return upstreamRequest;
  }
  const { max_tokens: maxTokens, ...rest } = body;
  return {
    ...upstreamRequest,
    body: {
      ...rest,
      max_completion_tokens: rest.max_completion_tokens ?? maxTokens
    }
  };
}
