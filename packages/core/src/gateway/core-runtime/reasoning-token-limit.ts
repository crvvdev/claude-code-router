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

/** The Responses API rejects smaller output limits: "Expected a value >= 16". */
export const OPENAI_MIN_OUTPUT_TOKENS = 16;

/**
 * Output-token parameters for OpenAI targets:
 * - Reasoning models (gpt-5 and later, o-series) reject `max_tokens` on Chat
 *   Completions ("Use 'max_completion_tokens' instead"). The gateway always
 *   maps Anthropic `max_tokens` to Chat `max_tokens`, so it is renamed for
 *   those models. Other models keep `max_tokens`, since many OpenAI-compatible
 *   providers do not accept `max_completion_tokens`.
 * - The Responses API, and OpenAI reasoning models on any API, require an
 *   output limit of at least 16 tokens. Claude Code's model probe sends
 *   `max_tokens: 1`, so smaller limits are raised to 16.
 */
export function applyReasoningTokenLimit(input: ReasoningTokenLimitInput): UpstreamRequest {
  const upstreamRequest = input.upstreamRequest;
  const body = upstreamRequest.body;
  if ((upstreamRequest.bodyEncoding ?? "json") !== "json" || !isRecord(body)) {
    return upstreamRequest;
  }
  const type = input.targetProviderConfig?.type?.trim().toLowerCase();
  const reasoning = isReasoningModel(body.model);
  let next: Record<string, unknown> = body;

  if (type === "openai_chat_completions" && reasoning && "max_tokens" in next) {
    const { max_tokens: maxTokens, ...rest } = next;
    next = { ...rest, max_completion_tokens: rest.max_completion_tokens ?? maxTokens };
  }

  if (type === "openai_responses" || reasoning) {
    for (const field of ["max_output_tokens", "max_completion_tokens", "max_tokens"]) {
      const value = next[field];
      if (typeof value === "number" && Number.isFinite(value) && value < OPENAI_MIN_OUTPUT_TOKENS) {
        next = { ...next, [field]: OPENAI_MIN_OUTPUT_TOKENS };
      }
    }
  }

  return next === body ? upstreamRequest : { ...upstreamRequest, body: next };
}
