/**
 * OpenAI reasoning models: gpt-5 and every later major version (gpt-6.2-…,
 * gpt-10…) and the o-series. They reject several classic Chat Completions
 * parameters and, for some models, function tools with reasoning on
 * /v1/chat/completions, so CCR prefers the Responses API for them.
 */
export function isOpenAiReasoningModel(model: unknown): boolean {
  if (typeof model !== "string") {
    return false;
  }
  const name = model.trim().toLowerCase().split("/").pop() ?? "";
  return /^(?:gpt-(?:[5-9]|[1-9]\d+)|o[1-9])(?:[-._]|$)/.test(name);
}
