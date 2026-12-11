import assert from "node:assert/strict";
import test from "node:test";
import { applyReasoningTokenLimit } from "@ccr/core/gateway/core-runtime/reasoning-token-limit.ts";
import { isReasoningModel } from "@ccr/core/gateway/core-runtime/unsupported-stop-sequences.ts";
import { createGatewayPlugin } from "@ccr/core/gateway/core-runtime/upstream-header-sanitizer.ts";

function input(type, body) {
  return {
    targetProviderConfig: { type },
    upstreamRequest: { body, bodyEncoding: "json", headers: {}, method: "POST", url: "https://provider.example/v1/chat/completions" }
  };
}

test("reasoning model names include gpt-5 and later and the o-series", () => {
  for (const model of ["gpt-5", "gpt-5.6-luna", "gpt-6.2-astra", "openai/gpt-6", "gpt-10-mini", "o1", "o3-mini", "o4-mini"]) {
    assert.equal(isReasoningModel(model), true, model);
  }
  for (const model of ["gpt-4.1", "gpt-4o", "gpt-50x", "omni", "claude-sonnet-4-5", "deepseek-chat", undefined]) {
    assert.equal(isReasoningModel(model), false, String(model));
  }
});

test("Chat Completions reasoning models get max_completion_tokens instead of max_tokens", () => {
  const request = input("openai_chat_completions", { model: "gpt-6.2-astra", messages: [], max_tokens: 1 });

  const result = applyReasoningTokenLimit(request);

  assert.equal("max_tokens" in result.body, false);
  assert.equal(result.body.max_completion_tokens, 1);
  assert.equal(request.upstreamRequest.body.max_tokens, 1);
});

test("other models, other protocols and bodies without max_tokens pass through", () => {
  for (const request of [
    input("openai_chat_completions", { model: "gpt-4.1", messages: [], max_tokens: 5 }),
    input("anthropic_messages", { model: "gpt-6.2-astra", messages: [], max_tokens: 5 }),
    input("openai_chat_completions", { model: "gpt-6.2-astra", messages: [], max_completion_tokens: 5 })
  ]) {
    assert.equal(applyReasoningTokenLimit(request), request.upstreamRequest);
  }
});

test("gateway boundary plugin registers the reasoning token limit hook", async () => {
  const hook = createGatewayPlugin().providerHooks.find((item) => item.key === "ccr-reasoning-token-limit");
  assert.ok(hook);
  const result = await hook.transformRequest(input("openai_chat_completions", { model: "gpt-5", messages: [], max_tokens: 9 }));
  assert.equal(result.value.body.max_completion_tokens, 9);
});
