import assert from "node:assert/strict";
import test from "node:test";
import { providerCapabilityForClientProtocol, providerProtocolForClientProtocol } from "@ccr/core/providers/runtime-topology.ts";
import { prepareGatewayUpstreamAttemptForTest } from "@ccr/core/gateway/upstream/executor.ts";

const baseUrl = "https://api.openai.com/v1";
const provider = {
  id: "openai", name: "OpenAI", api_base_url: baseUrl, api_key: "test-key",
  models: ["gpt-5.6-luna", "gpt-4.1"], type: "openai_responses",
  capabilities: [
    { baseUrl, source: "detected", type: "openai_chat_completions" },
    { baseUrl, source: "detected", type: "openai_responses" }
  ]
};

test("reasoning models prefer a provider's Responses capability over Chat Completions", () => {
  assert.equal(providerCapabilityForClientProtocol(provider, "anthropic_messages", "gpt-5.6-luna").type, "openai_responses");
  assert.equal(providerCapabilityForClientProtocol(provider, "anthropic_messages", "gpt-6.2-astra").type, "openai_responses");
  assert.equal(providerCapabilityForClientProtocol(provider, "openai_chat_completions", "o3").type, "openai_responses");
  assert.equal(providerProtocolForClientProtocol(provider, "anthropic_messages", "gpt-5.6-luna"), "openai_responses");
});

test("other models and calls without a model keep the existing order", () => {
  assert.equal(providerCapabilityForClientProtocol(provider, "anthropic_messages", "gpt-4.1").type, "openai_chat_completions");
  assert.equal(providerCapabilityForClientProtocol(provider, "anthropic_messages").type, "openai_chat_completions");
  assert.equal(providerCapabilityForClientProtocol(provider, "openai_chat_completions", "gpt-4.1").type, "openai_chat_completions");
});

test("an Anthropic capability still wins for reasoning models", () => {
  const withAnthropic = {
    ...provider,
    capabilities: [...provider.capabilities, { baseUrl: "https://opencode.ai/zen/go/v1", source: "detected", type: "anthropic_messages" }]
  };
  assert.equal(providerCapabilityForClientProtocol(withAnthropic, "anthropic_messages", "gpt-5.6-luna").type, "anthropic_messages");
});

test("request routing sends a bare reasoning model to the Responses capability", () => {
  const config = { Providers: [provider], Router: { fallback: { mode: "off", models: [], retryCount: 0 }, rules: [] }, virtualModelProfiles: [] };
  const body = (model) => ({ model, max_tokens: 64, messages: [{ role: "user", content: "hello" }] });

  const luna = prepareGatewayUpstreamAttemptForTest({
    body: body("OpenAI/gpt-5.6-luna"), config, headers: {}, method: "POST", path: "/v1/messages", routedModel: "OpenAI/gpt-5.6-luna"
  });
  assert.equal(luna.headers["x-target-provider"], "provider-openai::openai_responses");

  const classic = prepareGatewayUpstreamAttemptForTest({
    body: body("OpenAI/gpt-4.1"), config, headers: {}, method: "POST", path: "/v1/messages", routedModel: "OpenAI/gpt-4.1"
  });
  assert.equal(classic.headers["x-target-provider"], "provider-openai::openai_chat_completions");
});

test("compiled Chat Completions entries leave out reasoning models when Responses is available", async () => {
  const { toCoreGatewayProviders } = await import("@ccr/core/providers/runtime-topology.ts");
  const compiled = toCoreGatewayProviders(provider);
  const byType = Object.fromEntries(compiled.map((item) => [item.type, item.models]));
  assert.deepEqual(byType.openai_responses, ["gpt-5.6-luna", "gpt-4.1"]);
  assert.deepEqual(byType.openai_chat_completions, ["gpt-4.1"]);

  const chatOnly = { ...provider, capabilities: [provider.capabilities[0]] };
  assert.deepEqual(toCoreGatewayProviders(chatOnly)[0].models, ["gpt-5.6-luna", "gpt-4.1"]);

  const reasoningOnly = { ...provider, models: ["gpt-5.6-luna"] };
  assert.deepEqual(toCoreGatewayProviders(reasoningOnly).map((item) => item.type), ["openai_responses"]);
});
