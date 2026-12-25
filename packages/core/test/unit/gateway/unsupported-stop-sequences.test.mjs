import assert from "node:assert/strict";
import test from "node:test";
import {
  applyStopSequenceEmulation,
  applyUnsupportedStopRemoval
} from "@ccr/core/gateway/core-runtime/unsupported-stop-sequences.ts";
import { createGatewayPlugin } from "@ccr/core/gateway/core-runtime/upstream-header-sanitizer.ts";

function requestInput(type, body) {
  return {
    targetProviderConfig: { type },
    upstreamRequest: {
      body,
      bodyEncoding: "json",
      headers: { "content-type": "application/json" },
      method: "POST",
      url: "https://provider.example/v1/responses"
    }
  };
}

function responsesPayload(text) {
  return {
    id: "resp-test",
    object: "response",
    status: "completed",
    output: [
      { type: "reasoning", id: "rs-test", summary: [] },
      { type: "message", id: "msg-test", role: "assistant", content: [{ type: "output_text", text, annotations: [] }] },
      { type: "function_call", id: "fc-test", call_id: "call-test", name: "Bash", arguments: "{}" }
    ],
    output_text: text
  };
}

test("Responses requests drop stop sequences", () => {
  const input = requestInput("openai_responses", { model: "gpt-5.6-luna", input: [], stop: ["</block>"], max_output_tokens: 2112 });

  const result = applyUnsupportedStopRemoval(input);

  assert.equal("stop" in result.body, false);
  assert.equal(result.body.max_output_tokens, 2112);
  assert.deepEqual(input.upstreamRequest.body.stop, ["</block>"]);
});

test("Chat Completions drops stop only for reasoning models", () => {
  for (const model of ["gpt-5", "gpt-5.6-luna", "openai/gpt-5-mini", "o3", "o4-mini", "o1-preview"]) {
    const result = applyUnsupportedStopRemoval(requestInput("openai_chat_completions", { model, messages: [], stop: ["</block>"] }));
    assert.equal("stop" in result.body, false, model);
  }
  for (const model of ["gpt-4.1", "gpt-4o", "deepseek-chat", "omni-1"]) {
    const input = requestInput("openai_chat_completions", { model, messages: [], stop: ["</block>"] });
    assert.equal(applyUnsupportedStopRemoval(input), input.upstreamRequest, model);
  }
});

test("Anthropic-protocol targets drop stop_sequences only for GPT-5 / o-series models", () => {
  const gpt = applyUnsupportedStopRemoval(requestInput("anthropic_messages", { model: "gpt-5.6-luna", stop_sequences: ["</block>"] }));
  assert.equal("stop_sequences" in gpt.body, false);

  const claude = requestInput("anthropic_messages", { model: "claude-sonnet-4-5", stop_sequences: ["</block>"] });
  assert.equal(applyUnsupportedStopRemoval(claude), claude.upstreamRequest);
});

test("official OpenCode endpoints drop stop sequences for any model", () => {
  for (const [type, url] of [
    ["anthropic_messages", "https://opencode.ai/zen/go/v1/messages"],
    ["openai_chat_completions", "https://opencode.ai/zen/go/v1/chat/completions"],
    ["anthropic_messages", "https://opencode.ai/inference/go/anthropic/v1/messages"],
    ["anthropic_messages", "https://opencode.ai/zen/v1/messages"]
  ]) {
    const input = requestInput(type, { model: "muse-ember-1.1", stop_sequences: ["</block>"], stop: ["</block>"] });
    input.upstreamRequest.url = url;
    const result = applyUnsupportedStopRemoval(input);
    assert.equal("stop_sequences" in result.body, false, url);
    assert.equal("stop" in result.body, false, url);
  }

  const other = requestInput("anthropic_messages", { model: "muse-ember-1.1", stop_sequences: ["</block>"] });
  other.upstreamRequest.url = "https://opencode.ai.example.com/zen/go/v1/messages";
  assert.equal(applyUnsupportedStopRemoval(other), other.upstreamRequest);

  const upstreamRequest = requestInput("anthropic_messages", { model: "muse-ember-1.1", messages: [] }).upstreamRequest;
  upstreamRequest.url = "https://opencode.ai/zen/go/v1/messages";
  const emulated = applyStopSequenceEmulation({
    request: { body: { stop_sequences: ["</block>"] } },
    streaming: false,
    targetProviderConfig: { type: "anthropic_messages" },
    upstreamPayload: { type: "message", role: "assistant", content: [{ type: "text", text: "<block>no</block> more" }], stop_reason: "end_turn" },
    upstreamRequest
  });
  assert.deepEqual(emulated.content, [{ type: "text", text: "<block>no" }]);
  assert.equal(emulated.stop_reason, "stop_sequence");
});

test("non-streaming Anthropic output is cut at the stop sequence from the client body", () => {
  const payload = {
    type: "message",
    role: "assistant",
    content: [{ type: "text", text: "<block>no</block> more" }, { type: "tool_use", id: "t", name: "Bash", input: {} }],
    stop_reason: "end_turn",
    stop_sequence: null
  };

  const result = applyStopSequenceEmulation({
    request: { body: { stop_sequences: ["</block>"] } },
    streaming: false,
    targetProviderConfig: { type: "anthropic_messages" },
    upstreamPayload: payload,
    upstreamRequest: requestInput("anthropic_messages", { model: "gpt-5.6-luna", messages: [] }).upstreamRequest
  });

  assert.deepEqual(result.content, [{ type: "text", text: "<block>no" }]);
  assert.equal(result.stop_reason, "stop_sequence");
  assert.equal(result.stop_sequence, "</block>");
});

test("any provider type drops stop fields for GPT-5 / o-series models", () => {
  for (const type of ["gemini_generate_content", "some_custom_type", undefined]) {
    const result = applyUnsupportedStopRemoval(requestInput(type, { model: "gpt-5.6-luna", stop: ["x"], stopSequences: ["y"] }));
    assert.equal("stop" in result.body, false, String(type));
    assert.equal("stopSequences" in result.body, false, String(type));
  }

  const gemini = requestInput("gemini_generate_content", {
    contents: [],
    generationConfig: { maxOutputTokens: 10, stopSequences: ["</block>"] }
  });
  gemini.upstreamRequest.url = "https://provider.example/v1beta/models/gpt-5.6-luna:generateContent";
  const result = applyUnsupportedStopRemoval(gemini);
  assert.deepEqual(result.body.generationConfig, { maxOutputTokens: 10 });

  const geminiModel = requestInput("gemini_generate_content", { contents: [], generationConfig: { stopSequences: ["x"] } });
  geminiModel.upstreamRequest.url = "https://provider.example/v1beta/models/gemini-2.5-pro:generateContent";
  assert.equal(applyUnsupportedStopRemoval(geminiModel), geminiModel.upstreamRequest);
});

test("non-streaming Gemini output is cut at the stop sequence", () => {
  const upstreamRequest = requestInput("gemini_generate_content", { contents: [], generationConfig: {} }).upstreamRequest;
  upstreamRequest.url = "https://provider.example/v1beta/models/gpt-5:generateContent";
  const result = applyStopSequenceEmulation({
    standardRequest: { stop: ["</block>"] },
    streaming: false,
    targetProviderConfig: { type: "gemini_generate_content" },
    upstreamPayload: { candidates: [{ content: { role: "model", parts: [{ text: "<block>no</block> more" }] }, finishReason: "STOP" }] },
    upstreamRequest
  });
  assert.equal(result.candidates[0].content.parts[0].text, "<block>no");
});

test("other models, missing stop and non-JSON bodies pass through", () => {
  const gemini = requestInput("gemini_generate_content", { model: "gemini-2.5-pro", stop: ["x"] });
  assert.equal(applyUnsupportedStopRemoval(gemini), gemini.upstreamRequest);

  const noStop = requestInput("openai_responses", { model: "gpt-5", input: [] });
  assert.equal(applyUnsupportedStopRemoval(noStop), noStop.upstreamRequest);

  const bytes = requestInput("openai_responses", Buffer.from("{}"));
  bytes.upstreamRequest.bodyEncoding = "bytes";
  assert.equal(applyUnsupportedStopRemoval(bytes), bytes.upstreamRequest);
});

test("non-streaming Responses output is cut at the first stop sequence", () => {
  const payload = responsesPayload("<block>no</block>\n<reason>extra</reason>");

  const result = applyStopSequenceEmulation({
    standardRequest: { stop: ["</reason>", "</block>"] },
    streaming: false,
    targetProviderConfig: { type: "openai_responses" },
    upstreamPayload: payload,
    upstreamRequest: requestInput("openai_responses", { model: "gpt-5.6-luna", input: [] }).upstreamRequest
  });

  assert.equal(result.output.length, 2);
  assert.equal(result.output[0].type, "reasoning");
  assert.equal(result.output[1].content[0].text, "<block>no");
  assert.equal(result.output_text, "<block>no");
  assert.equal(payload.output[1].content[0].text, "<block>no</block>\n<reason>extra</reason>");
});

test("non-streaming Chat Completions output is cut at the stop sequence", () => {
  const payload = {
    choices: [{ index: 0, finish_reason: "stop", message: { role: "assistant", content: "<block>yes</block> more" } }]
  };

  const result = applyStopSequenceEmulation({
    standardRequest: { stop: "</block>" },
    streaming: false,
    targetProviderConfig: { type: "openai_chat_completions" },
    upstreamPayload: payload,
    upstreamRequest: requestInput("openai_chat_completions", { model: "gpt-5", messages: [] }).upstreamRequest
  });

  assert.equal(result.choices[0].message.content, "<block>yes");
});

test("emulation is skipped when stop went upstream, is absent, or the response streams", () => {
  const base = {
    standardRequest: { stop: ["</block>"] },
    streaming: false,
    targetProviderConfig: { type: "openai_chat_completions" },
    upstreamRequest: requestInput("openai_chat_completions", { model: "gpt-4.1", messages: [], stop: ["</block>"] }).upstreamRequest
  };
  const chat = { choices: [{ message: { role: "assistant", content: "a</block>b" } }] };
  assert.equal(applyStopSequenceEmulation({ ...base, upstreamPayload: chat }), chat);

  const responses = responsesPayload("a</block>b");
  const responsesBase = {
    ...base,
    targetProviderConfig: { type: "openai_responses" },
    upstreamRequest: requestInput("openai_responses", { model: "gpt-5", input: [] }).upstreamRequest
  };
  assert.equal(applyStopSequenceEmulation({ ...responsesBase, standardRequest: {}, upstreamPayload: responses }), responses);
  assert.equal(applyStopSequenceEmulation({ ...responsesBase, streaming: true, upstreamPayload: responses }), responses);

  const noMatch = responsesPayload("<block>no");
  assert.equal(applyStopSequenceEmulation({ ...responsesBase, upstreamPayload: noMatch }), noMatch);
});

test("gateway boundary plugin registers the stop sequence hook", async () => {
  const hook = createGatewayPlugin().providerHooks.find((item) => item.key === "ccr-unsupported-stop-sequences");
  assert.ok(hook);

  const result = await hook.transformRequest(requestInput("openai_responses", { model: "gpt-5", input: [], stop: ["</block>"] }));

  assert.equal(result.ok, true);
  assert.equal("stop" in result.value.body, false);
});
