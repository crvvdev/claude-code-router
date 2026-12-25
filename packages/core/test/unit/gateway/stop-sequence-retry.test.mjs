import assert from "node:assert/strict";
import test from "node:test";
import { fetchUpstreamWithFallback } from "@ccr/core/gateway/upstream/executor.ts";
import {
  isStopSequenceRejection,
  resetStopRejectingTargetsForTest,
  withoutStopSequences
} from "@ccr/core/gateway/upstream/stop-sequence-retry.ts";

const config = {
  Providers: [],
  Router: { fallback: { mode: "off", models: [], retryCount: 0 }, rules: [] },
  virtualModelProfiles: []
};
const fallback = { mode: "off", models: [], retryCount: 0 };
const classifierText = "<block>no</block>\n<reason>The action is a routine commit.</reason>";
const responsesRejection = JSON.stringify({
  type: "error",
  error: { type: "invalid_request_error", message: "stop: Responses does not support stop sequences" }
});

function classifierBody(model, extra = {}) {
  return Buffer.from(JSON.stringify({
    max_tokens: 64,
    messages: [{ role: "user", content: "classify" }],
    model,
    stop_sequences: ["</block>"],
    ...extra
  }));
}

function anthropicMessage(model) {
  return JSON.stringify({
    content: [{ type: "text", text: classifierText }],
    id: "msg-test",
    model,
    role: "assistant",
    stop_reason: "end_turn",
    stop_sequence: null,
    type: "message",
    usage: { input_tokens: 10, output_tokens: 12 }
  });
}

async function withRejectingUpstream(run) {
  const originalFetch = globalThis.fetch;
  const bodies = [];
  resetStopRejectingTargetsForTest();
  globalThis.fetch = async (_url, init) => {
    const body = JSON.parse(String(init.body));
    bodies.push(body);
    const headers = { "content-type": "application/json" };
    if ("stop_sequences" in body) {
      return new Response(responsesRejection, { headers, status: 400 });
    }
    return new Response(anthropicMessage(body.model), { headers, status: 200 });
  };
  try {
    await run(bodies);
  } finally {
    globalThis.fetch = originalFetch;
    resetStopRejectingTargetsForTest();
  }
}

function send(body) {
  return fetchUpstreamWithFallback({
    body,
    config,
    coreAuthToken: "core-token",
    fallback,
    headers: {},
    method: "POST",
    path: "/v1/messages",
    routedModel: "opencode-go/muse-ember-1.1",
    upstreamUrl: "http://127.0.0.1:3456/v1/messages"
  });
}

test("a classifier request rejected for its stop sequences is sent again without them and cut locally", async () => {
  await withRejectingUpstream(async (bodies) => {
    const result = await send(classifierBody("opencode-go/muse-ember-1.1"));
    assert.equal(result.response.status, 200);
    assert.equal(bodies.length, 2);
    assert.deepEqual(bodies[0].stop_sequences, ["</block>"]);
    assert.equal("stop_sequences" in bodies[1], false);
    assert.equal(bodies[1].max_tokens, 64);
    const payload = await result.response.json();
    assert.equal(payload.content[0].text, "<block>no");
    assert.equal(payload.stop_reason, "stop_sequence");
    assert.equal(payload.stop_sequence, "</block>");
  });
});

test("a target that rejected stop sequences gets later requests without them on the first try", async () => {
  await withRejectingUpstream(async (bodies) => {
    await send(classifierBody("opencode-go/muse-ember-1.1"));
    const second = await send(classifierBody("opencode-go/muse-ember-1.1"));
    assert.equal(second.response.status, 200);
    assert.equal(bodies.length, 3);
    assert.equal("stop_sequences" in bodies[2], false);
    assert.equal((await second.response.json()).content[0].text, "<block>no");
  });
});

test("streaming requests are retried without stop sequences and pass through unchanged", async () => {
  await withRejectingUpstream(async (bodies) => {
    const result = await send(classifierBody("opencode-go/muse-ember-1.1", { stream: true }));
    assert.equal(result.response.status, 200);
    assert.equal(bodies.length, 2);
    assert.equal(bodies[1].stream, true);
    assert.equal((await result.response.json()).content[0].text, classifierText);
  });
});

test("other 400 errors are returned without a retry", async () => {
  const originalFetch = globalThis.fetch;
  let calls = 0;
  resetStopRejectingTargetsForTest();
  globalThis.fetch = async () => {
    calls += 1;
    return new Response(JSON.stringify({ error: { message: "max_tokens: must be at most 8192" } }), {
      headers: { "content-type": "application/json" },
      status: 400
    });
  };
  try {
    const result = await send(classifierBody("some/model"));
    assert.equal(result.response.status, 400);
    assert.equal(calls, 1);
    assert.match(await result.response.text(), /max_tokens/);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("requests without stop sequences are never retried", async () => {
  const originalFetch = globalThis.fetch;
  let calls = 0;
  resetStopRejectingTargetsForTest();
  globalThis.fetch = async () => {
    calls += 1;
    return new Response(responsesRejection, { headers: { "content-type": "application/json" }, status: 400 });
  };
  try {
    const result = await send(Buffer.from(JSON.stringify({ messages: [], model: "some/model" })));
    assert.equal(result.response.status, 400);
    assert.equal(calls, 1);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("stop-sequence rejections are recognised across provider wordings", () => {
  assert.equal(isStopSequenceRejection(400, responsesRejection), true);
  assert.equal(isStopSequenceRejection(400, "Unsupported parameter: 'stop' is not supported with this model."), true);
  assert.equal(isStopSequenceRejection(400, '{"error":{"message":"stop_sequences is not supported for this model"}}'), true);
  assert.equal(isStopSequenceRejection(422, "Unknown parameter: stop"), true);
  assert.equal(isStopSequenceRejection(400, "max_tokens is not supported; generation will stop"), false);
  assert.equal(isStopSequenceRejection(500, responsesRejection), false);
  assert.equal(isStopSequenceRejection(400, "Invalid API key"), false);
});

test("stop fields are removed in every request format", () => {
  const anthropic = withoutStopSequences(Buffer.from(JSON.stringify({ model: "m", stop_sequences: ["</block>"] })));
  assert.deepEqual(anthropic.stops, ["</block>"]);
  assert.deepEqual(JSON.parse(anthropic.body.toString()), { model: "m" });

  const chat = withoutStopSequences(Buffer.from(JSON.stringify({ model: "m", stop: "END" })));
  assert.deepEqual(chat.stops, ["END"]);
  assert.deepEqual(JSON.parse(chat.body.toString()), { model: "m" });

  const gemini = withoutStopSequences(Buffer.from(JSON.stringify({ generationConfig: { stopSequences: ["x"], temperature: 0 } })));
  assert.deepEqual(gemini.stops, ["x"]);
  assert.deepEqual(JSON.parse(gemini.body.toString()), { generationConfig: { temperature: 0 } });

  assert.equal(withoutStopSequences(Buffer.from(JSON.stringify({ model: "m" }))), undefined);
});
