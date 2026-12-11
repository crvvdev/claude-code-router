import assert from "node:assert/strict";
import test from "node:test";
import {
  applyToolOverflowRequest,
  applyToolOverflowResponse,
  applyToolOverflowStream,
  DISPATCHER_TOOL_NAME,
  OPENAI_MAX_TOOLS
} from "@ccr/core/gateway/core-runtime/tool-overflow-dispatcher.ts";
import { createGatewayPlugin } from "@ccr/core/gateway/core-runtime/upstream-header-sanitizer.ts";

const chatTool = (name) => ({ type: "function", function: { name, description: `does ${name}`, parameters: { type: "object", properties: { q: { type: "string" } } } } });
const responsesTool = (name) => ({ type: "function", name, description: `does ${name}`, parameters: { type: "object" } });
const anthropicTool = (name) => ({ name, description: `does ${name}`, input_schema: { type: "object" } });
const mcp = (count, make) => Array.from({ length: count }, (_, index) => make(`mcp__srv${index % 5}__tool_${index}`));

function input(type, body) {
  return { targetProviderConfig: { type }, upstreamRequest: { body, bodyEncoding: "json", headers: {}, method: "POST", url: "https://provider.example/v1" } };
}

function dispatcherName(tool) {
  return tool.function?.name ?? tool.name;
}

test("Chat: 127 direct tools plus the dispatcher, catalog after the system messages", () => {
  const tools = [...mcp(570, chatTool), chatTool("Bash"), chatTool("Read")];
  const body = {
    model: "gpt-5.6-luna",
    messages: [
      { role: "system", content: "sys" },
      { role: "user", content: "hi" },
      { role: "assistant", tool_calls: [{ id: "c", type: "function", function: { name: "mcp__srv0__tool_500", arguments: "{}" } }] }
    ],
    tools
  };
  const result = applyToolOverflowRequest(input("openai_chat_completions", body));
  const names = result.body.tools.map(dispatcherName);

  assert.equal(names.length, OPENAI_MAX_TOOLS);
  assert.equal(names.at(-1), DISPATCHER_TOOL_NAME);
  for (const name of ["Bash", "Read", "mcp__srv0__tool_500", "mcp__srv0__tool_0"]) assert.ok(names.includes(name), name);
  const enumNames = result.body.tools.at(-1).function.parameters.properties.name.enum;
  assert.equal(enumNames.length, 572 - 127);
  assert.ok(enumNames.includes("mcp__srv4__tool_569"));
  assert.equal(result.body.messages[0].content, "sys");
  assert.equal(result.body.messages[1].role, "system");
  assert.match(result.body.messages[1].content, /### mcp__srv4__tool_569\ndoes mcp__srv4__tool_569\nParameters: /);
  assert.equal(body.tools.length, 572);
});

test("Responses and Anthropic requests get the dispatcher in their own shape", () => {
  const responses = applyToolOverflowRequest(input("openai_responses", { model: "gpt-6.2-astra", instructions: "base", input: [], tools: mcp(300, responsesTool) }));
  const responsesDispatcher = responses.body.tools.at(-1);
  assert.equal(responses.body.tools.length, OPENAI_MAX_TOOLS);
  assert.equal(responsesDispatcher.name, DISPATCHER_TOOL_NAME);
  assert.equal(responsesDispatcher.strict, false);
  assert.match(responses.body.instructions, /^base\n\n# Additional tools/);

  const anthropic = applyToolOverflowRequest(input("anthropic_messages", { model: "gpt-5", system: [{ type: "text", text: "s" }], messages: [], tools: mcp(300, anthropicTool) }));
  assert.equal(anthropic.body.tools.at(-1).name, DISPATCHER_TOOL_NAME);
  assert.ok(anthropic.body.tools.at(-1).input_schema);
  assert.equal(anthropic.body.system.length, 2);
});

test("small lists, other models and unknown formats", () => {
  const small = input("openai_chat_completions", { model: "gpt-5", messages: [], tools: mcp(OPENAI_MAX_TOOLS, chatTool) });
  assert.equal(applyToolOverflowRequest(small), small.upstreamRequest);
  const claude = input("anthropic_messages", { model: "claude-sonnet-4-5", messages: [], tools: mcp(400, anthropicTool) });
  assert.equal(applyToolOverflowRequest(claude), claude.upstreamRequest);
  const unknown = applyToolOverflowRequest(input("some_custom", { model: "gpt-5", tools: mcp(300, chatTool) }));
  assert.equal(unknown.body.tools.length, OPENAI_MAX_TOOLS);
  assert.ok(!unknown.body.tools.some((tool) => dispatcherName(tool) === DISPATCHER_TOOL_NAME));
});

const dispatchedRequest = (type, tool) => ({ targetProviderConfig: { type }, upstreamRequest: { url: "https://p/v1", body: { tools: [tool] } } });

test("non-streaming dispatcher calls become real tool calls", () => {
  const chat = applyToolOverflowResponse({
    ...dispatchedRequest("openai_chat_completions", chatTool(DISPATCHER_TOOL_NAME)),
    streaming: false,
    upstreamPayload: { choices: [{ message: { role: "assistant", tool_calls: [
      { id: "c1", type: "function", function: { name: DISPATCHER_TOOL_NAME, arguments: JSON.stringify({ name: "mcp__a__b", arguments: { q: 1 } }) } },
      { id: "c2", type: "function", function: { name: "Bash", arguments: "{}" } }
    ] } }] }
  });
  assert.deepEqual(chat.choices[0].message.tool_calls[0].function, { name: "mcp__a__b", arguments: "{\"q\":1}" });
  assert.equal(chat.choices[0].message.tool_calls[1].function.name, "Bash");

  const responses = applyToolOverflowResponse({
    ...dispatchedRequest("openai_responses", responsesTool(DISPATCHER_TOOL_NAME)),
    upstreamPayload: { output: [{ type: "function_call", id: "fc", call_id: "c", name: DISPATCHER_TOOL_NAME, arguments: JSON.stringify({ name: "mcp__a__b", arguments: "{\"q\":2}" }) }] }
  });
  assert.equal(responses.output[0].name, "mcp__a__b");
  assert.equal(responses.output[0].arguments, "{\"q\":2}");

  const anthropic = applyToolOverflowResponse({
    ...dispatchedRequest("anthropic_messages", anthropicTool(DISPATCHER_TOOL_NAME)),
    upstreamPayload: { content: [{ type: "tool_use", id: "t", name: DISPATCHER_TOOL_NAME, input: { name: "mcp__a__b", arguments: { q: 3 } } }] }
  });
  assert.deepEqual(anthropic.content[0], { type: "tool_use", id: "t", name: "mcp__a__b", input: { q: 3 } });

  const bad = { content: [{ type: "tool_use", id: "t", name: DISPATCHER_TOOL_NAME, input: { nope: true } }] };
  assert.equal(applyToolOverflowResponse({ ...dispatchedRequest("anthropic_messages", anthropicTool(DISPATCHER_TOOL_NAME)), upstreamPayload: bad }), bad);
});

function sse(events) {
  return new Response(events.map((event) => typeof event === "string" ? `data: ${event}\n\n` : `${event.event ? `event: ${event.event}\n` : ""}data: ${JSON.stringify(event.data)}\n\n`).join(""), {
    headers: { "content-type": "text/event-stream" }
  });
}

async function readEvents(response) {
  const text = await response.text();
  return text.split("\n\n").filter(Boolean).map((block) => {
    const data = block.split("\n").find((line) => line.startsWith("data: "))?.slice(6);
    return data === "[DONE]" ? "[DONE]" : JSON.parse(data);
  });
}

test("Chat stream: dispatcher deltas are replaced by one real tool call before finish", async () => {
  const args = JSON.stringify({ name: "mcp__a__b", arguments: { q: "x" } });
  const response = applyToolOverflowStream({
    ...dispatchedRequest("openai_chat_completions", chatTool(DISPATCHER_TOOL_NAME)),
    upstreamResponse: sse([
      { data: { id: "x", choices: [{ index: 0, delta: { role: "assistant", content: "ok" } }] } },
      { data: { id: "x", choices: [{ index: 0, delta: { tool_calls: [{ index: 0, id: "call_1", type: "function", function: { name: DISPATCHER_TOOL_NAME, arguments: "" } }] } }] } },
      { data: { id: "x", choices: [{ index: 0, delta: { tool_calls: [{ index: 0, function: { arguments: args.slice(0, 10) } }] } }] } },
      { data: { id: "x", choices: [{ index: 0, delta: { tool_calls: [{ index: 0, function: { arguments: args.slice(10) } }] } }] } },
      { data: { id: "x", choices: [{ index: 0, delta: {}, finish_reason: "tool_calls" }] } },
      "[DONE]"
    ])
  });
  const events = await readEvents(response);
  const calls = events.flatMap((event) => event.choices?.[0]?.delta?.tool_calls ?? []);
  assert.deepEqual(calls, [{ index: 0, id: "call_1", type: "function", function: { name: "mcp__a__b", arguments: "{\"q\":\"x\"}" } }]);
  const finishIndex = events.findIndex((event) => event.choices?.[0]?.finish_reason);
  const callIndex = events.findIndex((event) => event.choices?.[0]?.delta?.tool_calls);
  assert.ok(callIndex < finishIndex);
  assert.equal(events.at(-1), "[DONE]");
});

test("Responses stream: dispatcher item events are replayed for the real tool", async () => {
  const args = JSON.stringify({ name: "mcp__a__b", arguments: { q: 1 } });
  const item = { type: "function_call", id: "fc_1", call_id: "call_1", name: DISPATCHER_TOOL_NAME, arguments: "" };
  const response = applyToolOverflowStream({
    ...dispatchedRequest("openai_responses", responsesTool(DISPATCHER_TOOL_NAME)),
    upstreamResponse: sse([
      { event: "response.output_item.added", data: { type: "response.output_item.added", output_index: 0, item } },
      { event: "response.function_call_arguments.delta", data: { type: "response.function_call_arguments.delta", output_index: 0, item_id: "fc_1", delta: args } },
      { event: "response.function_call_arguments.done", data: { type: "response.function_call_arguments.done", output_index: 0, item_id: "fc_1", arguments: args } },
      { event: "response.output_item.done", data: { type: "response.output_item.done", output_index: 0, item: { ...item, arguments: args, status: "completed" } } },
      { event: "response.completed", data: { type: "response.completed", response: { output: [{ ...item, arguments: args }] } } }
    ])
  });
  const events = await readEvents(response);
  assert.deepEqual(events.map((event) => event.type), [
    "response.output_item.added",
    "response.function_call_arguments.delta",
    "response.function_call_arguments.done",
    "response.output_item.done",
    "response.completed"
  ]);
  assert.equal(events[0].item.name, "mcp__a__b");
  assert.equal(events[1].delta, "{\"q\":1}");
  assert.equal(events[3].item.name, "mcp__a__b");
  assert.equal(events[4].response.output[0].name, "mcp__a__b");
  assert.ok(!JSON.stringify(events).includes(DISPATCHER_TOOL_NAME));
});

test("Anthropic stream: the dispatcher tool_use block is replayed for the real tool", async () => {
  const args = JSON.stringify({ name: "mcp__a__b", arguments: { q: 1 } });
  const response = applyToolOverflowStream({
    ...dispatchedRequest("anthropic_messages", anthropicTool(DISPATCHER_TOOL_NAME)),
    upstreamResponse: sse([
      { event: "content_block_start", data: { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } } },
      { event: "content_block_stop", data: { type: "content_block_stop", index: 0 } },
      { event: "content_block_start", data: { type: "content_block_start", index: 1, content_block: { type: "tool_use", id: "toolu_1", name: DISPATCHER_TOOL_NAME, input: {} } } },
      { event: "content_block_delta", data: { type: "content_block_delta", index: 1, delta: { type: "input_json_delta", partial_json: args.slice(0, 5) } } },
      { event: "content_block_delta", data: { type: "content_block_delta", index: 1, delta: { type: "input_json_delta", partial_json: args.slice(5) } } },
      { event: "content_block_stop", data: { type: "content_block_stop", index: 1 } },
      { event: "message_delta", data: { type: "message_delta", delta: { stop_reason: "tool_use" } } }
    ])
  });
  const events = await readEvents(response);
  const toolEvents = events.filter((event) => event.index === 1);
  assert.deepEqual(toolEvents.map((event) => event.type), ["content_block_start", "content_block_delta", "content_block_stop"]);
  assert.equal(toolEvents[0].content_block.name, "mcp__a__b");
  assert.equal(toolEvents[1].delta.partial_json, "{\"q\":1}");
  assert.equal(events.at(-1).type, "message_delta");
});

test("streams without the dispatcher are not wrapped", () => {
  const response = sse(["[DONE]"]);
  assert.equal(applyToolOverflowStream({ targetProviderConfig: { type: "openai_chat_completions" }, upstreamRequest: { url: "u", body: { tools: [chatTool("Bash")] } }, upstreamResponse: response }), undefined);
});

test("gateway boundary plugin registers the dispatcher hooks", () => {
  const plugin = createGatewayPlugin();
  assert.ok(plugin.providerHooks.some((hook) => hook.key === "ccr-tool-overflow-dispatcher"));
  assert.ok(plugin.streamHooks.some((hook) => hook.key === "ccr-tool-overflow-dispatcher-stream"));
});
