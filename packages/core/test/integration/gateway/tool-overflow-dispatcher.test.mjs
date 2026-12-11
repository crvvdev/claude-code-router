import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { setTimeout as delay } from "node:timers/promises";

const model = "gpt-5.6-luna";
const dispatcherArgs = JSON.stringify({ name: "mcp__srv0__tool_190", arguments: { q: "x" } });

function upstreamReply(path, body, response) {
  const toolCount = Array.isArray(body.tools) ? body.tools.length : 0;
  if (toolCount > 128) {
    response.statusCode = 400;
    response.setHeader("content-type", "application/json");
    response.end(JSON.stringify({ error: { message: `Invalid 'tools': array too long. Expected an array with maximum length 128, but got an array with length ${toolCount} instead.`, type: "invalid_request_error", param: "tools", code: "array_above_max_length" } }));
    return;
  }
  const names = body.tools.map((tool) => tool.function?.name ?? tool.name);
  assert.ok(names.includes("ccr_call_tool"), "dispatcher tool missing");
  const stream = body.stream === true;
  const send = (events) => {
    response.setHeader("content-type", "text/event-stream");
    response.end(events.map(([event, data]) => `${event ? `event: ${event}\n` : ""}data: ${typeof data === "string" ? data : JSON.stringify(data)}\n\n`).join(""));
  };
  if (path.endsWith("/chat/completions")) {
    if (!stream) {
      response.setHeader("content-type", "application/json");
      response.end(JSON.stringify({ id: "chat", object: "chat.completion", model, choices: [{ index: 0, finish_reason: "tool_calls", message: { role: "assistant", content: null, tool_calls: [
        { id: "call_1", type: "function", function: { name: "ccr_call_tool", arguments: dispatcherArgs } }
      ] } }], usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } }));
      return;
    }
    const chunk = (delta, finish = null) => [undefined, { id: "chat", object: "chat.completion.chunk", model, choices: [{ index: 0, delta, finish_reason: finish }] }];
    send([
      chunk({ role: "assistant", tool_calls: [{ index: 0, id: "call_1", type: "function", function: { name: "ccr_call_tool", arguments: "" } }] }),
      chunk({ tool_calls: [{ index: 0, function: { arguments: dispatcherArgs.slice(0, 12) } }] }),
      chunk({ tool_calls: [{ index: 0, function: { arguments: dispatcherArgs.slice(12) } }] }),
      chunk({}, "tool_calls"),
      [undefined, "[DONE]"]
    ]);
    return;
  }
  if (path.endsWith("/responses")) {
    const item = { type: "function_call", id: "fc_1", call_id: "call_1", name: "ccr_call_tool", arguments: dispatcherArgs, status: "completed" };
    const full = { id: "resp", object: "response", model, status: "completed", output: [item], usage: { input_tokens: 1, output_tokens: 1, total_tokens: 2 } };
    if (!stream) {
      response.setHeader("content-type", "application/json");
      response.end(JSON.stringify(full));
      return;
    }
    const ev = (type, data) => [type, { type, ...data }];
    send([
      ev("response.created", { response: { ...full, status: "in_progress", output: [] } }),
      ev("response.output_item.added", { output_index: 0, item: { ...item, arguments: "", status: "in_progress" } }),
      ev("response.function_call_arguments.delta", { output_index: 0, item_id: "fc_1", delta: dispatcherArgs.slice(0, 9) }),
      ev("response.function_call_arguments.delta", { output_index: 0, item_id: "fc_1", delta: dispatcherArgs.slice(9) }),
      ev("response.function_call_arguments.done", { output_index: 0, item_id: "fc_1", arguments: dispatcherArgs }),
      ev("response.output_item.done", { output_index: 0, item }),
      ev("response.completed", { response: full })
    ]);
    return;
  }
  const message = { id: "msg_1", type: "message", role: "assistant", model, content: [], stop_reason: null, stop_sequence: null, usage: { input_tokens: 1, output_tokens: 1 } };
  if (!stream) {
    response.setHeader("content-type", "application/json");
    response.end(JSON.stringify({ ...message, stop_reason: "tool_use", content: [{ type: "tool_use", id: "toolu_1", name: "ccr_call_tool", input: JSON.parse(dispatcherArgs) }] }));
    return;
  }
  const ev = (type, data) => [type, { type, ...data }];
  send([
    ev("message_start", { message }),
    ev("content_block_start", { index: 0, content_block: { type: "tool_use", id: "toolu_1", name: "ccr_call_tool", input: {} } }),
    ev("content_block_delta", { index: 0, delta: { type: "input_json_delta", partial_json: dispatcherArgs.slice(0, 7) } }),
    ev("content_block_delta", { index: 0, delta: { type: "input_json_delta", partial_json: dispatcherArgs.slice(7) } }),
    ev("content_block_stop", { index: 0 }),
    ev("message_delta", { delta: { stop_reason: "tool_use", stop_sequence: null }, usage: { output_tokens: 1 } }),
    ev("message_stop", {})
  ]);
}

async function clientToolUse(response, stream) {
  const text = await response.text();
  assert.equal(response.status, 200, text);
  if (!stream) {
    const message = JSON.parse(text);
    const toolUse = message.content.find((block) => block.type === "tool_use");
    return { name: toolUse?.name, input: toolUse?.input, raw: text };
  }
  let name;
  let json = "";
  for (const block of text.split("\n\n")) {
    const line = block.split("\n").find((item) => item.startsWith("data: "));
    if (!line) continue;
    let data;
    try { data = JSON.parse(line.slice(6)); } catch { continue; }
    if (data.type === "content_block_start" && data.content_block?.type === "tool_use") name = data.content_block.name;
    if (data.type === "content_block_delta" && data.delta?.type === "input_json_delta") json += data.delta.partial_json;
  }
  return { name, input: json ? JSON.parse(json) : undefined, raw: text };
}

test("more than 128 tools on a GPT model go through the dispatcher and come back as the real tool", { timeout: 60000 }, async () => {
  const root = mkdtempSync(path.join(tmpdir(), "ccr-tool-overflow-"));
  const captured = [];
  const upstream = createServer(async (request, response) => {
    const chunks = [];
    for await (const chunk of request) chunks.push(chunk);
    const body = JSON.parse(Buffer.concat(chunks).toString());
    captured.push({ path: request.url, body });
    try {
      upstreamReply(request.url, body, response);
    } catch (error) {
      response.statusCode = 500;
      response.end(String(error));
    }
  });
  let child;
  let exited;
  let output = "";
  try {
    await listen(upstream);
    const upstreamOrigin = `http://127.0.0.1:${upstream.address().port}`;
    const reservation = createServer();
    await listen(reservation);
    const port = reservation.address().port;
    await new Promise((resolve) => reservation.close(resolve));
    const configFile = path.join(root, "gateway.json");
    const redirectFile = path.join(root, "loopback-transport.cjs");
    writeFileSync(redirectFile, `exports.createGatewayPlugin = () => ({ providerHooks: [{
      key: 'test-loopback-transport', transformRequest({upstreamRequest}) {
        const url = new URL(upstreamRequest.url);
        if (url.hostname !== 'provider.example') throw new Error('Unexpected upstream');
        return {ok: true, value: {...upstreamRequest, url: ${JSON.stringify(upstreamOrigin)} + url.pathname}};
      }
    }] });`);
    const protocols = ["openai_chat_completions", "openai_responses", "anthropic_messages"];
    writeFileSync(configFile, JSON.stringify({
      host: "127.0.0.1", port, logging: { enabled: false },
      providers: protocols.map((type) => ({ name: type, type, baseurl: "https://provider.example/v1", apikey: "test-only", models: [model] })),
      plugins: [
        { key: "ccr-test-boundary", modulePath: path.resolve(".test-dist/core/runtime/upstream-header-sanitizer.js") },
        { key: "test-transport", modulePath: redirectFile }
      ]
    }));
    child = spawn(process.execPath, [path.resolve("node_modules/@the-next-ai/ai-gateway/dist/index.js")], {
      cwd: root,
      env: { PATH: process.env.PATH, ELECTRON_RUN_AS_NODE: process.env.ELECTRON_RUN_AS_NODE, GATEWAY_CONFIG_PATH: configFile },
      stdio: ["ignore", "pipe", "pipe"]
    });
    exited = once(child, "exit");
    child.stdout.on("data", (chunk) => { output = (output + chunk).slice(-8000); });
    child.stderr.on("data", (chunk) => { output = (output + chunk).slice(-8000); });
    const origin = `http://127.0.0.1:${port}`;
    let ready = false;
    for (let attempt = 0; attempt < 100; attempt += 1) {
      if (child.exitCode !== null) throw new Error(output);
      try { ready = (await fetch(`${origin}/health`, { signal: AbortSignal.timeout(500) })).ok; } catch {}
      if (ready) break;
      await delay(50);
    }
    assert.ok(ready, output);

    const tools = [
      { name: "Bash", description: "run", input_schema: { type: "object", properties: { command: { type: "string" } } } },
      ...Array.from({ length: 200 }, (_, index) => ({
        name: `mcp__srv${index % 5}__tool_${index}`, description: `tool ${index}`, input_schema: { type: "object", properties: { q: { type: "string" } } }
      }))
    ];
    for (const protocol of protocols) {
      for (const stream of [false, true]) {
        const response = await fetch(`${origin}/v1/messages`, {
          method: "POST", headers: { "content-type": "application/json", "x-target-provider": protocol },
          signal: AbortSignal.timeout(10000),
          body: JSON.stringify({ model, max_tokens: 100, stream, tools, messages: [{ role: "user", content: "use tool 190" }] })
        });
        const result = await clientToolUse(response, stream);
        const label = `${protocol} stream=${stream}`;
        assert.equal(result.name, "mcp__srv0__tool_190", `${label}: ${result.raw.slice(0, 600)}`);
        assert.deepEqual(result.input, { q: "x" }, label);
        assert.ok(!result.raw.includes("ccr_call_tool"), label);
        assert.equal(captured.at(-1).body.tools.length, 128, label);
      }
    }
  } finally {
    if (child && child.exitCode === null) {
      child.kill("SIGTERM");
      const force = setTimeout(() => child.kill("SIGKILL"), 2000);
      await exited;
      clearTimeout(force);
    }
    upstream.closeAllConnections();
    await new Promise((resolve) => upstream.close(resolve));
    rmSync(root, { recursive: true, force: true });
  }
});

async function listen(server) {
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
}
