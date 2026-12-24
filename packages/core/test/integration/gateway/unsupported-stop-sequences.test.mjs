import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { setTimeout as delay } from "node:timers/promises";

const classifierText = "<block>no</block>\n<reason>The action is a routine commit.</reason>";

test("Anthropic stop_sequences are not sent to OpenAI targets that reject them and are applied locally", { timeout: 30000 }, async () => {
  const root = mkdtempSync(path.join(tmpdir(), "ccr-stop-sequences-"));
  const captured = [];
  const upstream = createServer(async (request, response) => {
    const chunks = [];
    for await (const chunk of request) chunks.push(chunk);
    const body = JSON.parse(Buffer.concat(chunks).toString());
    captured.push({ path: request.url, body });
    response.setHeader("content-type", "application/json");
    if (request.url.endsWith("/messages")) {
      if ("stop_sequences" in body && /^gpt-5/.test(body.model)) {
        response.statusCode = 400;
        response.end(JSON.stringify({ type: "error", error: { type: "invalid_request_error", message: "stop: Responses does not support stop sequences" } }));
        return;
      }
      response.end(JSON.stringify({ id: "msg-test", type: "message", role: "assistant", model: body.model, content: [
        { type: "text", text: classifierText }
      ], stop_reason: "end_turn", stop_sequence: null, usage: { input_tokens: 10, output_tokens: 12 } }));
    } else if (request.url.endsWith("/chat/completions")) {
      if ("stop" in body && /^gpt-5/.test(body.model)) {
        response.statusCode = 400;
        response.end(JSON.stringify({ error: { type: "invalid_request_error", message: "Unsupported parameter: 'stop' is not supported with this model." } }));
        return;
      }
      if ("max_tokens" in body && /^gpt-5/.test(body.model)) {
        response.statusCode = 400;
        response.end(JSON.stringify({ error: { type: "invalid_request_error", param: "max_tokens", message: "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead." } }));
        return;
      }
      response.end(JSON.stringify({ id: "chat-test", object: "chat.completion", model: body.model, choices: [
        { index: 0, message: { role: "assistant", content: classifierText }, finish_reason: "stop" }
      ], usage: { prompt_tokens: 10, completion_tokens: 12, total_tokens: 22 } }));
    } else {
      if ("stop" in body) {
        response.statusCode = 400;
        response.end(JSON.stringify({ type: "error", error: { type: "invalid_request_error", message: "stop: Responses does not support stop sequences" } }));
        return;
      }
      response.end(JSON.stringify({ id: "resp-test", object: "response", model: body.model, status: "completed", output: [
        { type: "message", id: "msg-test", role: "assistant", content: [{ type: "output_text", text: classifierText, annotations: [] }] }
      ], usage: { input_tokens: 10, output_tokens: 12, total_tokens: 22 } }));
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
    writeFileSync(configFile, JSON.stringify({
      host: "127.0.0.1", port, logging: { enabled: false },
      providers: ["openai_chat_completions", "openai_responses", "anthropic_messages"].map((type) => ({
        name: type, type, baseurl: "https://provider.example/v1", apikey: "test-only", models: ["gpt-5.6-luna", "gpt-4.1"]
      })),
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

    const classify = (provider, model) => fetch(`${origin}/v1/messages`, {
      method: "POST", headers: { "content-type": "application/json", "x-target-provider": provider },
      signal: AbortSignal.timeout(5000),
      body: JSON.stringify({
        model, max_tokens: 2112, stop_sequences: ["</block>"],
        system: [{ type: "text", text: "You are a security monitor. Your ENTIRE response MUST begin with <block>." }],
        messages: [{ role: "user", content: "git commit -m 'scaffolding'" }]
      })
    });

    for (const [provider, model] of [
      ["openai_responses", "gpt-5.6-luna"],
      ["openai_chat_completions", "gpt-5.6-luna"],
      ["anthropic_messages", "gpt-5.6-luna"]
    ]) {
      const response = await classify(provider, model);
      const text = await response.text();
      assert.equal(response.status, 200, `${provider}: ${text}`);
      assert.equal("stop" in captured.at(-1).body, false, provider);
      assert.equal("stop_sequences" in captured.at(-1).body, false, provider);
      if (provider === "openai_chat_completions") {
        assert.equal("max_tokens" in captured.at(-1).body, false);
        assert.equal(captured.at(-1).body.max_completion_tokens, 2112);
      }
      const message = JSON.parse(text);
      assert.equal(message.content.filter((part) => part.type === "text").map((part) => part.text).join(""), "<block>no", provider);
      if (provider === "anthropic_messages") {
        assert.equal(message.stop_reason, "stop_sequence");
        assert.equal(message.stop_sequence, "</block>");
      }
    }

    const supported = await classify("openai_chat_completions", "gpt-4.1");
    const supportedText = await supported.text();
    assert.equal(supported.status, 200, supportedText);
    assert.deepEqual(captured.at(-1).body.stop, ["</block>"]);
    assert.equal(captured.at(-1).body.max_tokens, 2112);
    const anthropicModel = await classify("anthropic_messages", "gpt-4.1");
    assert.equal(anthropicModel.status, 200, await anthropicModel.text());
    assert.deepEqual(captured.at(-1).body.stop_sequences, ["</block>"]);
    assert.equal(captured.length, 5);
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
