/**
 * Retry for upstreams that reject stop sequences.
 *
 * The provider hook in core-runtime/unsupported-stop-sequences.ts drops stop
 * sequences before they reach providers known to reject them (Responses
 * targets, OpenAI reasoning models). Some providers can't be recognised in
 * advance: an Anthropic- or Chat-compatible endpoint that serves a model on
 * the Responses API behind the scenes answers with
 * `400 stop: Responses does not support stop sequences`, whatever the model is
 * called. Claude Code's auto-mode classifier always sends
 * `stop_sequences: ["</block>"]`, so every classified tool call then fails.
 *
 * When an attempt fails that way, the executor sends it again once without
 * the stop fields, remembers that the provider/model rejects them so later
 * requests skip the failing round trip, and on non-streaming responses cuts
 * the output at the stop sequence itself.
 */
import { truncatePayloadAtStopSequences } from "@ccr/core/gateway/core-runtime/unsupported-stop-sequences";
import { parseJsonObjectSafe, serializeJsonBody } from "@ccr/core/gateway/http/body";
import { isRecord } from "@ccr/core/gateway/internal/value";
import { requestProtocolForPath } from "@ccr/core/routing/protocol-endpoints";

const knownStopRejectingTargetsLimit = 512;
const errorBodyReadLimit = 16_384;
const knownStopRejectingTargets = new Set<string>();

export type StoppedRequest = {
  body: Buffer;
  stops: string[];
};

/** Key for the provider/model pair whose rejection is remembered. */
export function stopRejectionKey(parts: readonly (string | undefined)[]): string {
  return parts.map((part) => part ?? "").join("\u0000");
}

export function isKnownStopRejectingTarget(key: string): boolean {
  return knownStopRejectingTargets.has(key);
}

export function rememberStopRejectingTarget(key: string): void {
  if (knownStopRejectingTargets.size >= knownStopRejectingTargetsLimit) {
    const oldest = knownStopRejectingTargets.values().next().value;
    if (oldest !== undefined) knownStopRejectingTargets.delete(oldest);
  }
  knownStopRejectingTargets.add(key);
}

export function resetStopRejectingTargetsForTest(): void {
  knownStopRejectingTargets.clear();
}

/**
 * Returns the body without its stop fields and the stop sequences it carried,
 * or undefined when the body has none.
 */
export function withoutStopSequences(body: Buffer | undefined): StoppedRequest | undefined {
  const parsed = parseJsonObjectSafe(body);
  if (!parsed) {
    return undefined;
  }
  const generationConfig = isRecord(parsed.generationConfig) ? parsed.generationConfig : undefined;
  const hasTopLevel = "stop" in parsed || "stop_sequences" in parsed || "stopSequences" in parsed;
  const hasGemini = generationConfig !== undefined && "stopSequences" in generationConfig;
  if (!hasTopLevel && !hasGemini) {
    return undefined;
  }
  const stops = [
    ...stopList(parsed.stop_sequences),
    ...stopList(parsed.stop),
    ...stopList(parsed.stopSequences),
    ...stopList(generationConfig?.stopSequences)
  ];
  const { stop: _stop, stop_sequences: _stopSequences, stopSequences: _camel, ...rest } = parsed;
  if (generationConfig && hasGemini) {
    const { stopSequences: _gemini, ...nextGenerationConfig } = generationConfig;
    rest.generationConfig = nextGenerationConfig;
  }
  return { body: serializeJsonBody(rest), stops: [...new Set(stops)] };
}

/**
 * True when a failed response says the upstream does not accept stop
 * sequences, e.g. "stop: Responses does not support stop sequences" or
 * "Unsupported parameter: 'stop' is not supported with this model.".
 */
export function isStopSequenceRejection(status: number, text: string): boolean {
  if (status !== 400 && status !== 422) {
    return false;
  }
  const lower = text.toLowerCase();
  if (!/\bstop(?:_sequences?|sequences?|\s+sequences?)?\b/.test(lower)) {
    return false;
  }
  return /not\s+(?:be\s+)?supported|does\s+not\s+support|doesn't\s+support|unsupported|not\s+allowed|not\s+permitted|unknown\s+(?:parameter|field)|unrecognized/.test(lower) &&
    /stop[_\s]?sequences?|['"`]stop['"`]|\bstop\s*:|param(?:eter)?s?\W+stop\b/.test(lower);
}

/** Reads the start of a failed response body without consuming the original. */
export async function readErrorText(response: Response): Promise<string> {
  try {
    const text = await response.clone().text();
    return text.slice(0, errorBodyReadLimit);
  } catch {
    return "";
  }
}

export function isStreamingRequest(path: string, body: Buffer | undefined): boolean {
  if (/:streamgeneratecontent$/i.test(path)) {
    return true;
  }
  return parseJsonObjectSafe(body)?.stream === true;
}

/**
 * Applies the dropped stop sequences to a successful non-streaming JSON
 * response. Anything else is returned unchanged.
 */
export async function emulateStopSequences(
  response: Response,
  path: string,
  stops: readonly string[]
): Promise<Response> {
  const protocol = requestProtocolForPath(path);
  if (!response.ok || stops.length === 0 || !protocol || !/json/i.test(response.headers.get("content-type") ?? "")) {
    return response;
  }
  let payload: unknown;
  try {
    payload = await response.clone().json();
  } catch {
    return response;
  }
  const next = truncatePayloadAtStopSequences(protocol, payload, stops);
  if (next === payload) {
    return response;
  }
  void response.body?.cancel().catch(() => undefined);
  const headers = new Headers(response.headers);
  headers.delete("content-length");
  headers.delete("content-encoding");
  return new Response(JSON.stringify(next), {
    headers,
    status: response.status,
    statusText: response.statusText
  });
}

function stopList(value: unknown): string[] {
  const list = Array.isArray(value) ? value : [value];
  return list.filter((item): item is string => typeof item === "string" && item.length > 0);
}
