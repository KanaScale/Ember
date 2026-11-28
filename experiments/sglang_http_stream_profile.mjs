/** Measure Ember, SGLang or vLLM streaming APIs from the client side. Requires Node 20+. */

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { performance } from "node:perf_hooks";

const BASE_PROMPT = "The capital of France is";
const LONG_PROMPT =
  "Continue this ordered list of colors with one more item: red, orange, yellow, " +
  "green, blue, indigo, violet, black, white, gray, brown, pink, purple, " +
  "gold, silver, cyan, magenta, teal, beige.";
const EXPECTED = {
  long: [3555, 374, 279, 1790, 1894, 304, 279, 8500],
  short: [12095, 13, 576, 6722, 315, 279, 3639, 4180],
};

function options() {
  const result = { url: "http://127.0.0.1:30000", runs: 3,
    staggerMs: 10, api: "sglang", model: null, expectedHostname: null };
  for (let i = 2; i < process.argv.length; i += 2) {
    const key = process.argv[i];
    const value = process.argv[i + 1];
    if (!value || !["--url", "--output", "--runs", "--stagger-ms",
      "--api", "--model", "--expected-hostname"].includes(key)) {
      throw new Error(`invalid argument: ${key}`);
    }
    if (key === "--url") result.url = value.replace(/\/$/, "");
    if (key === "--output") result.output = value;
    if (key === "--runs") result.runs = Number(value);
    if (key === "--stagger-ms") result.staggerMs = Number(value);
    if (key === "--api") result.api = value;
    if (key === "--model") result.model = value;
    if (key === "--expected-hostname") result.expectedHostname = value;
  }
  if (!result.output || !Number.isInteger(result.runs) || result.runs < 1 ||
      !Number.isFinite(result.staggerMs) || result.staggerMs < 0 ||
      !["ember", "sglang", "vllm"].includes(result.api) ||
      (result.api === "vllm" && !result.model)) {
    throw new Error("require --output, positive --runs, nonnegative --stagger-ms; vllm requires --model");
  }
  if (result.expectedHostname) {
    if (os.hostname() !== result.expectedHostname) {
      throw new Error(`timing host mismatch: expected ${result.expectedHostname}, got ${os.hostname()}`);
    }
    const host = new URL(result.url).hostname;
    if (!["127.0.0.1", "localhost", "::1", "[::1]"].includes(host)) {
      throw new Error("same-host timing requires a loopback service URL");
    }
  }
  return result;
}

function consumeEvent(event, sampleTimes, tokenIds, api, serverTimings) {
  const data = event.split(/\r?\n/).filter(line => line.startsWith("data:"))
    .map(line => line.slice(5).trim()).join("\n");
  if (!data || data === "[DONE]") return tokenIds;
  const payload = JSON.parse(data);
  if (payload.error) throw new Error(JSON.stringify(payload.error));
  if (Number.isFinite(payload.meta_info?.e2e_latency)) {
    serverTimings.e2e_seconds = payload.meta_info.e2e_latency;
  }
  if (Number.isFinite(payload.meta_info?.first_token_latency)) {
    serverTimings.ttft_seconds = payload.meta_info.first_token_latency;
  }
  if (api === "vllm") {
    const choices = payload.choices;
    if (!Array.isArray(choices) || choices.length !== 1) {
      throw new Error("vLLM stream event must have one choice");
    }
    const delta = choices[0].token_ids;
    if (!Array.isArray(delta)) throw new Error("vLLM stream has no delta token_ids");
    sampleTimes.push(...Array(delta.length).fill(performance.now()));
    return tokenIds.concat(delta);
  }
  const current = payload.output_ids;
  if (!Array.isArray(current)) throw new Error("SGLang stream event has no output_ids");
  if (current.length < tokenIds.length ||
      tokenIds.some((value, index) => value !== current[index])) {
    throw new Error("SGLang stream output_ids are not cumulative");
  }
  if (current.length > tokenIds.length) {
    sampleTimes.push(...Array(current.length - tokenIds.length).fill(performance.now()));
  }
  return current;
}

async function request(args, name, prompt) {
  const started = performance.now();
  const isVllm = args.api === "vllm";
  const body = isVllm
    ? { model: args.model, prompt, temperature: 0, max_tokens: 8,
      stream: true, return_token_ids: true }
    : args.api === "ember"
    ? { prompt, max_new_tokens: 8 }
    : { text: prompt, sampling_params: { temperature: 0, max_new_tokens: 8 },
      stream: true };
  const endpoint = isVllm ? "/v1/completions"
    : args.api === "ember" ? "/generate_stream" : "/generate";
  const response = await fetch(`${args.url}${endpoint}`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(120_000),
  });
  if (!response.ok) throw new Error(`${name}: HTTP ${response.status}: ${await response.text()}`);
  let buffer = "";
  let tokenIds = [];
  const sampleTimes = [];
  const serverTimings = {};
  const decoder = new TextDecoder();
  for await (const chunk of response.body) {
    buffer += decoder.decode(chunk, { stream: true });
    buffer = buffer.replaceAll("\r\n", "\n");
    let boundary;
    while ((boundary = buffer.indexOf("\n\n")) >= 0) {
      tokenIds = consumeEvent(buffer.slice(0, boundary), sampleTimes, tokenIds,
        args.api, serverTimings);
      buffer = buffer.slice(boundary + 2);
    }
  }
  if (buffer.trim()) tokenIds = consumeEvent(buffer, sampleTimes, tokenIds,
    args.api, serverTimings);
  const finished = performance.now();
  return {
    name,
    token_ids: tokenIds,
    prompt,
    _started_at: started,
    ttft_seconds: sampleTimes.length ? (sampleTimes[0] - started) / 1000 : null,
    token_intervals_seconds: sampleTimes.slice(1).map((value, i) =>
      (value - sampleTimes[i]) / 1000),
    total_seconds: (finished - started) / 1000,
    server_timings_seconds: serverTimings,
  };
}

async function pair(args) {
  const firstStarted = performance.now();
  const long = request(args, "long", LONG_PROMPT);
  await new Promise(resolve => {
    const tick = () => performance.now() - firstStarted >= args.staggerMs
      ? resolve() : setImmediate(tick);
    tick();
  });
  const short = request(args, "short", BASE_PROMPT);
  const requests = await Promise.all([long, short]);
  const actualStaggerMs = requests[1]._started_at - requests[0]._started_at;
  for (const item of requests) delete item._started_at;
  return { actual_stagger_ms: actualStaggerMs, requests };
}

const args = options();
fs.mkdirSync(args.output, { recursive: false });
const summary = { url: args.url, api: args.api, model: args.model, runs_requested: args.runs,
  stagger_ms: args.staggerMs, client_hostname: os.hostname(),
  expected_hostname: args.expectedHostname,
  measurement: args.expectedHostname ? "same-host HTTP SSE event arrival"
    : "client HTTP SSE event arrival; locality unverified", runs: [] };
const save = () => fs.writeFileSync(path.join(args.output, "summary.json"),
  JSON.stringify(summary, null, 2));
await pair(args);
for (let index = 0; index < args.runs; index++) {
  const run = { index, ...await pair(args) };
  run.passed = run.requests.every(item =>
    JSON.stringify(item.token_ids) === JSON.stringify(EXPECTED[item.name]));
  summary.runs.push(run);
  save();
  if (!run.passed) throw new Error(`run${index} output differs from expected token IDs`);
}
summary.all_passed = true;
save();
process.stdout.write(`${JSON.stringify({ all_passed: true, summary: path.join(args.output, "summary.json") })}\n`);
