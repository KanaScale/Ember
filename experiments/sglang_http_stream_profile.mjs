/** Measure SGLang's native streaming API from the client side. Requires Node 20+. */

import fs from "node:fs";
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
  const result = { url: "http://127.0.0.1:30000", runs: 3, staggerMs: 10 };
  for (let i = 2; i < process.argv.length; i += 2) {
    const key = process.argv[i];
    const value = process.argv[i + 1];
    if (!value || !["--url", "--output", "--runs", "--stagger-ms"].includes(key)) {
      throw new Error(`invalid argument: ${key}`);
    }
    if (key === "--url") result.url = value.replace(/\/$/, "");
    if (key === "--output") result.output = value;
    if (key === "--runs") result.runs = Number(value);
    if (key === "--stagger-ms") result.staggerMs = Number(value);
  }
  if (!result.output || !Number.isInteger(result.runs) || result.runs < 1 ||
      !Number.isFinite(result.staggerMs) || result.staggerMs < 0) {
    throw new Error("require --output, positive --runs, nonnegative --stagger-ms");
  }
  return result;
}

function consumeEvent(event, sampleTimes, tokenIds) {
  const data = event.split(/\r?\n/).filter(line => line.startsWith("data:"))
    .map(line => line.slice(5).trim()).join("\n");
  if (!data || data === "[DONE]") return tokenIds;
  const payload = JSON.parse(data);
  if (payload.error) throw new Error(JSON.stringify(payload.error));
  const current = payload.output_ids;
  if (!Array.isArray(current)) throw new Error("stream event has no output_ids");
  if (current.length < tokenIds.length ||
      tokenIds.some((value, index) => value !== current[index])) {
    throw new Error("stream output_ids are not cumulative");
  }
  if (current.length > tokenIds.length) {
    sampleTimes.push(...Array(current.length - tokenIds.length).fill(performance.now()));
  }
  return current;
}

async function request(url, name, prompt) {
  const started = performance.now();
  const response = await fetch(`${url}/generate`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      text: prompt,
      sampling_params: { temperature: 0, max_new_tokens: 8 },
      stream: true,
    }),
    signal: AbortSignal.timeout(120_000),
  });
  if (!response.ok) throw new Error(`${name}: HTTP ${response.status}: ${await response.text()}`);
  let buffer = "";
  let tokenIds = [];
  const sampleTimes = [];
  const decoder = new TextDecoder();
  for await (const chunk of response.body) {
    buffer += decoder.decode(chunk, { stream: true });
    buffer = buffer.replaceAll("\r\n", "\n");
    let boundary;
    while ((boundary = buffer.indexOf("\n\n")) >= 0) {
      tokenIds = consumeEvent(buffer.slice(0, boundary), sampleTimes, tokenIds);
      buffer = buffer.slice(boundary + 2);
    }
  }
  if (buffer.trim()) tokenIds = consumeEvent(buffer, sampleTimes, tokenIds);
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
  };
}

async function pair(url, staggerMs) {
  const firstStarted = performance.now();
  const long = request(url, "long", LONG_PROMPT);
  await new Promise(resolve => {
    const tick = () => performance.now() - firstStarted >= staggerMs
      ? resolve() : setImmediate(tick);
    tick();
  });
  const short = request(url, "short", BASE_PROMPT);
  const requests = await Promise.all([long, short]);
  const actualStaggerMs = requests[1]._started_at - requests[0]._started_at;
  for (const item of requests) delete item._started_at;
  return { actual_stagger_ms: actualStaggerMs, requests };
}

const args = options();
fs.mkdirSync(args.output, { recursive: false });
const summary = { url: args.url, runs_requested: args.runs,
  stagger_ms: args.staggerMs, measurement: "client HTTP SSE event arrival", runs: [] };
const save = () => fs.writeFileSync(path.join(args.output, "summary.json"),
  JSON.stringify(summary, null, 2));
await pair(args.url, args.staggerMs);
for (let index = 0; index < args.runs; index++) {
  const run = { index, ...await pair(args.url, args.staggerMs) };
  run.passed = run.requests.every(item =>
    JSON.stringify(item.token_ids) === JSON.stringify(EXPECTED[item.name]));
  summary.runs.push(run);
  save();
  if (!run.passed) throw new Error(`run${index} output differs from expected token IDs`);
}
summary.all_passed = true;
save();
process.stdout.write(`${JSON.stringify({ all_passed: true, summary: path.join(args.output, "summary.json") })}\n`);
