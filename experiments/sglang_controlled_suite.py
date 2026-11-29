"""Same-host, batched streaming correctness suite; not a throughput benchmark."""
import argparse
import json
from pathlib import Path
import socket
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

if __package__:
    from .sglang_samehost_throughput import PROMPT
else:
    from sglang_samehost_throughput import PROMPT


PROMPTS = {
    "colors": PROMPT,
    "arithmetic": "Complete these equations: 2+3=5, 7+8=15, 12+9=",
    "code": "def add(a, b):\n    return a + b\n\ndef multiply(a, b):\n",
    "chinese": "请用中文解释为什么一年有四个季节：",
    "extraction": "Record: name=Alice; age=24; city=Paris. Convert this record to JSON:\n",
    "long_context": "Facts: " + "The red box contains three blue balls. " * 12 +
                    "\nQuestion: How many blue balls are in the red box? Answer:",
    "eos": "<|im_start|>user\nWhat is 2 + 2? Reply with just the digit.<|im_end|>\n"
           "<|im_start|>assistant\n<think>\n\n</think>\n\n",
}


def cases(suite="core"):
    if suite == 'tp4-boundary':
        return [dict(key=f'{key}-b{size}', prompts=[PROMPTS[key]] * size,
                     ignore_eos=True, max_new_tokens=64)
                for key, size in (('code', 38), ('code', 39), ('code', 64),
                                  ('long_context', 39), ('long_context', 64))] + [
            dict(key='mixed-eos-b64-to38', prompts=[PROMPTS['eos']] * 26 + [PROMPTS['code']] * 38,
                 ignore_eos=False, max_new_tokens=64, expected_decode_sizes=[64, 38])]
    if suite == "boundary":
        return [
            dict(key=f"{key}-b32", prompts=[PROMPTS[key]] * 32,
                 ignore_eos=True, max_new_tokens=64) for key in ("long_context", "code")
        ] + [dict(key="mixed-eos-b8", prompts=[PROMPTS[k] for k in
                  ("eos", "arithmetic", "code", "eos", "chinese", "extraction", "long_context", "eos")],
                  ignore_eos=False, max_new_tokens=64)]
    if suite != 'core':
        raise ValueError(f'unknown controlled suite: {suite}')
    result = []
    for key, prompt in PROMPTS.items():
        sizes = [1, 3, 4, 7, 8] if key == "colors" else [1, 4, 8]
        for size in sizes:
            result.append(dict(key=f"{key}-b{size}", prompts=[prompt] * size,
                               ignore_eos=key != "eos", max_new_tokens=64))
    result.append(dict(key="mixed-b8", prompts=[PROMPTS[k] for k in
                      ("colors", "arithmetic", "code", "chinese", "extraction",
                       "long_context", "colors", "arithmetic")],
                      ignore_eos=True, max_new_tokens=64))
    return result


def read_stream(lines, count, max_tokens, ignore_eos):
    results = [dict(token_ids=[], request_id=None, finish_reason=None) for _ in range(count)]
    event = []
    done = False
    for raw in lines:
        line = raw.decode("utf-8").rstrip("\r\n")
        if line:
            event.append(line)
            continue
        data = "\n".join(s[5:].strip() for s in event if s.startswith("data:"))
        event.clear()
        if data == "[DONE]":
            done = True
            break
        if not data:
            continue
        payload = json.loads(data)
        if "error" in payload:
            raise RuntimeError(payload["error"])
        index = payload.get("index", 0)
        if not isinstance(index, int) or not 0 <= index < count:
            raise ValueError("invalid streamed batch index")
        target = results[index]
        ids = payload["output_ids"]
        if not isinstance(ids, list) or ids[:len(target["token_ids"])] != target["token_ids"]:
            raise ValueError("noncumulative output_ids")
        meta = payload.get("meta_info", {})
        rid = meta.get("id")
        if not rid or target["request_id"] not in (None, rid):
            raise ValueError("missing or changed request ID")
        target.update(token_ids=ids, request_id=rid,
                      finish_reason=meta.get("finish_reason"),
                      prompt_tokens=meta.get("prompt_tokens"))
    if not done:
        raise ValueError("missing SSE DONE")
    for item in results:
        n = len(item["token_ids"])
        reason = item["finish_reason"] or {}
        allowed_reasons = {"length"} if n == max_tokens else set()
        if not ignore_eos:
            allowed_reasons.add("stop")
        if (not item["request_id"] or not 0 < n <= max_tokens
                or (ignore_eos and n != max_tokens)
                or reason.get("type") not in allowed_reasons):
            raise ValueError(f"incomplete or unexpected completion: {n}, {reason}")
    if len({item["request_id"] for item in results}) != count:
        raise ValueError("duplicate request IDs")
    return results


def generate(url, case, run):
    expected_ids = [f"ember-controlled-{case['key']}-r{run}-i{i}"
                    for i in range(len(case["prompts"]))]
    body = {"text": case["prompts"], "rid": expected_ids, "stream": True,
            "sampling_params": {"temperature": 0, "ignore_eos": case["ignore_eos"],
                                "max_new_tokens": case["max_new_tokens"]}}
    request = Request(url + "/generate", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request, timeout=180) as response:
        if response.headers.get_content_type() != "text/event-stream":
            raise ValueError("expected SSE")
        result = read_stream(response, len(expected_ids), case["max_new_tokens"], case["ignore_eos"])
    if [item["request_id"] for item in result] != expected_ids:
        raise ValueError("request order/identity changed")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True)
    p.add_argument("--expected-hostname", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--runs", type=int, default=2)
    p.add_argument("--suite", choices=("core", "boundary", "tp4-boundary"), default="core")
    args = p.parse_args()
    if socket.gethostname() != args.expected_hostname or urlsplit(args.url).hostname not in ("127.0.0.1", "localhost", "::1"):
        p.error("run on the expected host with a loopback URL")
    if args.runs < 1:
        p.error("runs must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {"client_hostname": socket.gethostname(), "url": args.url,
               "suite": args.suite, "timings_valid_for_performance": False,
               "cases": [], "all_passed": False}
    for case in cases(args.suite):
        for run in range(args.runs):
            requests = generate(args.url.rstrip("/"), case, run)
            summary["cases"].append({**case, "run": run, "requests": requests})
            (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary["all_passed"] = True
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_passed": True, "cases": len(summary["cases"])}))


if __name__ == "__main__":
    main()
