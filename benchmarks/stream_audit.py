"""Audit raw Completions SSE independently of AIPerf's success flag."""
import json


def audit_stream(raw, expected_tokens):
    problems, fragments, content_times = [], [], []
    done, finished, usage = False, False, None
    previous_time = raw['start_perf_ns']
    for response in raw.get('responses', []):
        timestamp = response['perf_ns']
        if timestamp < previous_time:
            problems.append('Nonmonotonic SSE timestamps')
        previous_time = timestamp
        for packet in response.get('packets', []):
            if packet.get('name') != 'data':
                continue
            if done:
                problems.append('SSE data after DONE')
                continue
            value = packet['value']
            if value.strip() == '[DONE]':
                done = True
                continue
            try:
                body = json.loads(value)
            except (ValueError, TypeError):
                problems.append('Invalid SSE JSON')
                continue
            if not isinstance(body, dict) or body.get('error'):
                problems.append('SSE error payload')
                continue
            if 'choices' not in body or not isinstance(body['choices'], list):
                problems.append('Not a Completions response')
                continue
            for choice in body['choices']:
                if choice.get('index') != 0 or not isinstance(choice.get('text'), str):
                    problems.append('Invalid Completions choice')
                    continue
                text = choice['text']
                if text:
                    if finished:
                        problems.append('Content after finish_reason')
                    fragments.append(text)
                    content_times.append(timestamp)
                reason = choice.get('finish_reason')
                if reason is not None:
                    if reason != 'length':
                        problems.append('Fixed-length request did not finish by length')
                    finished = True
            if body.get('usage') is not None:
                usage = body['usage']
    if not done: problems.append('Missing DONE')
    if not finished: problems.append('Missing finish_reason')
    if not content_times: problems.append('Empty content stream')
    if not isinstance(usage, dict) or usage.get('completion_tokens') != expected_tokens:
        problems.append('Missing or wrong raw completion usage')
    ttft = (content_times[0] - raw['start_perf_ns']) / 1e6 if content_times else None
    if ttft is not None and ttft <= 0:
        problems.append('Nonpositive content TTFT')
    if raw.get('status') != 200: problems.append('HTTP request failed')
    return {'errors': sorted(set(problems)), 'text': ''.join(fragments), 'done': done,
            'ttft_ms': ttft, 'content_chunks': len(content_times), 'usage': usage}
