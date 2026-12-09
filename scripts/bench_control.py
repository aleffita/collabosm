"""Measure an already-running local gateway; never allocates or reconfigures a GPU."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import time
from pathlib import Path

import httpx


def percentile(values, fraction):
    values = sorted(values)
    return values[min(len(values) - 1, math.ceil(len(values) * fraction) - 1)] if values else None


def load_cases(path):
    cases = []
    ids = set()
    for number, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        case = json.loads(line)
        if not isinstance(case, dict) or not isinstance(case.get('id'), str) or not case['id']:
            raise ValueError(f'Case {number} must have a non-empty id')
        body = case.get('request')
        if not isinstance(body, dict) or not isinstance(body.get('messages'), list) or not body['messages']:
            raise ValueError(f'Case {number} must have request.messages')
        if case['id'] in ids or body.get('n', 1) != 1:
            raise ValueError(f'Case {number} must have a unique id and exactly one completion')
        if 'expect' in case and not isinstance(case['expect'], str):
            raise ValueError(f'Case {number} expect must be a string')
        ids.add(case['id'])
        cases.append(case)
    if not cases:
        raise ValueError('The JSONL file has no cases')
    return cases


def synthetic_request(ident, tokens, prefix_lines, independent):
    prefix = f'Independent project {ident}.\n' if independent else 'Shared project workspace.\n'
    prefix += ('Project notes: the local gateway serves Qwen4 and retains allocation identity.\n' * prefix_lines)
    question = f'Agent {ident}: explain the benefits of caching and continuous batching in numbered steps.'
    return {'messages': [{'role': 'user', 'content': prefix + question}], 'max_tokens': tokens,
            'temperature': 0, 'chat_template_kwargs': {'enable_thinking': False}}


async def request(client, model, ident, tokens, prefix_lines, independent, case=None):
    payload = case['request'] if case else synthetic_request(ident, tokens, prefix_lines, independent)
    body = dict(payload, model=model, stream=True,
                stream_options={**(payload.get('stream_options') or {}), 'include_usage': True})
    if 'max_tokens' not in body and 'max_completion_tokens' not in body:
        body['max_tokens'] = tokens
    request_digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    result = {'agent': ident, 'case_id': case['id'] if case else None, 'request_sha256': request_digest}
    start = time.perf_counter()
    first = last = answer_first = None
    usage, output, answer = None, '', ''
    reasoning_chars = 0
    try:
        async with client.stream('POST', '/v1/chat/completions', json=body) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith('data: ') or line == 'data: [DONE]':
                    continue
                item = json.loads(line[6:])
                if item.get('error'):
                    err = item['error']
                    raise ValueError(f"Upstream SSE error: {err.get('type') or err.get('code') or 'unknown'}")
                usage = item.get('usage') or usage
                for choice in item.get('choices', []):
                    delta = choice.get('delta', {})
                    content = delta.get('content') or ''
                    reasoning = delta.get('reasoning_content') or delta.get('reasoning') or ''
                    text = reasoning + content
                    if text:
                        first = first or time.perf_counter()
                        last = time.perf_counter()
                        output += text
                    if content:
                        answer_first = answer_first or last
                        answer += content
                    reasoning_chars += len(reasoning)
        count = (usage or {}).get('completion_tokens')
        return {**result, 'ok': bool(count), 'usage': usage,
                'ttft_s': first - start if first else None, 'elapsed_s': time.perf_counter() - start,
                'answer_ttft_s': answer_first - start if answer_first else None,
                'reasoning_chars': reasoning_chars,
                'client_decode_tps': (count - 1) / (last - first)
                if count and count > 1 and first is not None and last > first else None,
                'expected_match': answer.strip() == case['expect'].strip() if case and 'expect' in case else None,
                'output_sha256': hashlib.sha256(output.encode()).hexdigest()}
    except Exception as exc:
        return {**result, 'ok': False, 'error': str(exc), 'elapsed_s': time.perf_counter() - start}


async def run(args):
    cases = load_cases(args.case_file) if args.case_file else []
    requested_concurrency = args.concurrency or ('1' if cases else '1,4,8,16,32')
    async with httpx.AsyncClient(base_url=args.base, timeout=1800, trust_env=False,
                                 limits=httpx.Limits(max_connections=64, max_keepalive_connections=64)) as client:
        status = (await client.get('/control/status')).json()
        if status['stage'] != 'ready':
            raise SystemExit('The existing runtime must be ready; this tool cannot start a GPU.')
        client.headers['Authorization'] = 'Bearer ' + status['local_key']
        record = {'at': time.time(), 'model': status['live_model'], 'allocation': status.get('allocation'),
                  'runtime': status.get('runtime_configuration'), 'prefix': 'independent' if args.independent else 'shared',
                  'max_tokens': args.tokens, 'prefix_lines': args.prefix_lines,
                  'case_count': len(cases), 'waves': []}
        for concurrency in map(int, requested_concurrency.split(',')):
            if not 1 <= concurrency <= 64:
                raise SystemExit('Concurrency must be 1..64')
            count = max(len(cases), concurrency)
            for round_index in range(args.rounds):
                start = time.perf_counter()
                rows = []
                for offset in range(0, count, concurrency):
                    rows.extend(await asyncio.gather(*(
                        request(client, status['live_model'], f'{round_index}-{i}', args.tokens,
                                args.prefix_lines, args.independent, cases[i % len(cases)] if cases else None)
                        for i in range(offset, min(count, offset + concurrency))
                    )))
                elapsed = time.perf_counter() - start
                good = [row for row in rows if row['ok']]
                ttft = [row['ttft_s'] for row in good if row['ttft_s'] is not None]
                scored = [row['expected_match'] for row in good if row['expected_match'] is not None]
                wave = {'concurrency': concurrency, 'round': round_index, 'elapsed_s': elapsed,
                        'succeeded': len(good), 'failed': len(rows) - len(good),
                        'exact_matches': sum(scored), 'cases_scored': len(scored),
                        'aggregate_output_tps_including_prefill': sum(row['usage']['completion_tokens'] for row in good) / elapsed,
                        'ttft_p50_s': percentile(ttft, .5), 'ttft_p95_s': percentile(ttft, .95), 'requests': rows}
                record['waves'].append(wave)
                print(json.dumps({k: v for k, v in wave.items() if k != 'requests'}), flush=True)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(record, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='http://127.0.0.1:3020')
    parser.add_argument('--concurrency')
    parser.add_argument('--case-file', type=Path, help='JSONL with id, request and optional exact expect')
    parser.add_argument('--tokens', type=int, default=64)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--prefix-lines', type=int, default=128)
    parser.add_argument('--independent', action='store_true')
    parser.add_argument('--output', required=True, type=Path)
    asyncio.run(run(parser.parse_args()))
