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


async def request(client, model, ident, tokens, prefix_lines, independent):
    prefix = f'Independent project {ident}.\n' if independent else 'Shared project workspace.\n'
    prefix += ('Project notes: the local gateway serves Qwen4 and retains allocation identity.\n' * prefix_lines)
    question = f'Agent {ident}: explain the benefits of caching and continuous batching in numbered steps.'
    body = {'model': model, 'messages': [{'role': 'user', 'content': prefix + question}],
            'max_tokens': tokens, 'temperature': 0, 'chat_template_kwargs': {'enable_thinking': False},
            'stream': True, 'stream_options': {'include_usage': True}}
    start = time.perf_counter()
    first = last = None
    usage, output = None, ''
    try:
        async with client.stream('POST', '/v1/chat/completions', json=body) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith('data: ') or line == 'data: [DONE]':
                    continue
                item = json.loads(line[6:])
                usage = item.get('usage') or usage
                for choice in item.get('choices', []):
                    delta = choice.get('delta', {})
                    text = delta.get('content') or delta.get('reasoning_content') or ''
                    if text:
                        first = first or time.perf_counter()
                        last = time.perf_counter()
                        output += text
        count = (usage or {}).get('completion_tokens')
        return {'agent': ident, 'ok': bool(count), 'usage': usage,
                'ttft_s': first - start if first else None, 'elapsed_s': time.perf_counter() - start,
                'client_decode_tps': (count - 1) / (last - first) if count and count > 1 and last > first else None,
                'output_sha256': hashlib.sha256(output.encode()).hexdigest()}
    except Exception as exc:
        return {'agent': ident, 'ok': False, 'error': str(exc), 'elapsed_s': time.perf_counter() - start}


async def run(args):
    async with httpx.AsyncClient(base_url=args.base, timeout=1800, trust_env=False,
                                 limits=httpx.Limits(max_connections=64, max_keepalive_connections=64)) as client:
        status = (await client.get('/control/status')).json()
        if status['stage'] != 'ready':
            raise SystemExit('The existing runtime must be ready; this tool cannot start a GPU.')
        client.headers['Authorization'] = 'Bearer ' + status['local_key']
        record = {'at': time.time(), 'model': status['live_model'], 'allocation': status.get('allocation'),
                  'runtime': status.get('runtime_configuration'), 'prefix': 'independent' if args.independent else 'shared',
                  'max_tokens': args.tokens, 'prefix_lines': args.prefix_lines, 'waves': []}
        for concurrency in map(int, args.concurrency.split(',')):
            if not 1 <= concurrency <= 64:
                raise SystemExit('Concurrency must be1..64')
            for round_index in range(args.rounds):
                start = time.perf_counter()
                rows = await asyncio.gather(*(request(client, status['live_model'], f'{round_index}-{i}',
                                    args.tokens, args.prefix_lines, args.independent) for i in range(concurrency)))
                elapsed = time.perf_counter() - start
                good = [row for row in rows if row['ok']]
                ttft = [row['ttft_s'] for row in good if row['ttft_s'] is not None]
                wave = {'concurrency': concurrency, 'round': round_index, 'elapsed_s': elapsed,
                        'succeeded': len(good), 'failed': concurrency - len(good),
                        'aggregate_output_tps_including_prefill': sum(row['usage']['completion_tokens'] for row in good) / elapsed,
                        'ttft_p50_s': percentile(ttft, .5), 'ttft_p95_s': percentile(ttft, .95), 'requests': rows}
                record['waves'].append(wave)
                print(json.dumps({k: v for k, v in wave.items() if k != 'requests'}), flush=True)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(record, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='http://127.0.0.1:3020')
    parser.add_argument('--concurrency', default='1,4,8,16,32')
    parser.add_argument('--tokens', type=int, default=64)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--prefix-lines', type=int, default=128)
    parser.add_argument('--independent', action='store_true')
    parser.add_argument('--output', required=True, type=Path)
    asyncio.run(run(parser.parse_args()))
