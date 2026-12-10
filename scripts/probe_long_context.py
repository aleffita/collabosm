"""Explicit paid long-input probe of an existing runtime; no allocation/reconfiguration."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import httpx


def long_prompt(lines: int, marker: str = 'ORCA-L4-7319') -> str:
    filler = 'The workshop log records routine maintenance of a blue machine. All items are ordinary observations.\n'
    return (f'Remember this unique passphrase: {marker}.\n' + filler * lines +
            '\nWhat was the unique passphrase? Answer only the passphrase.')


def run(args):
    root = 'http://127.0.0.1:3020'
    status = httpx.get(root + '/control/status').json()
    if status['stage'] != 'ready':
        raise SystemExit('Existing runtime must be ready')
    prompt = long_prompt(args.lines)
    body = {'model': status['live_model'], 'messages': [{'role': 'user', 'content': prompt}],
            'max_tokens': 16, 'temperature': 0, 'chat_template_kwargs': {'enable_thinking': False},
            'stream': True, 'stream_options': {'include_usage': True}}
    row = {'at': time.time(), 'model': status['live_model'], 'allocation': status.get('allocation'),
           'runtime': status.get('runtime_configuration'), 'lines': args.lines,
           'input_sha256': hashlib.sha256(prompt.encode()).hexdigest(), 'status': 'running'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(row, indent=2), encoding='utf-8')
    print(f'PROBE_STARTED lines={args.lines} bytes={len(prompt.encode())}', flush=True)
    start = time.perf_counter()
    first, answer, usage = None, '', None
    try:
        with httpx.stream('POST', root + '/v1/chat/completions', json=body,
                          headers={'Authorization': 'Bearer ' + status['local_key']}, timeout=args.timeout) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith('data: ') or line == 'data: [DONE]':
                    continue
                data = json.loads(line[6:])
                if data.get('error'):
                    raise RuntimeError(json.dumps(data['error']))
                usage = data.get('usage') or usage
                for choice in data.get('choices', []):
                    piece = choice.get('delta', {}).get('content') or ''
                    if piece:
                        first = first or time.perf_counter()
                        answer += piece
        row.update(status='completed' if usage and answer else 'failed', answer=answer, usage=usage,
                   ttft_s=first-start if first else None, passphrase_found='ORCA-L4-7319' in answer)
    except Exception as exc:
        row.update(status='failed', error=str(exc))
    row['elapsed_s'] = time.perf_counter() - start
    args.output.write_text(json.dumps(row, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in row.items() if k not in ('runtime', 'allocation')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lines', type=int, default=1350)
    parser.add_argument('--timeout', type=float, default=1800, help='Maximum idle time per HTTP read, in seconds')
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args())
