"""Seed and replay the published Basalt 1M restore workload through an existing local gateway."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import time
from pathlib import Path

import httpx
from scripts.bench_control import request
from scripts.probe_long_context import long_prompt

BASE = 'http://127.0.0.1:3020'
RECIPE = 'l4/qwen4-35b-a3b-orca-33g-basalt'
PROFILE = {
    'ENGINE': 'basalt-qwen4',
    'MODEL_REVISION': '159226e3013b97f8d253ed12e81953cfa95db83a',
    'BASALT_CONTEXT': '1048576',
    'BASALT_DISK_CACHE_MIB': '20480',
}
BASELINE = 'docs/evidence/qwen4-l4-basalt-restore-io-2026-12-10.json'
BASELINE_ENGINE = 'e8c8e73e09183076078c1ca8f7bed94a3c169f7231a075b9417cc9a4daff85df'
CANONICAL_TOKENS = 1_048_514
SHORT_DELAYS = (7, 14)
SECOND_DELAY = 10


def long_case(ident, lines, marker):
    return {'id': ident, 'expect': marker, 'request': {
        'messages': [{'role': 'user', 'content': long_prompt(lines, marker)}],
        'temperature': 0, 'max_tokens': 16, 'chat_template_kwargs': {'enable_thinking': False},
    }}


def short_case(marker):
    return {'id': marker, 'expect': marker, 'request': {
        'messages': [{'role': 'user', 'content': f'Reply with exactly {marker}.'}],
        'temperature': 0, 'seed': 42, 'reasoning_effort': 'none', 'max_tokens': 32,
    }}


def prompt_sha(case):
    return hashlib.sha256(case['request']['messages'][0]['content'].encode()).hexdigest()


async def status(client):
    data = (await client.get('/control/status', timeout=10)).raise_for_status().json()
    allocation = data.get('allocation') or {}
    config = data.get('runtime_configuration') or {}
    if (data.get('stage') != 'ready' or data.get('selected') != RECIPE or
            not all(str(config.get(k)) == v for k, v in PROFILE.items()) or
            not all(allocation.get(k) for k in ('session', 'endpoint')) or
            not data.get('operation_id') or not data.get('live_model') or
            not isinstance(data.get('active_requests'), int)):
        raise ValueError('The tracked L4 Basalt Orca runtime must be ready with 1M context and 20 GiB of disk cache')
    return data


def identity(data):
    allocation = data['allocation']
    return {k: allocation[k] for k in ('session', 'endpoint')}


async def checked_status(client, expected):
    data = await status(client)
    if identity(data) != identity(expected) or data['operation_id'] != expected['operation_id']:
        raise ValueError('The allocation or runtime changed during the workload')
    return data


async def sample(client, model, case):
    start = time.monotonic()
    stream = await request(client, model, case['id'], 32, 0, False, case)
    usage = stream.get('usage') or {}
    return {
        'id': case['id'], 'prompt_sha256': prompt_sha(case),
        'start_monotonic_s': start, 'finish_monotonic_s': time.monotonic(),
        'prompt_tokens': usage.get('prompt_tokens'), 'output_tokens': usage.get('completion_tokens'),
        'cached_tokens': (usage.get('prompt_tokens_details') or {}).get('cached_tokens'),
        'ttft_s': stream.get('answer_ttft_s'), 'wall_s': stream.get('elapsed_s'),
        'ok': bool(stream['ok'] and stream.get('expected_match')),
    }


async def replay(client, data, histories):
    shorts = [short_case(f'ORCA-OTHER-{suffix}') for suffix in ('2468', '6428')]
    long = asyncio.create_task(sample(client, data['live_model'], histories[0]))
    try:
        async with asyncio.timeout(15):
            while not long.done():
                current = await checked_status(client, data)
                if current['active_requests'] == 1:
                    admitted = time.monotonic()
                    break
                if current['active_requests'] > 1:
                    raise ValueError('Another request is running on the gateway')
                await asyncio.sleep(0.1)
            else:
                return {'long': await long, 'overlap': [], 'alone_after': []}

        async def overlap(case, model, delay):
            await asyncio.sleep(max(0, admitted + delay - time.monotonic()))
            current = await checked_status(client, data)
            if long.done() or not current['active_requests']:
                return {'id': case['id'], 'ok': False, 'started_before_long_finished': False,
                        'skipped': 'long request is no longer in flight'}
            row = await sample(client, model, case)
            row.update(delay_s=row['start_monotonic_s'] - admitted, started_before_long_finished=True,
                       finished_before_long=not long.done())
            return row

        async with asyncio.TaskGroup() as group:
            peers = [group.create_task(overlap(case, 'Qwen4', delay))
                     for case, delay in zip(shorts, SHORT_DELAYS, strict=True)]
            if len(histories) == 2:
                peers.append(group.create_task(overlap(histories[1], data['live_model'], SECOND_DELAY)))
        main = await long
        peers = [task.result() for task in peers]
        alone = []
        if all(row['ok'] for row in [main, *peers]):
            for case in shorts:
                await checked_status(client, data)
                alone.append(await sample(client, 'Qwen4', case))
        return {'long': main, 'overlap': peers, 'alone_after': alone}
    finally:
        if not long.done():
            long.cancel()
            await asyncio.gather(long, return_exceptions=True)


async def run(client, *, seed=None, second=False, engine_sha256=None):
    data = await status(client)
    operation = data['operation_id']
    if data['active_requests'] != 0:
        raise ValueError('Wait for existing streams to finish before sending the workload')
    histories = [long_case('canonical', 58_248, 'ORCA-L4-7319')]
    if second:
        histories.append(long_case('secondary', 14_563, 'ORCA-L4-5846'))
    receipt = {'phase': 'seed' if seed is None else 'replay', 'at': time.time(),
               'baseline': BASELINE, 'allocation': identity(data), 'operation_id': operation,
               'model': data['live_model'], 'profile': PROFILE,
               'reported_runtime_artifact': data['runtime_configuration'].get('BASALT_RUNTIME'),
               'operator_engine_sha256': engine_sha256,
               'matches_baseline_engine': engine_sha256 == BASELINE_ENGINE if engine_sha256 else None}
    client.headers['Authorization'] = 'Bearer ' + data['local_key']
    if seed is None:
        rows = [await sample(client, data['live_model'], histories[0])]
        if len(histories) == 2 and rows[0]['ok'] and rows[0]['prompt_tokens'] == CANONICAL_TOKENS:
            await checked_status(client, data)
            rows.append(await sample(client, data['live_model'], histories[1]))
        receipt['histories'] = rows
        passed = (len(rows) == len(histories) and rows[0]['prompt_tokens'] == CANONICAL_TOKENS and
                  all(row['ok'] for row in rows) and
                  (len(rows) == 1 or 250_000 <= (rows[1]['prompt_tokens'] or 0) <= 270_000))
    else:
        seeded = seed.get('histories', [])
        if (seed.get('phase') != 'seed' or seed.get('ok') is not True or
                seed.get('allocation') != identity(data) or seed.get('profile') != PROFILE or
                seed.get('model') != data['live_model'] or
                [row['prompt_sha256'] for row in seeded] != [prompt_sha(case) for case in histories]):
            raise ValueError('The seed receipt must match this allocation, profile, and fixture set')
        events = [event for event in data.get('events', []) if event.get('at', 0) >= seed['at']]
        requested = any(
            event.get('kind') == 'requested' and event.get('operation') == operation and
            event.get('recipe') == RECIPE for event in events
        )
        stopped = any(
            event.get('kind') == 'runtime_stop' and event.get('ok') is True and
            event.get('operation') in (operation, seed['operation_id']) for event in events
        )
        if operation == seed.get('operation_id') or not requested or not stopped:
            raise ValueError('Reapply the runtime on this allocation between seed and replay')
        result = await replay(client, data, histories)
        receipt.update(result, cache_tier='unverified')
        long = result['long']
        peers = result['overlap']
        passed = (long['ok'] and long['prompt_tokens'] == CANONICAL_TOKENS and
                  long['cached_tokens'] == CANONICAL_TOKENS - 1 and
                  len(peers) == len(histories) + 1 and len(result['alone_after']) == 2 and
                  all(row['started_before_long_finished'] for row in peers) and
                  all(row['ok'] and row['prompt_tokens'] == 36 for row in [*peers[:2], *result['alone_after']]))
        if second and passed:
            secondary_tokens = seeded[1]['prompt_tokens']
            passed = (peers[2]['ok'] and peers[2]['prompt_tokens'] == secondary_tokens and
                      peers[2]['cached_tokens'] == secondary_tokens - 1)
    current = await checked_status(client, data)
    receipt['ok'] = bool(passed and current['active_requests'] == 0)
    return receipt


async def main(args):
    seed = json.loads(args.seed.read_text(encoding='utf-8')) if args.seed else None
    async with httpx.AsyncClient(base_url=BASE, trust_env=False, timeout=args.timeout) as client:
        receipt = await run(client, seed=seed, second=args.second_history, engine_sha256=args.engine_sha256)
    with args.output.open('x', encoding='utf-8') as output:
        output.write(json.dumps(receipt, indent=2) + '\n')
    return receipt['ok']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=Path, help='Replay from this prior seed receipt. Omit to send seed prompts.')
    parser.add_argument('--second-history', action='store_true', help='Seed or replay a distinct ~262K-token history')
    parser.add_argument('--engine-sha256', help='Runtime binary SHA-256 measured by the operator inside the VM')
    parser.add_argument('--timeout', type=float, default=1800, help='Maximum idle time per HTTP read, in seconds')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error('Choose an unused output path inside an existing directory')
    if args.engine_sha256 and not re.fullmatch('[0-9a-f]{64}', args.engine_sha256):
        parser.error('Provide the lowercase SHA-256 digest of the runtime binary')
    try:
        raise SystemExit(0 if asyncio.run(main(args)) else 1)
    except (httpx.HTTPError, OSError, TimeoutError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')
