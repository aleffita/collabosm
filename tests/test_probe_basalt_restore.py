import asyncio
import json
from pathlib import Path

import httpx
import pytest
from scripts import probe_basalt_restore as probe


def test_restore_workload_preserves_published_prompt_bytes():
    baseline = json.loads((Path(__file__).parents[1] / probe.BASELINE).read_text(encoding='utf-8'))['disk_restore_overlap']
    assert probe.prompt_sha(probe.long_case('canonical', 58_248, 'ORCA-L4-7319')) == baseline['fixture_sha256']
    assert [probe.prompt_sha(probe.short_case(f'ORCA-OTHER-{suffix}')) for suffix in ('2468', '6428')] == [
        row['prompt_sha256'] for row in baseline['short_requests']
    ]
    assert list(probe.SHORT_DELAYS) == [row['delay_s'] for row in baseline['short_requests']]


def completion(marker, prompt_tokens, cached_tokens):
    frames = [{'choices': [{'delta': {'content': marker}}]}, {'usage': {
        'prompt_tokens': prompt_tokens, 'completion_tokens': 10,
        'prompt_tokens_details': {'cached_tokens': cached_tokens},
    }}]
    return httpx.Response(200, text=''.join(f'data: {json.dumps(frame)}\n\n' for frame in frames) + 'data: [DONE]\n\n')


def test_seed_and_replay_observe_overlap_on_same_allocation(monkeypatch):
    # The ordering is controlled by events, so the test does not wait 14 real seconds.
    monkeypatch.setattr(probe, 'SHORT_DELAYS', (0, 0))
    monkeypatch.setattr(probe, 'SECOND_DELAY', 0)

    async def exercise():
        operation = 'seed-op'
        allocation = {'session': 'current-session', 'endpoint': 'current-endpoint', 'private': 'bad-echo'}
        active = 0
        marker_seen = asyncio.Event()
        peers_remaining = 3
        requests = []
        events = []

        async def handler(req):
            nonlocal active, peers_remaining
            if req.url.path == '/control/status':
                assert req.method == 'GET'
                return httpx.Response(200, json={
                    'stage': 'ready', 'selected': probe.RECIPE, 'live_model': 'actual-model',
                    'allocation': allocation, 'runtime_configuration': probe.PROFILE,
                    'local_key': 'test-secret', 'operation_id': operation, 'events': events,
                    'active_requests': active,
                })
            assert req.url.path == '/v1/chat/completions' and req.method == 'POST'
            assert req.headers['Authorization'] == 'Bearer test-secret'
            body = json.loads(req.content)
            assert body['stream'] and body['stream_options']['include_usage']
            prompt = body['messages'][0]['content']
            marker = prompt.split('ORCA-', 1)[1].split('.', 1)[0]
            marker = 'ORCA-' + marker
            requests.append((operation, marker))
            long_marker = marker == 'ORCA-L4-7319'
            secondary = marker == 'ORCA-L4-5846'
            tokens = probe.CANONICAL_TOKENS if long_marker else 262_184 if secondary else 36
            assert body['model'] == ('actual-model' if long_marker or secondary else 'Qwen4')
            active += 1
            try:
                if operation == 'replay-op':
                    if long_marker:
                        await marker_seen.wait()
                    elif peers_remaining:
                        peers_remaining -= 1
                        if peers_remaining == 0:
                            # Return the third peer to the client before ending the long request.
                            asyncio.get_running_loop().call_soon(marker_seen.set)
                return completion(marker, tokens, tokens - 1 if operation == 'replay-op' else 0)
            finally:
                active -= 1

        async with httpx.AsyncClient(base_url=probe.BASE, transport=httpx.MockTransport(handler)) as client:
            seed = await probe.run(client, second=True)
            assert seed['ok'] and len(seed['histories']) == 2
            with pytest.raises(ValueError, match='Reapply the runtime'):
                await probe.run(client, seed=seed, second=True)
            operation = 'replay-op'
            events.append({'kind': 'requested', 'operation': operation, 'recipe': probe.RECIPE, 'at': seed['at'] + 1})
            with pytest.raises(ValueError, match='Reapply the runtime'):
                await probe.run(client, seed=seed, second=True)
            events.append({'kind': 'runtime_stop', 'operation': operation, 'ok': True, 'at': seed['at'] + 2})
            allocation['endpoint'] = 'replaced-endpoint'
            with pytest.raises(ValueError, match='match this allocation'):
                await probe.run(client, seed=seed, second=True)
            allocation['endpoint'] = 'current-endpoint'
            with pytest.raises(ValueError, match='fixture set'):
                await probe.run(client, seed=seed, second=False)
            assert len(requests) == 2
            result = await probe.run(client, seed=seed, second=True, engine_sha256='a' * 64)

        assert result['ok']
        assert result['matches_baseline_engine'] is False
        assert result['cache_tier'] == 'unverified'
        assert result['long']['cached_tokens'] == 1_048_513
        assert result['overlap'][2]['cached_tokens'] == 262_183
        assert all(row['started_before_long_finished'] for row in result['overlap'])
        assert all(row['finished_before_long'] for row in result['overlap'])
        assert len(result['alone_after']) == 2 and len(requests) == 8
        assert 'test-secret' not in json.dumps(result) and 'bad-echo' not in json.dumps(result)

    asyncio.run(exercise())
