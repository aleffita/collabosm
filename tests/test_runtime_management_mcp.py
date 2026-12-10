"""Cross-resource invariants and the official SDK v2 tool contract."""

import asyncio
import json
import subprocess
import sys
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient
from mcp import Client

from collabosm.config import VM_DIR
from collabosm.lifecycle import ControllerLease
from collabosm.mcp_server import ControlClient, create_mcp
from collabosm.server import _enrich_models_payload, create_app


def test_existing_allocation_reconfigures_without_release(make_control, monkeypatch):
    cp = make_control()
    cp.allocation = {'session': 'cli-auto', 'endpoint': 'ep-owned', 'recipe': 'l4/qwen4-35b-a3b-orca-33g'}
    cp.session, cp.known_endpoint = 'cli-auto', 'ep-owned'
    cp.state['stage'] = 'failed'  # Local restart/failure must also reconcile the old model.
    launches = []
    monkeypatch.setattr(cp, '_start_job', launches.append)
    key = cp.local_key
    result = cp.select('l4/qwen4-35b-a3b-orca-33g', confirm=True, overrides={
        'context': 1048576, 'moe_offload_layers': 40, 'kv_offload': 'gpu', 'ubatch': 128})
    assert result['ok']
    assert launches[0]['restart_runtime'] is True
    assert launches[0]['env']['LLAMA_CONTEXT'] == '1048576'
    assert '-nkvo' not in launches[0]['env']['LLAMA_ENGINE_ARGS']
    assert cp.session == 'cli-auto' and cp.local_key == key
    assert not cp._client.stopped


def test_hardware_change_cannot_repurpose_existing_vm(make_control):
    cp = make_control()
    cp.allocation = {'session': 's', 'endpoint': 'ep', 'recipe': 'l4/qwen4-35b-a3b-orca-33g'}
    assert cp.select('a100-40g/qwen4-35b-a3b-orca-33g', confirm=True)['code'] == 'allocation_hardware_mismatch'
    assert not cp._client.stopped


@pytest.mark.parametrize("release_succeeds", [True, False])
def test_gpu_replacement_waits_for_confirmed_release(make_control, monkeypatch, release_succeeds):
    cp = make_control()
    original = {'session': 's', 'endpoint': 'ep', 'recipe': 'l4/qwen4-35b-a3b-orca-33g'}
    cp.allocation = original
    cp.session, cp.known_endpoint = 's', 'ep'
    cp.ledger.open_session(original['recipe'], 2.73)
    cp.state['accelerators'] = ['A100', 'L4']
    selected = 'a100-40g/qwen4-35b-a3b-orca-33g'
    launched = threading.Event()
    attempts = []

    def start(recipe):
        attempts.append((recipe["id"], recipe["restart_runtime"], cp.allocation, cp.ledger.has_open))
        launched.set()

    monkeypatch.setattr(cp, '_start_job', start)
    cp._client.sessions = [{'name': 's', 'endpoint': 'ep', 'hardware': 'L4'}]
    if not release_succeeds:
        monkeypatch.setattr(cp._client, 'stop_session', lambda *_a, **_kw: 1)
    assert cp.select(selected, confirm=True, replace_endpoint='old')['code'] == 'allocation_changed'
    preview = cp.select(selected, replace_endpoint='ep')
    assert preview['warning']['replace_endpoint'] == 'ep'
    assert not preview['warning']['reuse_allocation']
    assert not cp._client.stopped
    assert cp.select(selected, confirm=True, replace_endpoint='ep')['code'] == 'replacing_allocation'
    if release_succeeds:
        assert launched.wait(2)
        assert cp._client.stopped == [('s', 'ep')]
        assert attempts == [(selected, False, None, False)]
    else:
        deadline = time.monotonic() + 2
        while cp.state['stage'] == 'stopping' and time.monotonic() < deadline:
            time.sleep(.01)
        assert cp.state['stage'] == 'failed'
        assert cp.ledger.has_open and cp.allocation == original
        assert not attempts


@pytest.mark.parametrize(("created_now", "during_start", "releases"), [
    (False, True, False),
    (True, False, False),
    (True, True, True),
])
def test_release_on_start_failure_is_scoped_to_current_allocation(
    make_control, monkeypatch, created_now, during_start, releases,
):
    cp = make_control()
    cp.settings.on_start_failure = "release_created"
    cp.allocation = {"session": "s", "endpoint": "ep", "created": True}
    cp.known_endpoint = "ep"
    cp.operation_created_endpoint = "ep" if created_now else None
    calls = []
    monkeypatch.setattr(cp, "_do_stop", lambda reason, *_: calls.append(reason))
    cp._fail({"a": {}}, "test failure", during_start=during_start)
    assert calls == (["start_failed"] if releases else [])
    assert cp.state["stage"] == ("stopping" if releases else "failed")


def test_release_rejects_stale_endpoint_and_budget_uses_local_limit(make_control):
    cp = make_control()
    cp.known_endpoint = 'current'
    assert cp.stop(expected_endpoint='previous')['code'] == 'allocation_changed'
    assert not cp._client.stopped
    cp.ledger.data['closed_cu'] = cp.budget_cu
    cp.state['balance'] = {'cu': 9999}
    assert cp.select('l4/qwen4-35b-a3b-orca-33g', confirm=True)['code'] == 'budget'


def test_runtime_reapply_below_new_allocation_reserve(make_control):
    cp = make_control()
    recipe = 'l4/qwen4-35b-a3b-orca-33g'
    cp.ledger.data['closed_cu'] = cp.budget_cu - 2
    assert cp.select(recipe)['code'] == 'budget'

    cp.allocation = {'session': 's', 'endpoint': 'ep', 'recipe': recipe}
    preview = cp.select(recipe)
    assert preview['code'] == 'confirm_required'
    assert preview['warning']['reuse_allocation'] is True

    cp.ledger.data['closed_cu'] = cp.budget_cu - 0.05
    preview = cp.select(recipe)
    assert preview['code'] == 'confirm_required'
    assert preview['warning']['cu_left'] == 0.05

    cp.ledger.data['closed_cu'] = cp.budget_cu
    assert cp.select(recipe, confirm=True)['code'] == 'budget'


def test_runtime_preview_exposes_prefix_checkpoint_on_the_existing_gpu(make_control, monkeypatch):
    cp = make_control()
    model = 'qwen4-35b-a3b-orca-w4a16-vllm'
    cp.allocation = {'session': 'cli-auto', 'endpoint': 'ep-owned', 'recipe': f'l4/{model}'}
    monkeypatch.setattr(cp, '_hf_present', lambda: True)
    with TestClient(create_app(cp)) as client:
        response = client.post('/control/runtime/apply', json={
            'model': model,
            'confirm': False,
            'overrides': {'context': 820000, 'memory_profile': 'nvfp4', 'prefix_match_unit': 64},
        })
    result = response.json()
    assert result['code'] == 'confirm_required'
    assert result['warning']['reuse_allocation'] is True
    assert result['warning']['context'] == 820000
    args = json.loads(result['warning']['env_overrides']['VLLM_EXTRA_ARGV'])
    assert args[args.index('--prefix-match-unit') + 1] == '64'
    assert '--enable-mamba-shared-prefix-checkpoint' in args
    assert not cp._client.stopped


def test_campaign_budget_uses_fresh_colab_balance(make_control):
    cp = make_control()
    recipe = 'l4/qwen4-35b-a3b-orca-33g'
    cp.ledger.data['closed_cu'] = 40.005
    assert cp.preferences({'budget_cu': 40, 'budget_start_balance_cu': 724})['ok']
    assert cp.select(recipe)['code'] == 'budget_balance_pending'

    cp.state['balance'] = {'cu': 715.57, 'checked_at': time.time()}
    assert cp.status()['cu_used'] == 8.43
    preview = cp.select(recipe)
    assert preview['warning']['cu_left'] == 31.57
    assert cp.ledger.summary()['cu_used'] == 40.005

    cp.state['balance'] = {'cu': 683.99, 'checked_at': time.time()}
    assert cp.select(recipe, confirm=True)['code'] == 'budget'


def test_pause_keeps_billing_and_allocation(make_control, monkeypatch):
    cp = make_control()
    cp.allocation = {'session': 's', 'endpoint': 'ep'}
    cp.state['stage'] = 'ready'
    cp.ledger.open_session(recipe_id='r', cu_per_hour=2.73)
    monkeypatch.setattr(cp, '_stop_runtime_owned', lambda: True)
    assert cp.stop_runtime()['allocation_preserved'] is True
    deadline = time.monotonic() + 2
    while cp.state['stage'] == 'runtime_stopping' and time.monotonic() < deadline:
        time.sleep(.01)
    assert cp.state['stage'] == 'runtime_stopped'
    assert cp.ledger.has_open and cp.allocation['endpoint'] == 'ep'
    assert not cp._client.stopped
    assert cp.backend_base() is None
    assert cp.stop_runtime()['code'] == 'runtime_stopped'


def test_old_health_probe_cannot_overwrite_new_runtime_state(make_control, monkeypatch):
    cp = make_control()
    cp.state.update(stage="ready", endpoint={"base": "http://127.0.0.1:9000/v1", "key": "test"})
    cp.state["link"]["fails"] = 20

    def probe(*_):
        cp.epoch += 1
        cp.state.update(stage="loading", link={"ok": None, "fails": 0})
        return 503, None, None

    monkeypatch.setattr(cp, "_http_get", probe)
    cp._link_tick({"keyless": 0, "last_status": 0.0})
    assert cp.state["stage"] == "loading"
    assert cp.state["link"] == {"ok": None, "fails": 0}


def test_command_endpoints_require_bearer_even_with_browser_cookie(make_control):
    cp = make_control()
    with TestClient(create_app(cp)) as client:
        client.get('/')
        assert client.post('/control/commands', json={'command': 'echo test'}).status_code == 401
        result = client.post('/control/commands', json={'command': 'echo test'},
                             headers={'Authorization': 'Bearer ' + cp.local_key})
        assert result.status_code == 409
        assert 'No allocation' in result.json()['error']


def test_official_sdk_tools_structured_schemas_and_status_redaction(tmp_path):
    (tmp_path / 'local-key').write_text('local-test-key')

    def http(request):
        assert request.headers['authorization'] == 'Bearer local-test-key'
        return httpx.Response(200, json={'stage': 'ready', 'local_key': 'never-tool-context', 'cli': {},
                                        'log_tail': ['potentially sensitive'], 'allocation': {'session': 'auto'}})

    server = create_mcp(ControlClient('http://127.0.0.1:3020', tmp_path, httpx.MockTransport(http)))

    async def exercise():
        tools = {tool.name: tool for tool in await server.list_tools()}
        assert {'runtime_apply', 'runtime_stop', 'allocation_release', 'bash_start', 'bash_result', 'bash_cancel'} <= tools.keys()
        assert tools['session_status'].annotations.read_only_hint is True
        assert tools['bash_start'].annotations.read_only_hint is False
        assert tools['runtime_stop'].annotations.destructive_hint is True
        assert tools['session_status'].output_schema
        result = await server.call_tool('session_status', {})
        encoded = str(result)
        assert 'never-tool-context' not in encoded and 'potentially sensitive' not in encoded
        assert 'ready' in encoded
        # Real SDK transport/handshake, rather than only invoking Python handlers.
        async with Client(server, mode='legacy') as peer:
            offered = await peer.list_tools()
            assert any(tool.name == 'bash_start' for tool in offered.tools)
            result = await peer.call_tool('session_status', {})
            assert not result.is_error
            assert result.structured_content['stage'] == 'ready'

    asyncio.run(exercise())


def test_mcp_refuses_nonlocal_control_plane(tmp_path):
    with pytest.raises(ValueError, match='loopback'):
        ControlClient('https://example.com', tmp_path)


@pytest.mark.skipif(sys.platform == 'win32', reason='Production Colab controller runs in WSL')
def test_only_one_controller_can_own_the_same_state_directory(tmp_path):
    first = ControllerLease(tmp_path)
    try:
        with pytest.raises(RuntimeError, match='active controller'):
            ControllerLease(tmp_path)
    finally:
        first.close()
    second = ControllerLease(tmp_path)
    second.close()


def test_model_metadata_uses_effective_runtime_and_does_not_invent_video(make_control):
    cp = make_control()
    cp.state['selected'] = 'l4/qwen4-35b-a3b-orca-w4a16-vllm'
    row = next(r for r in cp.recipes if r['id'] == cp.state['selected'])
    cp.job_recipe = dict(row, env=dict(row['env'], VLLM_LIMIT_MM='{"image":0,"video":0}'))
    raw = json.dumps({'data': [{'id': row['served_id'], 'max_model_len': 1048576}]}).encode()
    item = json.loads(_enrich_models_payload(raw, cp))['data'][0]
    assert item['context_length'] == 1048576
    assert 'vision' not in item['capabilities']
    cp.state['runtime_configuration'] = dict(cp.job_recipe['env'], VLLM_LIMIT_MM='{"image":1,"video":0}')
    item = json.loads(_enrich_models_payload(raw, cp))['data'][0]
    assert 'vision' in item['capabilities']
    assert 'video' not in item['capabilities']


def test_active_streams_prevent_idle_shutdown_until_last_request_ends(make_control):
    cp = make_control()
    cp.request_started()
    cp.request_started()
    assert cp.status()['active_requests'] == 2
    assert cp._idle_now(time.time() + 3600) == 0
    cp.request_finished()
    assert cp._in_use(time.time() + 3600)
    cp.request_finished()
    assert not cp._in_use(time.time() + 3600)
    assert cp.status()['active_requests'] == 0


@pytest.mark.skipif(sys.platform == 'win32', reason='VM uses Linux Bash process groups')
def test_remote_job_timeout_output_bound_and_exit_code(tmp_path):
    request = {'command': "python3 -c 'print(\"x\"*70000)'", 'cwd': str(tmp_path), 'timeout_s': 10}
    (tmp_path / 'request.json').write_text(json.dumps(request))
    subprocess.run([sys.executable, str(VM_DIR / 'command_runner.py'), str(tmp_path)], check=True, timeout=15)
    result = json.loads((tmp_path / 'result.json').read_text())
    assert result['status'] == 'succeeded' and result['exit_code'] == 0
    assert result['truncated'] and len(result['output'].encode()) <= 65536
    assert not (tmp_path / 'request.json').exists()
    (tmp_path / 'request.json').write_text(json.dumps(dict(request, command='sleep 30', timeout_s=1)))
    subprocess.run([sys.executable, str(VM_DIR / 'command_runner.py'), str(tmp_path)], check=True, timeout=8)
    assert json.loads((tmp_path / 'result.json').read_text())['status'] == 'timed_out'
