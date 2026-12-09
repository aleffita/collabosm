"""Allocation-bound remote Bash jobs. The SSH bridge cannot allocate a VM."""

from __future__ import annotations

import base64
import hashlib
import json
import threading
import uuid
from typing import Any

from collabosm.config import VM_DIR
from collabosm.redaction import redact


class VMCommands:
    def __init__(self, control: Any) -> None:
        self.control = control
        self.lock = threading.Lock()
        self.receipt = control.state_dir / 'commands.json'
        self.jobs = json.loads(self.receipt.read_text()) if self.receipt.exists() else {}

    def _identity(self, job: dict[str, Any] | None = None) -> tuple[str, str]:
        cp = self.control
        allocation = cp.allocation or {}
        session, endpoint = allocation.get('session'), allocation.get('endpoint')
        if not session or not endpoint:
            raise ValueError('No allocation: Bash cannot create or select a VM')
        if job and (job['session'], job['endpoint']) != (session, endpoint):
            raise ValueError('The command belongs to a different allocation')
        sessions, _, _ = cp._client.list_sessions(timeout=30)
        if sessions is None or not any(s.get('name') == session and s.get('endpoint') == endpoint for s in sessions):
            raise ValueError('Allocation identity could not be confirmed')
        return session, endpoint

    def start(self, command: str, cwd: str = '/content', timeout_s: int = 300) -> dict[str, Any]:
        if not command.strip() or len(command) > 32768 or not cwd.startswith('/') or '\x00' in command + cwd:
            raise ValueError('A command and absolute VM working directory are required')
        if not 1 <= timeout_s <= 3600:
            raise ValueError('timeout_s must be between 1 and 3600')
        session, endpoint = self._identity()
        cp = self.control
        cp.touch()
        source = (VM_DIR / 'command_runner.py').read_bytes()
        encoded = base64.b64encode(source).decode()
        ident = uuid.uuid4().hex
        request = json.dumps({'command': command, 'cwd': cwd, 'timeout_s': timeout_s})
        code = f'''import base64,hashlib,json,pathlib,subprocess,os
source=base64.b64decode({encoded!r})
runner=pathlib.Path('/content/command_runner.py')
if not runner.exists() or hashlib.sha256(runner.read_bytes()).hexdigest()!={hashlib.sha256(source).hexdigest()!r}:
    runner.write_bytes(source); runner.chmod(0o600)
folder=pathlib.Path('/content/.collabosm/jobs/{ident}')
folder.mkdir(parents=True,mode=0o700)
request=folder/'request.json'; request.write_text({request!r}); request.chmod(0o600)
subprocess.Popen(['python3',str(runner),str(folder)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True,close_fds=True)
print('JOB_STARTED')
'''
        ok, _ = cp._client.exec_code(session, code, timeout=30)
        if not ok:
            raise RuntimeError('Bash job start was not confirmed; do not retry blindly')
        with self.lock:
            self.jobs[ident] = {'session': session, 'endpoint': endpoint}
            self.receipt.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.receipt.with_suffix('.tmp')
            temporary.write_text(json.dumps(self.jobs))
            temporary.chmod(0o600)
            temporary.replace(self.receipt)
        cp.journal.record(cp.operation_id, 'command_started', job_id=ident, session=session,
                          command_sha256=hashlib.sha256(command.encode()).hexdigest())
        return {'id': ident, 'status': 'starting', 'session': session, 'endpoint': endpoint}

    def inspect(self, ident: str, cancel: bool = False) -> dict[str, Any]:
        with self.lock:
            job = self.jobs.get(ident)
        if not job:
            raise ValueError('Unknown command ID')
        session, _ = self._identity(job)
        cp = self.control
        cp.touch()
        code = f'''import pathlib
folder=pathlib.Path('/content/.collabosm/jobs/{ident}')
if {cancel!r}: (folder/'cancel').touch()
result=folder/'result.json'
print(result.read_text() if result.exists() else '{{"status":"starting"}}')
'''
        ok, output = cp._client.exec_code(session, code, timeout=30)
        if not ok:
            raise RuntimeError('Could not read the VM command state')
        result = json.loads(output.strip())
        # Never return the internal model credential through command telemetry.
        key = cp.api_key()
        if key and result.get('output'):
            result['output'] = result['output'].replace(key, '[REDACTED_RUNTIME_KEY]')
        if result.get('output'):
            result['output'] = redact(result['output'])
        return dict(result, id=ident, session=job['session'], endpoint=job['endpoint'])
