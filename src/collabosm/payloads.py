"""Snapshot, compare and atomically replace small VM payload files."""

from __future__ import annotations

import hashlib
import json
import tempfile
import uuid
from pathlib import Path
from typing import Any


def sync_payloads(client: Any, session: str, sources: dict[str, Path]) -> dict[str, str]:
    if any(Path(name).name != name or '/' in name or '\\' in name for name in sources):
        raise ValueError('Payload names must be basenames')
    with tempfile.TemporaryDirectory(prefix='collabosm-payload-') as folder:
        snapshots = {}
        for name, source in sources.items():
            data = source.read_bytes().replace(b'\r\n', b'\n')
            snapshot = Path(folder) / name
            snapshot.write_bytes(data)
            snapshots[name] = (snapshot, hashlib.sha256(data).hexdigest())
        code = ("import hashlib,json,pathlib\nout={}\nfor name in " + repr(list(sources)) + ":\n"
                " p=pathlib.Path('/content',name)\n if p.is_file(): out[name]=hashlib.sha256(p.read_bytes()).hexdigest()\n"
                "print('PAYLOAD_HASHES '+json.dumps(out))")
        ok, output = client.exec_code(session, code, timeout=30)
        if not ok:
            raise RuntimeError('Remote payload hashes unavailable; retry after reconnect')
        hashes = next((json.loads(line[15:]) for line in output.splitlines() if line.startswith('PAYLOAD_HASHES ')), None)
        if hashes is None:
            raise RuntimeError('Remote payload hash response missing')
        result = {}
        for name, (snapshot, digest) in snapshots.items():
            if hashes.get(name) == digest:
                result[name] = 'reused'
                continue
            remote = f'/content/.{name}.{uuid.uuid4().hex}.part'
            rc, _ = client.run_cli(['upload', '-s', session, str(snapshot), remote], timeout=60)
            if rc:
                raise RuntimeError('Payload transfer failed: ' + name)
            code = (f"import hashlib,pathlib,os\np=pathlib.Path({remote!r})\n"
                    f"assert hashlib.sha256(p.read_bytes()).hexdigest()=={digest!r}\n"
                    f"p.chmod(0o600)\nos.replace(p,{('/content/' + name)!r})\nprint('PAYLOAD_VERIFIED')")
            ok, output = client.exec_code(session, code, timeout=30)
            if not ok or 'PAYLOAD_VERIFIED' not in output:
                raise RuntimeError('Payload integrity failed: ' + name)
            result[name] = 'updated'
        return result
