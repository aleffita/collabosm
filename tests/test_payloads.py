import hashlib
import json

import pytest

from collabosm.payloads import sync_payloads
from collabosm.redaction import redact


class PayloadClient:
    def __init__(self, hashes, valid=True):
        self.hashes, self.valid, self.uploads = hashes, valid, []

    def exec_code(self, session, code, timeout):
        if 'PAYLOAD_HASHES' in code:
            return True, 'PAYLOAD_HASHES ' + json.dumps(self.hashes)
        return self.valid, 'PAYLOAD_VERIFIED' if self.valid else 'digest mismatch'

    def run_cli(self, argv, timeout):
        from pathlib import Path
        self.uploads.append((argv[-1], Path(argv[-2]).read_bytes()))
        return 0, ''


def test_payload_reuse_requires_actual_digest_and_updates_only_changed_bytes(tmp_path):
    first, second = tmp_path / 'a.py', tmp_path / 'b.py'
    first.write_bytes(b'unchanged\n')
    second.write_bytes(b'changed\r\n')
    client = PayloadClient({'a.py': hashlib.sha256(first.read_bytes()).hexdigest(), 'b.py': 'stale'})
    result = sync_payloads(client, 'auto', {'a.py': first, 'b.py': second})
    assert result == {'a.py': 'reused', 'b.py': 'updated'}
    assert len(client.uploads) == 1 and client.uploads[0][1] == b'changed\n'
    assert client.uploads[0][0].startswith('/content/.b.py.') and client.uploads[0][0].endswith('.part')


def test_payload_rejects_corrupted_transfer_and_path_escape(tmp_path):
    source = tmp_path / 'a.py'
    source.write_text('safe')
    with pytest.raises(RuntimeError, match='integrity'):
        sync_payloads(PayloadClient({}, valid=False), 'auto', {'a.py': source})
    with pytest.raises(ValueError, match='basenames'):
        sync_payloads(PayloadClient({}), 'auto', {'../a.py': source})


def test_runtime_log_redacts_credentials_without_hiding_model_pins():
    text = "api_key=['sk-collabosm-12345678901234567890'] token=hf_012345678901234567890 repo@a0139e2daef2"
    clean = redact(text)
    assert 'sk-collabosm' not in clean and 'hf_0123' not in clean
    assert 'repo@a0139e2daef2' in clean
