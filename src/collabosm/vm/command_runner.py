"""Bounded Bash job supervisor. Runs inside the existing VM, independent of its model."""

import json
import os
import selectors
import signal
import subprocess
import sys
import time
from pathlib import Path


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value))
    temporary.chmod(0o600)
    os.replace(temporary, path)


def run(folder):
    request = json.loads((folder / 'request.json').read_text())
    (folder / 'request.json').unlink()
    result = {'id': folder.name, 'status': 'running', 'started_at': time.time(), 'output': '',
              'truncated': False, 'exit_code': None}
    try:
        process = subprocess.Popen(['bash', '-lc', request['command']], cwd=request['cwd'],
                                   stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        result.update(pid=process.pid, start_ticks=Path(f'/proc/{process.pid}/stat').read_text().split()[21])
        write(folder / 'result.json', result)
        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ)
        deadline = time.monotonic() + request['timeout_s']
        output = b''
        last_write = 0
        while selector.get_map():
            if time.monotonic() > deadline or (folder / 'cancel').exists():
                result['status'] = 'cancelled' if (folder / 'cancel').exists() else 'timed_out'
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                # Descendants may retain pipes; finish after a bounded drain.
                deadline = float('inf')
                drain_until = time.monotonic() + 2
            for key, _ in selector.select(timeout=0.2):
                chunk = os.read(key.fileobj.fileno(), 8192)
                if not chunk:
                    selector.unregister(key.fileobj)
                else:
                    output += chunk
                    if len(output) > 65536:
                        output = output[-65536:]
                        result['truncated'] = True
            result['output'] = output.decode(errors='replace')
            if time.monotonic() - last_write > 1:
                write(folder / 'result.json', result)
                last_write = time.monotonic()
            if result['status'] != 'running' and time.monotonic() >= drain_until:
                break
        selector.close()
        result['exit_code'] = process.wait(timeout=3)
        if result['status'] == 'running':
            result['status'] = 'succeeded' if process.returncode == 0 else 'failed'
    except Exception as exc:
        result.update(status='failed', error=str(exc))
    result['ended_at'] = time.time()
    write(folder / 'result.json', result)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
