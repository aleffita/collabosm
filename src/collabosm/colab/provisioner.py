"""Provisioner: upload VM payload kit, bootstrap runtime/weights, and wait for tunnel readiness."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from collabosm import recipes as registry
from collabosm.colab.client import ColabClient
from collabosm.colab.compat import hf_token
from collabosm.config import PACKAGE_DIR, VM_DIR, default_state_dir, resolve_recipes_path
from collabosm.lifecycle import EVENT_MARK, load_allocation, save_allocation
from collabosm.redaction import redact


def session_basalt_build(selection: Path, session: str, manifest: Path) -> str | None:
    """Explicit, session-bound opt-in to one verified mirror object. No remote URLs."""
    if not selection.exists():
        return None
    from collabosm.runtime_artifacts import fingerprint, load_manifest

    choice = load_manifest(selection)
    if choice.get("session") != session or len(choice["runtimes"]) != 1:
        raise ValueError("expected one offline Basalt build for this session")
    name, runtime = next(iter(choice["runtimes"].items()))
    if (
        name != "basalt-local-" + fingerprint(runtime)
        or runtime["engine"] != "basalt-qwen4"
        or runtime["executable"] != "bin/basalt"
        or len(runtime["artifacts"]) != 1
        or runtime["artifacts"][0].get("url") is not None
    ):
        raise ValueError("invalid offline Basalt build")
    data = load_manifest(manifest)
    data["runtimes"][name] = runtime
    manifest.write_text(json.dumps(data), encoding="utf-8")
    return name


def upload_basalt_object(client, state_dir: Path, session: str, runtime: dict) -> bool:
    """Side-load one opt-in archive into a fresh VM's standard digest cache.

    The caller already matched the user's selection and build fingerprint.
    An absent host copy leaves the existing VM cache or read-only mirror alone.
    """
    from collabosm.runtime_artifacts import valid_object

    obj, = runtime["artifacts"]
    digest = obj["sha256"]
    if not re.fullmatch(r"[a-f0-9]{64}", digest) or obj["filename"] != "basalt.tar.gz":
        raise ValueError("invalid Basalt side-load object")
    relative = f"sha256/{digest}/basalt.tar.gz"
    mirror = state_dir / "artifacts"
    local = mirror / relative
    if not local.exists():
        return False
    if not local.resolve().is_relative_to(mirror.resolve()) or not valid_object(local, obj):
        raise ValueError("corrupt local Basalt object")
    remote = "/content/.cache/collabosm/artifacts/" + relative
    setup = (
        "from pathlib import Path\nimport hashlib,os\n"
        f"p=Path({remote!r})\n"
        "p.parent.mkdir(parents=True, exist_ok=True)\n"
        "def matches(f):\n"
        f" if not f.is_file() or f.is_symlink() or f.stat().st_size!={int(obj['size'])}: return False\n"
        f" with f.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()=={digest!r}\n"
    )
    ok, status = client.exec_code(
        session, setup + "print('BASALT_PRESENT' if matches(p) else 'BASALT_MISSING')", timeout=60, refresh=True
    )
    if ok and "BASALT_PRESENT" in status.splitlines():
        return False
    if not ok or "BASALT_MISSING" not in status.splitlines():
        raise RuntimeError("Basalt cache probe failed")
    tmp = remote + "." + os.urandom(8).hex() + ".part"
    rc, _ = client.run_cli(["upload", "-s", session, str(local), tmp], timeout=300)
    if rc:
        raise RuntimeError("Basalt object upload failed")
    publish = (
        f"tmp=Path({tmp!r})\n"
        "if not matches(tmp): raise ValueError('Basalt upload digest mismatch')\n"
        "os.replace(tmp,p)\nprint('BASALT_READY')"
    )
    ok, result = client.exec_code(session, setup + publish, timeout=60, refresh=True)
    if not ok or "BASALT_READY" not in result.splitlines():
        raise RuntimeError("Basalt upload verification failed")
    return True


KIT = (
    "api_server.py",
    "bootstrap.sh",
    "serve.sh",
    "strata.sh",
    "strata-orca.sh",
    "strata-release-engine.sh",
    "strata-feed-engine.sh",
    "maya.sh",
    "llamacpp.sh",
    "vllm.sh",
    "basalt_qwen4.sh",
    "status.py",
    "probe_gpu.py",
    "public_gateway.py",
)

START_BOOTSTRAP = """import os, subprocess
import fcntl, json, pathlib, time, urllib.request
profile = globals().get('COLLABOSM_PROFILE_HASH', 'legacy')
lock = open('/content/.collabosm-bootstrap.lock', 'a+')
fcntl.flock(lock, fcntl.LOCK_EX)
receipt = pathlib.Path('/content/.collabosm-bootstrap.json')
previous = json.loads(receipt.read_text()) if receipt.exists() else {}
healthy = False
try:
    with urllib.request.urlopen('http://127.0.0.1:8090/health', timeout=3) as response:
        healthy = response.status == 200
except Exception:
    pass
alive = False
try:
    pid = int(previous['pid'])
    alive = pathlib.Path(f'/proc/{pid}/stat').read_text().split()[21] == previous.get('start_ticks')
except (KeyError, OSError, ValueError):
    pass
if (healthy or alive) and previous.get('profile') == profile:
    print('BOOTSTRAPPING REUSED')
elif healthy or alive:
    print('BOOTSTRAP_CONFLICT: stop the previous runtime before changing its profile')
else:
    for p in ('/content/STATUS', '/content/endpoint.json', '/content/url.txt'):
        if os.path.exists(p):
            os.remove(p)
    os.chdir('/content')
    with open('/content/bootstrap.log', 'ab') as log:
        log.write(f'\\n--- bootstrap attempt {time.time()} ---\\n'.encode())
        log.flush()  # Publish the attempt boundary before a fast child can write.
        proc = subprocess.Popen(
            ['bash', '-lc', 'source /content/collabosm_env.sh && bash /content/bootstrap.sh && exec bash /content/serve.sh'],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    start_ticks = pathlib.Path(f'/proc/{proc.pid}/stat').read_text().split()[21]
    receipt.write_text(json.dumps({'profile': profile, 'pid': proc.pid, 'start_ticks': start_ticks}))
    print('BOOTSTRAPPING', proc.pid)
fcntl.flock(lock, fcntl.LOCK_UN)
lock.close()
"""

def _lf_copy(src: Path, work: Path) -> Path:
    data = src.read_bytes()
    out = work / src.name
    out.write_bytes(data.replace(b"\r\n", b"\n"))
    return out


def _minutes(x: float) -> str:
    return f"{int(x)}" if float(x).is_integer() else f"{x:g}"


class ColabProvisioner:
    """Orchestrates Colab VM lifecycle (up / down / fetch / sessions)."""

    def __init__(self, client: ColabClient | None = None) -> None:
        self.client = client or ColabClient()

    def up(
        self,
        *,
        recipe_id: str | None = None,
        session: str = "",
        overrides: dict[str, str] | None = None,
        recipes_path: Path | None = None,
        on_line: Callable[[str], None] | None = None,
    ) -> int:
        raw_emit = on_line or (lambda s: print(s, flush=True))
        def emit(s: str) -> None:
            raw_emit(redact(s))

        def say(msg: str) -> None:
            emit(f"[up {time.strftime('%H:%M:%S', time.gmtime())}] {msg}")

        def indented(text: str) -> None:
            for line in (text or "").splitlines() or [""]:
                emit("  " + line)

        rid = recipe_id or os.environ.get("RECIPE") or registry.DEFAULT_RECIPE
        env = dict(os.environ)
        env["RECIPE"] = rid
        env.setdefault("RUNTIME", "wheel")
        env.setdefault("PORT", "8090")

        try:
            poll_s = float(env.get("COLLABOSM_POLL_S") or 45)
        except ValueError:
            say("!! COLLABOSM_POLL_S must be a number")
            return 2

        try:
            reg = registry.load(resolve_recipes_path(recipes_path))
            row = registry.find(reg, rid)
            desc_row = next((r for r in registry.flat(reg) if r["id"] == rid), row)
        except (OSError, ValueError, KeyError) as exc:
            say(f"!! recipe {rid} cannot run: {exc}")
            return 2

        composable: dict[str, Any] = {}
        raw_env: dict[str, str] = {}
        for k, v in (overrides or {}).items():
            if registry.ENV_NAME.match(k):
                raw_env[k] = str(v)
            elif k.replace("_", "").islower():
                composable[k] = v
            else:
                say(f"!! bad override {k!r} (expected key=value or UPPER_KEY=value)")
                return 2
        for k, v in registry.normalize_overrides(desc_row, composable, inherited=env).items():
            env[k] = str(v)
        env.update(raw_env)

        if row["status"] == "placeholder" and env.get("FORCE_RECIPE") != "1":
            why = (row.get("why") or {}).get("en") or "it has no launch path yet"
            say(f"!! {rid} is a placeholder: {why}")
            return 3

        for k, v in registry.launch_env(reg, rid).items():
            env.setdefault(k, v)

        try:
            if env.get("ENGINE") == "maya":
                default_wait = 120
            elif env.get("ENGINE") == "ik-llama":
                default_wait = 110  # a 208 GiB first download + a disk-bound mmap load
            elif env.get("ENGINE") in ("vllm", "llamacpp", "basalt-qwen4"):
                default_wait = 60
            else:
                default_wait = 75 if env.get("STRATA_BUILD") == "1" else 50
            wait_min = float(env.get("WAIT_MIN") or default_wait)
        except ValueError:
            say("!! WAIT_MIN must be a number")
            return 2

        say(
            f"recipe {rid}: {env['ACCELERATOR']} shape={env['SHAPE']} (>= {env['MIN_VRAM_GIB']} GiB) · "
            f"{env['MODEL_REPO']}@{env['MODEL_REVISION'][:12]}"
        )
        if env.get("ENGINE") == "strata-orca":
            say(
                f"  Strata-Orca: {env.get('ORCA_QUANT')}, context={env.get('STRATA_CONTEXT')} "
                f"kv={env.get('STRATA_KV')} kv_resident={env.get('STRATA_KV_RESIDENT') or 'full'} "
                f"drafting={env.get('STRATA_DRAFTING')} ple={env.get('STRATA_PLE_IO')} "
                f"vision={env.get('STRATA_VISION')}"
            )
        elif env.get("ENGINE") == "vllm":
            say(
                f"  vLLM: context={env.get('VLLM_CONTEXT')} max_seqs={env.get('VLLM_MAX_NUM_SEQS')} "
                f"kv={env.get('VLLM_KV_DTYPE')} drafting={env.get('VLLM_DRAFTING')}"
            )
        elif env.get("ENGINE") == "basalt-qwen4":
            say(f"  Basalt: context={env['BASALT_CONTEXT']}, K8V5, DFlash2, Engram in RAM")
        elif env.get("ENGINE") in registry.LLAMA_ENGINES:
            say(
                f"  {env.get('ENGINE')}: {env.get('LLAMA_MODEL_FILE')}, context={env.get('LLAMA_CONTEXT')} "
                f"kv={env.get('LLAMA_KV')} drafting={env.get('LLAMA_DRAFTING')} "
                f"engine={env.get('LLAMA_ENGINE_SOURCE')}"
            )
        elif env.get("ENGINE") == "strata":
            say(
                f"  Strata: {env.get('STRATA_MODEL')}, context={env.get('STRATA_CONTEXT')} "
                f"kv={env.get('STRATA_KV')} vision={env.get('STRATA_VISION')}"
            )
        else:
            say(
                f"  cache={env.get('CACHE_SIZE') or env.get('MAYA_CONTEXT')} "
                f"cq={env.get('CACHE_QUANT') or '-'} vision={env.get('VISION') or '0'}"
            )

        if env.get("MODEL_GATE") == "hf":
            tok, where = hf_token()
            if not tok:
                say(f"!! {rid} downloads {env.get('MODEL_REPO')}, a gated Hugging Face repo, and {where}")
                say("   accept the model's terms and sign in: `hf auth login` (or export HF_TOKEN)")
                return 2

        def allocation_event(line: str) -> None:
            if line.startswith(EVENT_MARK):
                ref = json.loads(line[len(EVENT_MARK):])
                if ref.get("type") == "allocation":
                    ref["recipe"] = rid
                    if env.get("COLLABOSM_PROFILE_ID"):
                        ref["requested_profile"] = env["COLLABOSM_PROFILE_ID"]
                    save_allocation(default_state_dir(), ref)
                    emit(EVENT_MARK + json.dumps(ref))
                    return
            emit(line)

        say(f"restoring/creating the {env['ACCELERATOR']} box, shape {env['SHAPE']}")
        max_vram = 45.0 if env.get("ENGINE") == "strata" and env.get("STRATA_BUILD") == "1" else None
        rc, _res = self.client.restore_or_create(
            session,
            accelerator=env["ACCELERATOR"],
            shape=env["SHAPE"],
            min_vram_gib=float(env["MIN_VRAM_GIB"]),
            max_vram_gib=max_vram,
            on_line=allocation_event,
        )
        if rc != 0:
            say(
                f"!! allocation/preflight failed (rc={rc}); any registered VM was preserved"
            )
            return rc
        session = (_res or {}).get("session") or session
        if not session:
            say("!! no CLI session identity; refusing upload")
            return 12
        env["SESSION"] = session

        with tempfile.TemporaryDirectory(prefix="collabosm-up-") as work_str:
            work = Path(work_str)
            say("uploading the toolkit")
            common = ["bootstrap.sh", "serve.sh", "status.py", "probe_gpu.py"]
            adapters = {
                "llamacpp": ["llamacpp.sh"], "ik-llama": ["llamacpp.sh"], "vllm": ["vllm.sh"],
                "maya": ["maya.sh"], "strata": ["strata.sh"],
                "strata-orca": ["strata.sh", "strata-orca.sh", "strata-release-engine.sh", "strata-feed-engine.sh"],
                "strata-qwen4": ["llamacpp.sh", "strata_qwen4.sh", "strata_qwen4_prepare.py"],
                "basalt-qwen4": ["basalt_qwen4.sh"],
            }
            names = common + adapters.get(env.get("ENGINE", "exl3"), ["api_server.py"])
            if env.get("COLLABOSM_PUBLIC_TUNNEL") == "1":
                names.append("public_gateway.py")
                names.append("publication.py")
            kit_sources = {name: _lf_copy(VM_DIR / name, work) for name in names}
            kit_sources["runtime_artifacts.py"] = _lf_copy(PACKAGE_DIR / "runtime_artifacts.py", work)
            kit_sources["runtime-artifacts.json"] = _lf_copy(PACKAGE_DIR / "data" / "runtime-artifacts.json", work)
            build_name = None
            if env.get("ENGINE") == "basalt-qwen4":
                build_name = session_basalt_build(default_state_dir() / "use-basalt-local.json", session, kit_sources["runtime-artifacts.json"])
            if env.get("ENGINE") == "vllm":
                kit_sources["vllm-cu132-py312.lock"] = _lf_copy(PACKAGE_DIR / "data" / "vllm-cu132-py312.lock", work)
            if env.get("COLLABOSM_PUBLIC_TUNNEL") == "1":
                kit_sources["credentials.py"] = _lf_copy(PACKAGE_DIR / "credentials.py", work)
            # One remote read measures the actual bytes, including manual VM changes.
            probe = "import hashlib,json,pathlib\nnames=" + repr(list(kit_sources)) + "\nout={}\n"
            probe += "for name in names:\n p=pathlib.Path('/content')/name\n if p.is_file(): out[name]=hashlib.sha256(p.read_bytes()).hexdigest()\nprint('KIT_HASHES '+json.dumps(out))"
            ok, hashes = self.client.exec_code(session, probe, timeout=45, refresh=True)
            remote_hashes = {}
            for line in hashes.splitlines() if ok else []:
                if line.startswith("KIT_HASHES "):
                    remote_hashes = json.loads(line[len("KIT_HASHES "):])
            for name, src in kit_sources.items():
                digest = hashlib.sha256(src.read_bytes()).hexdigest()
                if remote_hashes.get(name) == digest:
                    say(f"  reused {name} (sha256 match)")
                    continue
                stage_path = f"/content/.{name}.{digest[:12]}.upload"
                rc, _ = self.client.run_cli(["upload", "-s", session, str(src), stage_path], timeout=180)
                if rc != 0:
                    say(f"  FAIL {name} (upload) - refusing to continue")
                    return 1
                verify_code = (
                    "import pathlib,hashlib,os\n"
                    f"p=pathlib.Path({stage_path!r})\n"
                    f"assert hashlib.sha256(p.read_bytes()).hexdigest()=={digest!r}, 'toolkit checksum mismatch'\n"
                    f"os.replace(p, '/content/{name}')\nprint('KIT_VERIFIED')"
                )
                ok, verified = self.client.exec_code(session, verify_code, timeout=45, refresh=True)
                if not ok or "KIT_VERIFIED" not in verified:
                    say(f"  FAIL {name} (remote digest) - refusing to continue")
                    return 1
                say(f"  ok   {name}")

            if env.get("MODEL_GATE") == "hf":
                tok, where = hf_token()
                if not tok:
                    say(f"!! Hugging Face login vanished while starting ({where})")
                    return 2
                say(f"  ok   huggingface token ({where})")
                tok_file = work / ".hf-token"
                tok_file.write_text(tok, encoding="utf-8", newline="\n")
                rc, _ = self.client.run_cli(
                    ["upload", "-s", session, str(tok_file), "/content/.hf-token"], timeout=60
                )
                with contextlib.suppress(OSError):
                    tok_file.unlink()
                if rc != 0:
                    say("!! could not upload the Hugging Face token - refusing to continue")
                    return 1

            say(f"bootstrapping (runtime={env['RUNTIME']})")
            vmenv = registry.render_vmenv(reg, rid, environ=env)
            if build_name:
                say(f"  opt-in offline runtime {build_name}")
                vmenv += f"\nexport BASALT_RUNTIME={build_name}\n"
                runtime_choice = json.loads((default_state_dir() / "use-basalt-local.json").read_text(encoding="utf-8"))
                if runtime_choice.get("session") != session or list(runtime_choice["runtimes"]) != [build_name]:
                    raise ValueError("offline runtime selection changed during bootstrap")
                from collabosm.runtime_artifacts import fingerprint
                chosen = runtime_choice["runtimes"][build_name]
                if build_name != "basalt-local-" + fingerprint(chosen):
                    raise ValueError("offline runtime fingerprint changed")
                if upload_basalt_object(self.client, default_state_dir(), session, chosen):
                    say("  loaded archive from verified local mirror")
                mode = runtime_choice.get("oz_window_mode", 0)
                if type(mode) is not int or mode not in (0, 1, 2):
                    raise ValueError("invalid speculative window mode")
                if mode:
                    vmenv += f"export OZ_WINDOW_MODE={mode}\n"
            env_file = work / "collabosm_env.sh"
            env_file.write_text(vmenv, encoding="utf-8", newline="\n")
            rc, _ = self.client.run_cli(
                ["upload", "-s", session, str(env_file), "/content/collabosm_env.sh"], timeout=120
            )
            if rc != 0:
                say("!! could not upload the launch environment - refusing to continue")
                return 1

            profile = hashlib.sha256(
                vmenv.encode() + b"".join(hashlib.sha256(src.read_bytes()).digest() for src in kit_sources.values())
            ).hexdigest()
            code = f"COLLABOSM_PROFILE_HASH={profile!r}\n" + START_BOOTSTRAP
            ok, out = self.client.exec_code(session, code, timeout=45.0, refresh=True)
            if not ok or "BOOTSTRAPPING" not in out:
                say(f"!! the bootstrap did not start on the VM - refusing to wait {_minutes(wait_min)} min ({out})")
                return 1
            emit("BOOTSTRAPPING")

        status_code = (VM_DIR / "status.py").read_text(encoding="utf-8")
        bootstrap_ok_code = (VM_DIR / "bootstrap_ok.py").read_text(encoding="utf-8")
        say(f"waiting up to {_minutes(wait_min)} min for the endpoint")
        deadline = time.time() + wait_min * 60
        while time.time() < deadline:
            time.sleep(poll_s)
            _rc, out = self.client.exec_code(session, status_code, timeout=45.0, refresh=True)
            indented(out)
            m = re.search(r"^stage: *stage=([a-z_]*)", out, re.M)
            stage = m.group(1) if m else ""
            if stage == "ready" and "health:         200" in out:
                say("READY")
                for line in out.splitlines():
                    if line.startswith(("tunnel:", "models:")):
                        emit("  " + line)
                say("Keep this allocation for subsequent calls. Budget and duration limits still apply.")
                return 0
            if stage in ("serve_failed", "serve_timeout"):
                _src, sout = self.client.exec_code(
                    session,
                    "import os\nfor p in ('/content/serve.log','/content/bootstrap.log'):\n"
                    " if os.path.exists(p):\n  print(f'=== {p} ===')\n  print(''.join(open(p).readlines()[-60:]))\n",
                    timeout=30.0,
                    refresh=True,
                )
                if sout:
                    indented(sout)
                say(f"!! serve.sh reported stage={stage} - end of /content/serve.log is above")
                return 8
            if stage == "ready_no_tunnel":
                say("!! the API is healthy on the VM but no tunnel URL was published - see /content/tunnel.log")
                return 9
            _brc, bout = self.client.exec_code(session, bootstrap_ok_code, timeout=45.0, refresh=True)
            if _brc and bout.splitlines()[:1] == ["bootstrap_failed"]:
                indented(bout.split("bootstrap_failed", 1)[1])
                say("!! bootstrap reported failure - the end of /content/bootstrap.log is above")
                return 1

        say(f"!! timed out after {_minutes(wait_min)} min")
        return 7

    def down(
        self,
        *,
        session: str = "",
        endpoint: str | None = None,
        on_line: Callable[[str], None] | None = None,
    ) -> int:
        ref = load_allocation(default_state_dir()) if not session else None
        session = session or (ref or {}).get("session") or ""
        endpoint = endpoint or (ref or {}).get("endpoint")
        return self.client.stop_session(session, endpoint, on_line=on_line)


def _cli_main(argv: list[str] | None = None) -> int:
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    ap = argparse.ArgumentParser(description="collabosm VM provisioner worker")
    sub = ap.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("up")
    up.add_argument("--recipe", default=None)
    up.add_argument("--session", default="")
    up.add_argument("--recipes-file", default=None)
    up.add_argument("--override", action="append", default=[])
    dn = sub.add_parser("down")
    dn.add_argument("--session", default="")
    dn.add_argument("--endpoint", default=None)
    a = ap.parse_args(argv)
    prov = ColabProvisioner()
    if a.cmd == "up":
        ov: dict[str, str] = {}
        for item in a.override:
            k, sep, v = str(item).partition("=")
            if not sep or not registry.ENV_NAME.match(k):
                print(f"!! bad --override {item!r}", flush=True)
                return 2
            ov[k] = v
        return prov.up(
            recipe_id=a.recipe,
            session=a.session,
            overrides=ov,
            recipes_path=Path(a.recipes_file) if a.recipes_file else None,
        )
    return prov.down(session=a.session, endpoint=a.endpoint)


if __name__ == "__main__":
    raise SystemExit(_cli_main())
