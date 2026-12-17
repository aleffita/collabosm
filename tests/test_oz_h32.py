from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest
from scripts.cache_basalt_build import package

from collabosm.oz_h32 import lower_formats
from collabosm.oz_h32.schedule import Extent, Prefetch, b4_rank, phase
from collabosm.runtime_artifacts import install_basalt, installation_valid


def test_phases():
    assert phase(1, 2, 4, 6) == 4
    for p, q, delta in product(range(1, 9), range(1, 9), range(-10, 11)):
        expected = next((i for i in range(7, 7 + p * q) if i % p == 0 and (i + delta) % q == 0), None)
        assert phase(7, delta, p, q) == expected


def test_prefetch_lifetime():
    pre = Prefetch(2, 1)
    key = Extent("A", "k3", 7, 3, 2)
    lease = pre.offer(key, 1, 2, 3, 4, 6)
    assert lease.start == 6
    other = pre.offer(replace(key, expert=4), 6, 0, 3)
    assert other.start == 6
    assert pre.offer(key, 100, 0, 1) is None
    assert pre.demand(key) is None
    with pytest.raises(ValueError):
        pre.last_reader_done(lease)
    pre.completed(lease)
    assert pre.demand(key) == lease
    for wrong in (replace(key, pack="B"), replace(key, layout="k2"), replace(key, epoch=3)):
        assert pre.demand(wrong) is None
    assert pre.offer(key, 100, 0, 1) is None
    pre.last_reader_done(lease)
    assert pre.offer(key, 1, 2, 3, 4, 6) != lease
    with pytest.raises(ValueError):
        pre.completed(lease)


def test_b4_rank():
    for v in product(range(-3, 4), repeat=4):
        numerators = [12 * x + sum(v) for x in v]
        assert b4_rank(v) == sorted(range(4), key=lambda i: -numerators[i])


def test_lowering():
    src = (Path(__file__).parent / "fixtures/oz_h32/formats.cuh").read_text()
    codec = "_H32_NP reshape(-1, 32)"
    mixed = lower_formats(src, codec)
    assert "oz32::dot" in mixed and "w.scale" in mixed
    for bad in (src.replace("fmaf", "bogus"), src.replace("oz_aligned_apply<2", "dead<2"), mixed):
        with pytest.raises(ValueError):
            lower_formats(bad, codec)
    with pytest.raises(ValueError):
        lower_formats(src, "_H128_NP")


def test_verified_offline_build(tmp_path):
    stage = tmp_path / "stage"
    (stage / "bin").mkdir(parents=True)
    names = ["bin/basalt", "run-basalt.sh", "requirements.txt"]
    for name in names:
        (stage / name).write_bytes(name.encode())
    build = dict(
        files=names,
        source_commit="a" * 40,
        patchset_sha256="b" * 64,
        toolchain_sha256="c" * 64,
        cuda="13.0",
        cuda_archs=["89"],
        driver_min="580.82.07",
        glibc_min="2.39",
    )
    mirror = tmp_path / "mirror"
    key, rt = package(stage, mirror, build)
    assert package(stage, mirror, build) == (key, rt)
    import json

    from collabosm.colab.provisioner import session_basalt_build

    manifest = tmp_path / "runtime-artifacts.json"
    manifest.write_text(json.dumps(dict(schema_version=1, runtimes={})))
    choice = tmp_path / "use-basalt-local.json"
    assert session_basalt_build(choice, "session", manifest) is None
    choice.write_text(json.dumps(dict(schema_version=1, runtimes={key: rt}, session="session")))
    with pytest.raises(ValueError):
        session_basalt_build(choice, "another", manifest)
    assert session_basalt_build(choice, "session", manifest) == key
    assert json.loads(manifest.read_text())["runtimes"][key] == rt
    choice.write_text(json.dumps(dict(schema_version=1, runtimes={"other": rt}, session="session")))
    with pytest.raises(ValueError):
        session_basalt_build(choice, "session", manifest)

    assert package(stage, mirror, dict(build, patchset_sha256="d" * 64))[0] != key
    for i in range(2):
        dest = tmp_path / f"vm{i}"
        cache = tmp_path / f"cache{i}"
        install_basalt(rt, dest, cache, mirror)
        assert installation_valid(dest, rt)
        assert "unqualified" in (dest / ".runtime-receipt.json").read_text()
        (dest / "bin/basalt").write_bytes(b"bad")
        assert not installation_valid(dest, rt)
        install_basalt(rt, dest, cache)
        assert installation_valid(dest, rt)
    with pytest.raises(ValueError):
        package(stage, mirror, dict(build, files=[*names, "../outside"]))
    next(mirror.rglob("*.tar.gz")).write_bytes(b"bad")
    with pytest.raises(ValueError, match="mirror-only"):
        install_basalt(rt, tmp_path / "vm3", tmp_path / "cache3", mirror)


@pytest.mark.parametrize("latest", [True, False])
def test_fit_dma(latest):
    key = Extent("A", "K3", 39, 71, 7)
    for p, q, delta in product(range(1, 6), range(1, 6), range(-3, 4)):
        pre = Prefetch(2, 4)
        pre.offer(key, 3, 0, 9)
        assert pre.offer(key, 3, 0, 9) is None
        pre.offer(replace(key, expert=72), 2, 0, 5)
        pre.offer(replace(key, expert=73), 16, 0, 9)
        pre.offer(replace(key, expert=74), 15, 0, 13)
        starts = [
            i
            for i in range(2, 29)
            if i - delta >= 2
            and not (i - delta) % p
            and not i % q
            and any(all(x.start >= i + 3 or x.end <= i for x in ring) for ring in pre.rings)
        ]
        lease = pre.offer(replace(key, epoch=8), 2, delta, 3, p, q, deadline=31, latest=latest)
        if not starts:
            assert lease is None
        else:
            assert lease.start == (max if latest else min)(starts)
            assert pre.rings[pre.lane(lease)][-1] == lease


def test_integer_route_certificate():
    import random

    from collabosm.oz_h32.router import stable_routes

    assert stable_routes([[100, 2], [100, 1]], [0, 0], [-1000, 0], [1000, 8], 1) == (0,)
    assert stable_routes([[100, 2], [100, 1]], [0, 0], [-1000, 0], [1000, 8], 1, [1, 1]) is None
    rng = random.Random(1404)
    for _ in range(250):
        w = [[rng.randrange(-3, 4) for _ in range(3)] for _ in range(5)]
        b = [rng.randrange(-5, 6) for _ in range(5)]
        low = [rng.randrange(-3, 1) for _ in range(3)]
        high = [rng.randrange(3) for _ in range(3)]
        k = rng.randrange(1, 5)
        observed = set()
        for x in product(*(range(floor, h + 1) for floor, h in zip(low, high, strict=True))):
            scores = [
                bias + sum(a * c for a, c in zip(row, x, strict=True)) for bias, row in zip(b, w, strict=True)
            ]
            observed.add(tuple(sorted(sorted(range(5), key=lambda i: (-scores[i], i))[:k])))
        assert stable_routes(w, b, low, high, k) == (observed.pop() if len(observed) == 1 else None)


def test_two_continuation_optimum():
    from collabosm.oz_h32.schedule import two_continuations

    pages = range(4)
    subsets = [{i for i in pages if mask & (1 << i)} for mask in range(16)]
    for a, b, pre, aa, bb in product(subsets, subsets, [set(), {0, 2}], range(5), range(5)):
        result = two_continuations(a, b, pre, aa, bb)
        seen = pre | set(result)
        assert not set(result) & pre
        assert len(a - seen) <= aa and len(b - seen) <= bb
        assert len(result) == min(
            len(v) for v in subsets if len(a - pre - v) <= aa and len(b - pre - v) <= bb
        )


def test_session_side_load(tmp_path):
    import contextlib
    import hashlib
    import io
    import shutil

    from collabosm.colab.provisioner import upload_basalt_object

    digest = hashlib.sha256(b"validated").hexdigest()
    runtime = {"artifacts": [dict(sha256=digest, filename="basalt.tar.gz", size=9)]}
    prefix = "/content/.cache/collabosm/artifacts"
    remote = tmp_path / "fresh"
    dest = remote / "sha256" / digest / "basalt.tar.gz"
    local = tmp_path / "artifacts" / "sha256" / digest / "basalt.tar.gz"

    class Client:
        writes = 0
        corrupt = False

        def exec_code(self, session, code, **kwargs):
            assert session == "owned"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exec(code.replace(prefix, remote.as_posix()), {})
            return True, output.getvalue()

        def run_cli(self, argv, **kwargs):
            assert argv[:4] == ["upload", "-s", "owned", str(local)]
            part = Path(argv[4].replace(prefix, remote.as_posix()))
            if self.corrupt:
                part.write_bytes(b"reject_me")
            else:
                shutil.copyfile(local, part)
            self.writes += 1
            return 0, ""

    client = Client()
    assert not upload_basalt_object(client, tmp_path, "owned", runtime)
    local.parent.mkdir(parents=True)
    local.write_bytes(b"validated")
    assert upload_basalt_object(client, tmp_path, "owned", runtime)
    assert not upload_basalt_object(client, tmp_path, "owned", runtime)
    assert client.writes == 1
    dest.write_bytes(b"corrupted")
    client.corrupt = True
    with pytest.raises(ValueError, match="upload digest"):
        upload_basalt_object(client, tmp_path, "owned", runtime)
    assert dest.read_bytes() == b"corrupted"
    client.corrupt = False
    assert upload_basalt_object(client, tmp_path, "owned", runtime)
    assert dest.read_bytes() == b"validated"
    local.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="corrupt local"):
        upload_basalt_object(client, tmp_path, "owned", runtime)


def test_window_cpp(tmp_path):
    import shutil
    import subprocess

    if not shutil.which("g++"):
        pytest.skip("g++ not installed")
    source = tmp_path / "windows.cpp"
    source.write_text("""
#include <cassert>
#include "windows.hpp"
int main(){
 for(int t=1;t<=16;++t)for(int left=1;left<=32;++left)
 for(int n=0;n<=16;++n)for(int k=0;k<=n*3;++k)
 for(int o=k;o<=k+n+1;++o){
   int full=std::min(t,left);
   int result=oz::window(t,left,false,n,o,k);
   assert(1<=result && result<=full);
   assert(oz::window(t,left,true,n,o,k)==full);
   if(n<3 || (n&7)==7 || o-k<n) assert(result==full);
   else assert(result==std::min(full,2+(k+n-1)/n));
 }
}
""")
    exe = tmp_path / "windows"
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        ["g++", "-O2", "-std=c++17", "-I", str(root / "src/collabosm/oz_h32"), str(source), "-o", str(exe)],
        check=True,
    )
    subprocess.run([str(exe)], check=True)


def test_geometry_cli_requires_the_sample_site():
    from scripts.build_oz_geometry import convert

    public_sample = """static void write_probe() {
auto path="/tmp/oz-rotated.bin";
oz_sample::capture<<<1,256,0,(cudaStream_t) stream>>>(q,pools,ids,steps,(int)cap,attn);
}"""
    path = convert(public_sample)
    assert "OZ_CLI_GEOMETRY" in path
    assert path.index("oz_sample::capture") < path.index("oz_sample::fold::stage")
    with pytest.raises(ValueError):
        convert(path)
    with pytest.raises(ValueError):
        convert(public_sample.replace("write_probe", "wrong"))


@pytest.mark.parametrize("seed", [None, 0, 61416])
def test_burst_pins_thinking_only_when_requested(monkeypatch, seed):
    import hashlib
    import io
    import json

    from scripts import bench_basalt_slots

    def stream(req, timeout):
        request = json.loads(req.data)
        assert request["temperature"] == 0 and request["max_tokens"] == 2
        if seed is None:
            assert "seed" not in request and "thinking_temperature" not in request
        else:
            assert request["seed"] == seed and request["thinking_temperature"] == 0
        return io.BytesIO(
            b'data: {"choices":[{"delta":{"reasoning_content":"a"}}]}\n'
            b'data: {"choices":[{"delta":{"content":"b"}}]}\n'
            b'data: {"choices":[],"usage":{"completion_tokens":2}}\n'
            b"data: [DONE]\n"
        )

    from itertools import count
    from types import SimpleNamespace

    # No socket I/O. Both fake completions can fit inside one Windows clock tick.
    ticks = count()
    monkeypatch.setattr(bench_basalt_slots, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(bench_basalt_slots.urllib.request, "urlopen", stream)
    result = bench_basalt_slots.burst(10, 2, 2, "dummy", seed=seed)
    assert result.get("seed") == seed
    assert len(result["requests"]) == 2
    for r in result["requests"]:
        assert r["sha256"] == hashlib.sha256(b"ab").hexdigest()
        assert r["tokens"] == 2


def test_policy_receipt_recomputes_pairs_and_rejects_counter_drift():
    import json

    from scripts.check_oz_policy_receipt import DEFAULT, verify

    def load():
        return json.loads(DEFAULT.read_text(encoding="utf-8"))

    data = load()
    results = verify(data)
    assert results[0]["a"]["tokens"] == results[0]["b"]["tokens"] == 3968
    assert results[1]["text_differences"] == 35
    data["vm"]["a"][0]["requests"][0]["lane"] = 1
    with pytest.raises(ValueError, match="lane"):
        verify(data)
    data = load()
    data["vm"]["b"][0]["windows"]["mode"] = 1
    with pytest.raises(ValueError, match="mode"):
        verify(data)
    data = load()
    data["vm96_seed"]["a"].pop()
    with pytest.raises(ValueError, match="incomplete burst sequence"):
        verify(data)
