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
