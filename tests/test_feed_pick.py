"""Unit tests for the Strata signed feed package picker (cubin-only arch coverage)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

from collabosm.config import VM_DIR

SAMPLE_FEED = {
    "engine": {
        "packages": [
            {
                "version": "0.2.23",
                "platform": "linux-x86_64",
                "backend": "cuda",
                "variant": "cuda12",
                "min_driver": {"nvidia": "525.0"},
                "archs": ["sm_75", "sm_80", "sm_86", "sm_89", "sm_90"],
                "url": "https://example.invalid/cuda12.tar.gz",
                "sha256": "0" * 64,
            },
            {
                "version": "0.2.23",
                "platform": "linux-x86_64",
                "backend": "cuda",
                "variant": "cuda13",
                "min_driver": {"nvidia": "570.0"},
                "archs": ["sm_75", "sm_86", "sm_89", "sm_90", "sm_100", "sm_120", "compute_120"],
                "url": "https://example.invalid/cuda13.tar.gz",
                "sha256": "0" * 64,
            },
        ]
    }
}


class _Pkg:
    def __init__(self, d: dict) -> None:
        self.__dict__.update(d)
        self.archs = tuple(d["archs"])

    @property
    def label(self) -> str:
        return f"{self.version}-{self.variant}"


def _run_picker(card: int) -> str:
    text = (VM_DIR / "strata-feed-engine.sh").read_text(encoding="utf-8")
    body = text.split('PY"\n', 1)[0].split("<<'PY'\n", 1)[1]
    lines = body.splitlines()

    feed = types.SimpleNamespace(
        url=lambda ref: ref,
        engine=[_Pkg(p) for p in SAMPLE_FEED["engine"]["packages"]],
    )
    feedmod = types.SimpleNamespace(
        DEFAULT_FEED="https://example.invalid/strata-feed.json",
        verify_and_parse=lambda payload, signature, **k: feed,
        version_key=lambda v: tuple(int(x) for x in (v.split(".") + ["0"] * 4)[:4]),
        engine_fit_reasons=lambda pkg, hw: [],
    )
    transfer = types.SimpleNamespace(
        read_small=lambda loc, **k: b"{}",
        download=lambda *a, **k: None,
        sha256_file=lambda p: "0" * 64,
    )
    signing = types.SimpleNamespace(
        load_trusted_keys=lambda *a, **k: {},
        install_component_verifier=lambda *a, **k: None,
    )
    updater = types.SimpleNamespace(
        detect_hardware=lambda: {
            "platform": "linux-x86_64",
            "backend": "cuda",
            "runtime": None,
            "nvidia_driver": "580.65",
            "cuda_archs": [f"sm_{card}"],
            "gfx": [],
            "gpu_names": [],
            "variant_wanted": "",
            "makes": ["nvidia"],
        },
        folder_name=lambda p: f"{p.version}-linux-x86_64-cuda-{p.variant}",
        extract=lambda *a, **k: None,
        UpdateError=RuntimeError,
    )
    ec = types.SimpleNamespace(
        MANIFEST="engine-component.json",
        ENV_REQUIRE_SIGNED="x",
        ComponentProblem=Exception,
        read_manifest=lambda f: None,
        verify_signature=lambda *a, **k: "verified",
        verify=lambda *a, **k: None,
        register_signature_verifier=lambda *a, **k: None,
        _verifier=None,
    )

    ns = {
        "__name__": "__main__",
        "sys": sys,
        "json": json,
        "os": os,
        "shutil": shutil,
        "subprocess": subprocess,
        "tempfile": tempfile,
        "Path": Path,
        "ec": ec,
        "feedmod": feedmod,
        "signing": signing,
        "transfer": transfer,
        "updater": updater,
    }
    code = "\n".join(
        line
        for line in lines
        if not line.startswith("sys.path.insert")
        and not line.startswith("from strata_control import")
        and "raise SystemExit(0)" not in line
    )
    code = code.split("# 3. the archive")[0] + "\nraise SystemExit(0)\n"

    with (
        mock.patch("pathlib.Path.mkdir"),
        mock.patch.object(Path, "exists", lambda self: True),
        mock.patch("builtins.print"),
        mock.patch.object(sys, "argv", ["installer", "/tmp/fakeroot"]),
        # patch.dict clears/restores the real process environment. On Windows that
        # deletes inherited empty GIT_CONFIG_VALUE entries and breaks later git calls.
        mock.patch.object(os, "environ", dict(os.environ, STRATA_ENGINE_VARIANT="", COLLABOSM_FAKE_CARD=str(card))),
    ):
        try:
            exec(compile(code, "installer-body", "exec"), ns)
        except SystemExit as exc:
            if exc.code not in (0, None):
                raise AssertionError(f"picker refused sm_{card}: exit {exc.code}") from None
    return str(ns["pkg"].variant)


def test_cubin_only_feed_selection() -> None:
    assert _run_picker(80) == "cuda12"
    assert _run_picker(86) == "cuda13"
    assert _run_picker(75) == "cuda13"
