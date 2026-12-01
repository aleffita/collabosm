#!/usr/bin/env python3
"""Unit test for the feed-engine installer's package picker.

Runs the REAL selection code of scripts/strata-feed-engine.sh (the heredoc between its
markers) against the real signed feed JSON (fetched live or from a local copy), with the
verification and install steps stubbed. The point: on an A100 (sm_80) the CUDA 13 build
carries no sm_80 cubin, and its compute_120 PTX must NOT count as coverage — the picker
has to choose the cuda12 package. Usage: python3 scripts/test_feed_pick.py [feed.json].
"""
import json, re, sys, tempfile, types, unittest.mock as mock
from pathlib import Path

HERE = Path(__file__).resolve().parent
FEED_SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else None

# ---- take the installer's python body out of the shell heredoc
text = (HERE / "strata-feed-engine.sh").read_text()
body = text.split('PY"\n', 1)[0]
body = body.split('<<\'PY\'\n', 1)[1]
# drop the module docstring (it sits between the imports header and the defs): keep all code
# strip the "root = Path(sys.argv[1])" line; we pass the root another way
lines = body.splitlines()

# ---- stubs for everything that touches the network / the disk
class Pkg:
    def __init__(self, d):
        self.__dict__.update(d)
        self.archs = tuple(d["archs"])
    @property
    def label(self):
        return f"{self.version}-{self.variant}"

picked = {}
def _fake_download(*a, **k):
    picked["downloaded"] = True
feed = types.SimpleNamespace(
    url=lambda ref: ref,
    engine=[])
feedmod = types.SimpleNamespace(
    DEFAULT_FEED="https://example.invalid/strata-feed.json",
    verify_and_parse=lambda payload, signature, **k: feed,
    version_key=lambda v: tuple(int(x) for x in (v.split(".") + ["0"] * 4)[:4]))
transfer = types.SimpleNamespace(
    read_small=lambda loc, **k: b"{}", download=_fake_download, sha256_file=lambda p: "0" * 64)
signing = types.SimpleNamespace(load_trusted_keys=lambda *a, **k: {},
                                install_component_verifier=lambda *a, **k: None)
updater = types.SimpleNamespace(
    detect_hardware=lambda: {"platform": "linux-x86_64", "backend": "cuda", "runtime": None,
                             "nvidia_driver": "580.65", "cuda_archs": ["sm_80"], "gfx": [],
                             "gpu_names": [], "variant_wanted": "", "makes": ["nvidia"]},
    folder_name=lambda p: f"{p.version}-linux-x86_64-cuda-{p.variant}",
    extract=lambda *a, **k: None, UpdateError=RuntimeError)
ec = types.SimpleNamespace(MANIFEST="engine-component.json", ENV_REQUIRE_SIGNED="x",
                           ComponentProblem=Exception, read_manifest=lambda f: None,
                           verify_signature=lambda *a, **k: "verified", verify=lambda *a, **k: None,
                           register_signature_verifier=lambda *a, **k: None, _verifier=None)
fitreasons_calls = []
def fit_reasons(pkg, hw):
    fitreasons_calls.append(pkg.variant)
    return []
feedmod.engine_fit_reasons = fit_reasons

def run_picker(card, feed_json):
    """Execute the installer body with everything stubbed; return the chosen variant."""
    feed.engine = [Pkg(p) for p in feed_json["engine"]["packages"]]
    picked.clear()
    ns = {"__name__": "__main__", "sys": sys, "json": json, "os": __import__("os"),
          "shutil": __import__("shutil"), "subprocess": __import__("subprocess"),
          "tempfile": __import__("tempfile"), "Path": Path,
          "ec": ec, "feedmod": feedmod, "signing": signing, "transfer": transfer, "updater": updater}
    code = "\n".join(l for l in lines if not l.startswith("sys.path.insert")
                     and not l.startswith("from strata_control import")
                     and "raise SystemExit(0)" not in l)
    # stop before the unpack step: capture the chosen package and exit
    code = code.split("# 3. the archive")[0] + "\nraise SystemExit(0)\n"
    with mock.patch("pathlib.Path.mkdir"), mock.patch.object(Path, "exists", lambda self: True), \
         mock.patch("builtins.print"):
        sys.argv = ["installer", "/tmp/fakeroot"]
        with mock.patch.dict("os.environ", {"STRATA_ENGINE_VARIANT": "", "COLLABOSM_FAKE_CARD": str(card)}):
            try:
                exec(compile(code, "installer-body", "exec"), ns)
            except SystemExit as e:
                if e.code not in (0, None):
                    raise AssertionError(f"picker refused sm_{card}: exit {e.code}") from None
    return ns["pkg"].variant, ns.get("candidates", [])

def main():
    src = FEED_SRC.read_text() if FEED_SRC else __import__("urllib.request", fromlist=["x"]).urlopen(
        "https://github.com/Niko1221/Strata/releases/latest/download/strata-feed.json").read().decode()
    data = json.loads(src)
    variants = {p["variant"] for p in data["engine"]["packages"]
                if p["platform"] == "linux-x86_64" and p["backend"] == "cuda"}
    if not variants:
        print("SKIP: the feed has no linux cuda engine packages"); return 0
    v80, _ = run_picker(80, data)
    v86, _ = run_picker(86, data)
    v75, _ = run_picker(75, data)
    print(f"card sm_80 -> {v80}\ncard sm_86 -> {v86}\ncard sm_75 -> {v75}")
    assert v80 == "cuda12", f"A100 must take the cuda12 package (no sm_80 cubin in cuda13), got {v80}"
    assert v86 == "cuda13", f"sm_86 must take the newest build (cuda13), got {v86}"
    assert v75 == "cuda13", f"sm_75 must take cuda13 (has the sm_75 cubin), got {v75}"
    print("OK: the cubin-only coverage rule picks the right feed package per card")
    return 0

if __name__ == "__main__":
    sys.exit(main())
