"""Pinned optional Strata adapter preparation; no GPU allocation or driver changes.

Artifact installation uses the stdlib resolver. Model preparation runs with the
release's bundled Python, NumPy, GGUF reader and conversion tools. Target tensor
payloads are verified byte-for-byte; derived HC and MTP views have separate receipts.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

TARGET_SHA256 = "3f21677a16d5177a5901701cd7f86680972b84541fdc41d906e1d90dd3538811"
TARGET_BYTES = 33_102_024_960
TOOL_HASHES = {
    "tools/qwen4_split_gguf.py": "8c277e135e82f81541a8ad321ae0c899c655c551a4c372eb78177e52283b6a68",
    "tools/qwen4_mtp_rt.py": "638670ab417538ff62128df5fd8819f4b5868b57fb7434edf8030acf3a4bbb17",
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def region_digest(path: Path, offset: int, size: int) -> str:
    if offset < 0 or size < 0:
        raise ValueError("negative tensor region")
    h = hashlib.sha256()
    with path.open("rb") as stream:
        stream.seek(offset)
        while size:
            chunk = stream.read(min(size, 1 << 20))
            if not chunk:
                raise ValueError("truncated tensor payload")
            h.update(chunk)
            size -= len(chunk)
    return h.hexdigest()


def resolver():
    path = Path(os.environ.get("RUNTIME_ARTIFACT_TOOL", "/content/runtime_artifacts.py"))
    spec = importlib.util.spec_from_file_location("runtime_artifacts", path)
    if spec is None or spec.loader is None:
        raise ValueError("runtime artifact resolver is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def install(args, runtime: dict) -> None:
    tool = resolver()
    tool.check_platform(runtime, driver=args.driver, sm=args.sm)
    destination = args.root / "release"
    if not tool.installation_valid(destination, runtime):
        args.root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".release-stage-", dir=args.root) as temporary:
            stage = Path(temporary) / "release"
            stage.mkdir()
            for artifact in runtime["artifacts"]:
                archive = tool.fetch_object(artifact, args.cache, args.mirror)
                output = stage / artifact["role"]
                output.mkdir()
                with tarfile.open(archive, "r:gz") as bundle:
                    bundle.extractall(output, filter="data")
            for filename, expected in TOOL_HASHES.items():
                if digest(stage / "control" / filename) != expected:
                    raise ValueError(f"release helper differs from pinned source: {filename}")
            env = dict(os.environ, LD_LIBRARY_PATH=str(stage / "engine"))
            result = subprocess.run([str(stage / "engine/strata"), "--version"], env=env,
                                    capture_output=True, text=True, timeout=60, check=True)
            if result.stdout.strip() != "strata 0.1.77":
                raise ValueError("unexpected Strata engine version")
            receipt = {"fingerprint": tool.fingerprint(runtime), "files": {
                str(p.relative_to(stage)): digest(p) for p in sorted(stage.rglob("*")) if p.is_file()
            }, "verification": "archive-and-files-sha256; CPU --version only"}
            (stage / ".runtime-receipt.json").write_text(json.dumps(receipt) + "\n")
            previous = Path(temporary) / "previous"
            if destination.exists():
                destination.rename(previous)
            try:
                stage.rename(destination)
            except OSError:
                if previous.exists():
                    previous.rename(destination)
                raise
    for name in ("control", "engine"):
        link = args.root / name
        target = destination / name
        if link.is_symlink() and link.resolve() == target.resolve():
            continue
        if link.exists() or link.is_symlink():
            raise ValueError(f"unexpected existing runtime path: {link}")
        link.symlink_to(target, target_is_directory=True)
    print("Strata release archives and preparation tools verified", flush=True)


def import_tools(control: Path):
    sys.path[:0] = [str(control / "tools"), str(control), str(control / "third_party/strata-gguf-py")]
    import gguf
    import qwen4_split_gguf
    return gguf, qwen4_split_gguf


def verify_trunk(source: Path, trunk: Path, control: Path) -> dict:
    gguf, split = import_tools(control)
    original = gguf.GGUFReader(str(source))
    target = gguf.GGUFReader(str(trunk))
    metadata = {k: f.contents() for k, f in original.fields.items() if not k.startswith("GGUF.")}
    if metadata.get("general.architecture") != "qwen4exp" or metadata.get("qwen4exp.block_count") != 41:
        raise ValueError("target is not the expected 40+1 Qwen4 architecture")
    if target.fields["qwen4exp.block_count"].contents() != 40:
        raise ValueError("prepared trunk must have exactly 40 layers")
    ranges = split.merged_splits(metadata)
    expected = {}
    mtp = {}
    ple = None
    for tensor in original.tensors:
        if tensor.name.startswith("blk.40."):
            mtp[tensor.name] = {"type": int(tensor.tensor_type), "bytes": int(tensor.n_bytes),
                                "sha256": region_digest(source, tensor.data_offset, tensor.n_bytes)}
            continue
        if tensor.name == "per_layer_token_embd.weight":
            ple = {"type": int(tensor.tensor_type), "bytes": int(tensor.n_bytes),
                   "sha256": region_digest(source, tensor.data_offset, tensor.n_bytes)}
            continue
        if tensor.name in ranges:
            row_bytes = tensor.n_bytes // int(tensor.shape[1])
            for name, first, last in ranges[tensor.name]:
                expected[name] = (tensor, tensor.data_offset + first * row_bytes, (last - first) * row_bytes)
        else:
            expected[tensor.name] = (tensor, tensor.data_offset, tensor.n_bytes)
    actual = {t.name: t for t in target.tensors}
    if actual.keys() != expected.keys() or not ple or not mtp:
        raise ValueError("prepared target has missing, additional or misplaced tensors")
    receipts = {}
    for index, (name, (original_tensor, offset, size)) in enumerate(expected.items(), 1):
        tensor = actual[name]
        if tensor.tensor_type != original_tensor.tensor_type or tensor.n_bytes != size:
            raise ValueError(f"target tensor changed quantization or size: {name}")
        expected_hash = region_digest(source, offset, size)
        if region_digest(trunk, tensor.data_offset, size) != expected_hash:
            raise ValueError(f"target tensor payload changed: {name}")
        receipts[name] = {"source": original_tensor.name, "type": int(tensor.tensor_type),
                          "bytes": int(size), "sha256": expected_hash}
        if index % 64 == 0:
            print(f"verified {index}/{len(expected)} unchanged target tensor payloads", flush=True)
    return {"trunk_tensors": receipts, "ple_original_file": ple, "mtp_source_tensors": mtp}


def validate_canonical_view(path: Path) -> list[dict]:
    conversions = json.loads(path.read_text())["tensors"]
    for entry in conversions:
        name = entry["name"]
        if "_exps" in name or name == "per_layer_token_embd.weight":
            raise ValueError("target routed experts or PLE must never be converted")
        if not entry.get("exact") and not ("hc_" in name or name.startswith("output_hc_")):
            raise ValueError(f"unexpected rounded target canonical view: {name}")
    return conversions


def run_tool(control: Path, name: str, *arguments: str) -> None:
    subprocess.run([sys.executable, str(control / "tools" / name), *map(str, arguments)], cwd=control, check=True)


def validate_mtp_experts(source: Path, folder: Path, control: Path) -> dict:
    gguf, _ = import_tools(control)
    reader = gguf.GGUFReader(str(source))
    tensors = {t.name: t for t in reader.tensors}
    parts = [tensors[f"blk.40.ffn_{p}_exps.weight"] for p in ("gate", "up", "down")]
    counts = [int(t.shape[2]) for t in parts]
    if counts != [256, 256, 256]:
        raise ValueError("unexpected MTP expert geometry")
    at = 0
    receipts = []
    for expert in range(256):
        for tensor in parts:
            size = tensor.n_bytes // 256
            want = region_digest(source, tensor.data_offset + expert * size, size)
            if region_digest(folder / "experts.bin", at, size) != want:
                raise ValueError("MTP routed experts were requantized or reordered incorrectly")
            receipts.append({"tensor": tensor.name, "expert": expert, "sha256": want})
            at += size
    if (folder / "experts.bin").stat().st_size != at:
        raise ValueError("MTP expert output has extra bytes")
    dense_outputs = {}
    for line in (folder / "dense.txt").read_text().splitlines():
        name, kind, rows, columns, offset, size = line.split()
        dense_outputs[name] = {"kind": kind, "rows": int(rows), "columns": int(columns), "bytes": int(size),
                               "sha256": region_digest(folder / "dense.bin", int(offset), int(size))}
    return {"expert_regions": receipts, "files": {p.name: digest(p) for p in folder.iterdir() if p.is_file()},
            "dense_output_tensors": dense_outputs,
            "proposal_only_dense_conversion": "Q8_0 projections/BF16 HC; original target and source MTP unchanged"}


def write_config(args, folder: Path, draft_pack: Path | None = None) -> None:
    if args.kv_resident < 20480 or args.kv_resident > 1048576 or not 1 <= args.spec <= 7:
        raise ValueError("invalid KV resident window or speculative proposal count")
    if args.reserve_mib < 512 or not args.vision.is_file():
        raise ValueError("vision projector and at least 512 MiB workspace reserve are required")
    if not 0 <= args.host_expert_gib <= 64:
        raise ValueError("invalid host expert budget")
    argv = ["--pack", str(folder / "pack"), "--native", str(folder / "trunk40.gguf"),
            "--native-dense-gguf", str(folder / "trunk40.gguf"), "--ple-gguf", str(args.model),
            "--max-context", "1048576", "--kv", "int8", "--kv-resident", str(args.kv_resident),
            "--expert-cache", args.expert_cache, "--vram-reserve-mib", str(args.reserve_mib),
            "--expert-profile", str(folder / "expert-profile.bin"),
            "--mmap-experts", "--resident-budget-gib", str(args.host_expert_gib),
            "--ple-io", args.ple_io, "--prefill", "512", "--vision", "--deterministic", "--no-pool"]
    if args.drafting == "mtp":
        argv += ["--mtp", str(folder / "mtp"), "--spec", str(args.spec), "--spec-min-p", "0.5"]
    else:
        if draft_pack is None or not draft_pack.is_file():
            raise ValueError("verified DFlash2 pack is missing")
        argv += ["--draft", "dflash2", "--draft-model", str(draft_pack), "--draft-tap", "block-input",
                 "--draft-fallback", "none", "--spec", str(args.spec), "--draft-conf", "0.35"]
    # A uniform Qwen4-shaped cache ranking is explicit cold-start policy, not a
    # measured routing profile. No Flash-Next profile or skipped experts is used.
    root = args.root
    cfg = {"exe": str(root / "engine/strata"), "backend": "cuda", "family": "qwen4-35b-a3b", "args": argv,
           "cwd": str(root / "control"), "tokenizer": str(folder / "pack/tokenizer"),
           "model_name": args.model_id, "aliases": ["qwen4-35b-a3b-orca-33g"],
           "log": str(folder / "engine.log"), "host": "127.0.0.1", "port": args.port,
           "fit_max_tokens": False, "drafting": args.drafting,
           "lib_dirs": [str(root / "engine")],
           "vision": {"gpu": False, "mmproj": str(args.vision), "model": str(args.model),
                      "exe": str(root / "engine/strata-vision")},
           "env": {"STRATA_ROUTE_TAIL_SKIP": "0", "STRATA_PREFILL_CPU_SHARE": "0", "STRATA_HC_Q8": "0"}}
    (folder / "run.json").write_text(json.dumps(cfg, indent=2) + "\n")


def prepare(args, runtime: dict) -> None:
    control = args.root / "control"
    folder = args.root / "prepared"
    receipt_path = folder / "preparation.json"
    if args.model.stat().st_size != TARGET_BYTES:
        raise ValueError("source GGUF size differs from pinned Orca Mix-33G")
    # All original weights are verified, independent of a revision-name marker.
    print("verifying original Orca Mix-33G SHA-256", flush=True)
    if digest(args.model) != TARGET_SHA256:
        raise ValueError("source GGUF differs from pinned Orca Mix-33G")
    source = {"sha256": TARGET_SHA256, "bytes": TARGET_BYTES}
    receipt = None
    if receipt_path.is_file():
        candidate = json.loads(receipt_path.read_text())
        if (
            candidate.get("source") == source and candidate.get("tool_hashes") == TOOL_HASHES
            and all((folder / n).resolve().is_relative_to(folder.resolve())
                    and (folder / n).is_file() and digest(folder / n) == h
                    for n, h in candidate["output_files"].items())
        ):
            receipt = candidate
    if receipt is None:
        if folder.exists():
            raise ValueError("existing prepared files failed integrity checks; preserve them for explicit repair")
        with tempfile.TemporaryDirectory(prefix=".prepare-stage-", dir=args.root) as temporary:
            stage = Path(temporary)
            trunk = stage / "trunk40.gguf"
            run_tool(control, "qwen4_split_gguf.py", "--gguf", args.model, "--out", trunk)
            view = verify_trunk(args.model, trunk, control)
            pack = stage / "pack"
            run_tool(control, "iq_pack.py", "--gguf", trunk, "--out", pack, "--compat-bf16")
            canonical = validate_canonical_view(pack / "conversions.json")
            import_tools(control)
            from strata_control.qwen4_family import write_uniform_profile
            write_uniform_profile(stage / "expert-profile.bin", backend="cuda", env={})
            # Index files embed source paths; replace only the temporary trunk path
            # after all source/payload validation, keeping the same inode on rename.
            for p in pack.iterdir():
                if p.suffix in (".txt", ".json"):
                    p.write_text(p.read_text().replace(str(stage), str(folder)))
            run_tool(control, "qwen4_mtp_rt.py", "--gguf", args.model, "--out", stage / "mtp", "--experts", "native")
            mtp = validate_mtp_experts(args.model, stage / "mtp", control)
            receipt = {"source": source, "tool_hashes": TOOL_HASHES, "payload_verification": view,
                       "target_canonical_hc_view": canonical, "mtp_proposal_view": mtp,
                       "expert_cache_ranking": "uniform 40x256 cold-start ranking; not a measured profile",
                       "limitations": "Same source target quantization; HC BF16 execution view rounds values; no cross-backend bitwise equivalence claim.",
                       "output_files": {str(p.relative_to(stage)): digest(p) for p in stage.rglob("*") if p.is_file()}}
            (stage / "preparation.json").write_text(json.dumps(receipt, indent=2) + "\n")
            stage.rename(folder)
    draft_pack = None
    if args.drafting == "dflash2":
        tool = resolver()
        draft = runtime["dflash2"]
        paths = {a["filename"]: tool.fetch_object(a, args.cache, args.mirror) for a in draft["artifacts"]}
        df = args.root / "dflash2"
        df.mkdir(exist_ok=True)
        draft_pack = df / "qwen4-dflash2.q4_0.pack"
        if not draft_pack.is_file():
            run_tool(control, "dflash2_pack.py", paths["model.safetensors"], paths["config.json"], draft_pack, "--q4_0")
        if draft_pack.stat().st_size != draft["pack_bytes"] or digest(draft_pack) != draft["pack_sha256"]:
            raise ValueError("DFlash2 conversion does not match the pinned compatible pack")
    write_config(args, folder, draft_pack)
    print("Strata Qwen4 prepared: original target payloads verified; HC and proposal conversions recorded", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=["install", "prepare"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--runtime", required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--mirror", type=Path)
    p.add_argument("--driver", default="")
    p.add_argument("--sm", default="")
    p.add_argument("--model", type=Path)
    p.add_argument("--vision", type=Path)
    p.add_argument("--drafting", choices=["mtp", "dflash2"], default="mtp")
    p.add_argument("--kv-resident", type=int, default=32768)
    p.add_argument("--expert-cache", default="auto")
    p.add_argument("--reserve-mib", type=int, default=1536)
    p.add_argument("--host-expert-gib", type=float, default=8)
    p.add_argument("--ple-io", choices=["mmap", "direct", "ram"], default="mmap")
    p.add_argument("--spec", type=int, default=2)
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--model-id", default="qwen4-35b-a3b-orca-33g")
    args = p.parse_args()
    try:
        runtime = resolver().load_manifest(args.manifest)["runtimes"][args.runtime]
        if args.operation == "install":
            install(args, runtime)
        else:
            if args.model is None or args.vision is None:
                raise ValueError("model and vision paths are required")
            prepare(args, runtime)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError, tarfile.TarError) as exc:
        raise SystemExit(f"Strata Qwen4 preparation: {exc}") from exc


if __name__ == "__main__":
    main()
