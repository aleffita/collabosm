"""Read bounded numeric evidence from the supported on-disk Basalt artifact."""
import hashlib
import json
import struct
import sys
from pathlib import Path

PACK = Path("/content/models/qwen4-orca-33g-basalt/Qwen4-35B-A3B-Orca-Mix33G-vision-DFlash2.basalt")


def inspect_pack(path, name, row, count):
    if not path.is_file() or path.resolve() != path:
        raise ValueError("Expected Basalt artifact unavailable")
    total = path.stat().st_size
    with path.open("rb") as f:
        header = f.read(4096)
        if struct.unpack_from("<8sIIQ", header) != (b"BASALTMF", 2, 14, total):
            raise ValueError("Unsupported container")
        sections = {}
        for i in range(14):
            key, start, length = struct.unpack_from("<64sQQ", header, 64 + i * 128)
            if start + length > total:
                raise ValueError("Invalid section")
            sections[key.split(bytes(1))[0].decode()] = (start, length)
        pos, size = sections["meta"]
        if size > 32 << 20:
            raise ValueError("Metadata too large")
        f.seek(pos)
        tensors = json.loads(f.read(size))["tensors"]
        if name not in tensors:
            # A miss in this index says nothing about the other container sections.
            parts = name.split(".", 2)
            candidates = []
            if len(parts) == 3 and parts[0] == "blk" and parts[1].isdigit():
                candidates = [n for n in tensors if n.startswith("blk.") and n.endswith("." + parts[2])]
            return dict(source="disk artifact, meta.tensors only", name=name, tensors=len(tensors),
                        status="absent_from_index", same_suffix=candidates[:12],
                        interpretation="Unknown in other sections. No conclusion about conversion loss.")
        t = tensors[name]
        result = dict(source="disk artifact, not device memory", pack_bytes=total,
                      tensors=len(tensors), name=name, dtype=t["type"], shape=t["shape"],
                      tensor_bytes=t["bytes"])
        if row is None:
            return result
        if (name != "token_embd.weight" or t["type"] != "IQ4_NL" or
                t["shape"] != [2048, 248320] or not 0 <= row < 248320 or not 1 <= count <= 32):
            raise ValueError("Unsupported row or sample width")
        start, size = sections["gguf"]
        offset = t["offset"]
        if offset < 0 or t["bytes"] != 248320 * 1152 or offset + t["bytes"] > size:
            raise ValueError("Invalid tensor range")
        f.seek(start + offset + 1152 * row)
        raw = f.read(1152)
        if len(raw) != 1152:
            raise ValueError("Incomplete row")
        indices = [(b >> shift) & 15 for shift in (0, 4) for b in raw[2:18]]
        return dict(result, row=row, packed_sha256=hashlib.sha256(raw).hexdigest(),
                    block0_gain_fp16_le=raw[:2].hex(), block0_indices=indices[:count])


if __name__ == "__main__":
    print(json.dumps(inspect_pack(PACK, **json.loads(sys.argv[1]))))
