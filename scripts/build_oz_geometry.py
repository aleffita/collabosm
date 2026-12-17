"""Build the graph-local incidence side operation on top of the 06fd7ec sample CLI.

The original qsa_decode_attn translation unit must already have the sample patch.
The build tree lives only on the experiment VM. Refuse a changed fold source.
"""

import hashlib
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIN = "06fd7ec4c433a9f60340a9c4ed7046c27b28e1ca"
BODY = "bf436d70cb5377ac0e9bd8651b3e47bd1623fdebf82dd397f45b320466532dac"


def convert(text):
    if "oz_geometry.cuh" in text or "OZ_CLI_GEOMETRY" in text:
        raise ValueError("already instrumented")

    def sub(a, b):
        nonlocal text
        if text.count(a) != 1:
            raise ValueError("unexpected sample ABI")
        text = text.replace(a, b)

    sub(
        "static void write_probe() {",
        '#include "oz_geometry.cuh"\nstatic void write_probe() {\n    if (std::getenv("OZ_CLI_GEOMETRY")) fold::report();',
    )
    sub(
        '"/tmp/oz-rotated.bin"',
        'std::getenv("OZ_CLI_GEOMETRY")?"/tmp/oz-geometry-checked.bin":"/tmp/oz-rotated.bin"',
    )
    sub(
        "(int)cap,attn);",
        '(int)cap,attn);\n        if (hook==0 && std::getenv("OZ_CLI_GEOMETRY")) oz_sample::fold::stage((cudaStream_t) stream);',
    )
    return "#include <vector>\n" + text


def main():
    source = Path("/content/oz-source")
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip() != PIN:
        raise ValueError("wrong Basalt")
    kernels = source / "src/models/qwen4exp/kernels"
    path = kernels / "qsa_decode_attn.cu"
    original = path.read_text()
    candidate = convert(original)
    body = (ROOT / "src/collabosm/oz_chain/transport.cu").read_text()
    check = body[body.index("template<class R> void right_replay") : body.index("// Direct physical replay")]
    if (
        hashlib.sha256(check.encode()).hexdigest()
        != "1b2f86217ff139a81ac0b906a8499bfc3b3a3c59d7e48af5392030aa3cc3b333"
    ):
        raise ValueError("wrong independent oracle")
    body = body[body.index("using U = uint32_t;") : body.index("// A separate row owner")]
    if hashlib.sha256(body.encode()).hexdigest() != BODY:
        raise ValueError("wrong fold implementation")
    # Reuse the complete original advance kernel and both arithmetic rings.
    (kernels / "oz_transport_body.cuh").write_text(body + check)
    shutil.copyfile(ROOT / "src/collabosm/oz_h32/geometry.cuh", kernels / "oz_geometry.cuh")
    path.write_text(candidate)
    try:
        subprocess.run(
            ["nice", "-n", "12", "cmake", "--build", "/content/oz-build", "--target", "basalt", "-j2"],
            check=True,
        )
        shutil.copy(source / "bin/basalt", "/content/oz-geometry")
    finally:
        path.write_text(original)


if __name__ == "__main__":
    main()
