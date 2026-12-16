"""Explicit offline lowering for the H32 revision of Basalt's OzGRAFT dispatch."""

from hashlib import sha256
from pathlib import Path

H32_REFERENCE = "beedfbb13dc12c0ffc9a0e5de1d9052d6bd36c278d541a1d9fdefda703824f82"
SIGNATURE = """template<int K_PLANES, int STRIDE>
__device__ __forceinline__ float oz_aligned_apply(const OzAlignedW<K_PLANES, STRIDE>& w, const block_q8_1* bq8_1, int iqs) {"""
MIXED = (
    SIGNATURE
    + """
    static_assert((K_PLANES==2 && STRIDE==68) || (K_PLANES==3 && STRIDE==100));
    const block_q8_1* y = bq8_1 + iqs;
    const int raw = oz32::dot(oz32::transform(w.w_i8x4), (const signed char*)y->qs);
    return static_cast<float>(raw) * 0.176776695f * __half2float(__low2half(y->ds)) * w.scale;
}"""
)


def lower_formats(formats: str, codecs: str) -> str:
    """Refuse unpaired layouts. Caller writes only into a fresh build tree."""
    if "_H32_NP" not in codecs or "_H128_NP" in codecs or "reshape(-1, 32)" not in codecs:
        raise ValueError("expected H32 codec")
    if formats.count(SIGNATURE) != 1:
        raise ValueError("unexpected Basalt ABI")
    start = formats.index(SIGNATURE)
    end = formats.index("\n}", start) + 2
    if sha256(formats[start:end].encode()).hexdigest() != H32_REFERENCE:
        raise ValueError("unrecognized H32 implementation")
    for k, stride in ((2, 68), (3, 100)):
        if formats.count(f"oz_aligned_apply<{k}, {stride}>") != 2:
            raise ValueError("require Fmt and Split dispatch")
    dot = Path(__file__).with_name("dot.cuh").read_text().replace("#pragma once", "")
    return formats[:start] + dot + MIXED + formats[end:]
