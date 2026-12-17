import ctypes
import platform
import random
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from collabosm.ozgraft_simd import load_lib


def pack_trits_plane(trits):
    """Pack 128 trits in {-1, 0, +1} into 32 bytes (2 bits/trit: 00=0, 01=+1, 10=-1)."""
    assert len(trits) == 128
    out = bytearray(32)
    for j in range(32):
        b = 0
        for t in range(4):
            val = trits[j * 4 + t]
            code = 1 if val == 1 else (2 if val == -1 else 0)
            b |= code << (2 * t)
        out[j] = b
    return bytes(out)


class TestOzgraftSimd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if platform.system() != "Linux" or platform.machine() != "x86_64":
            raise unittest.SkipTest("Native SIMD tests require Linux x86-64")
        if "avx2" not in Path("/proc/cpuinfo").read_text().split() or not shutil.which("cc"):
            raise unittest.SkipTest("Native SIMD tests require AVX2 and a C compiler")
        tmp = cls.enterClassContext(tempfile.TemporaryDirectory())
        library = Path(tmp) / "libozgraft_simd.so"
        source = Path(__file__).resolve().parents[1] / "src/collabosm/ozgraft_simd/ozgraft_simd.c"
        subprocess.run(
            ["cc", "-O3", "-mavx2", "-shared", "-fPIC", str(source), "-o", str(library), "-lm"], check=True
        )
        cls.lib = load_lib(library)

    def test_h128_roundtrip_and_avx2_exact(self):
        rng = random.Random(42)
        arr_in = (ctypes.c_int32 * 128)(*[rng.randint(-1000, 1000) for _ in range(128)])
        out_scalar = (ctypes.c_int32 * 128)()
        out_avx2 = (ctypes.c_int32 * 128)()
        roundtrip = (ctypes.c_int32 * 128)()

        self.lib.oz_h128_i32_scalar(arr_in, out_scalar)
        self.lib.oz_h128_i32_avx2(arr_in, out_avx2)

        for i in range(128):
            self.assertEqual(out_scalar[i], out_avx2[i])

        self.lib.oz_h128_i32_avx2(out_avx2, roundtrip)
        for i in range(128):
            self.assertEqual(roundtrip[i], 128 * arr_in[i])

    def _run_k_plane_check(self, k_planes, n_blocks=8):
        rng = random.Random(123 + k_planes)
        block_size = 68 if k_planes == 2 else 100
        buf = bytearray()
        for _ in range(n_blocks):
            scale = rng.uniform(0.01, 0.5)
            buf.extend(struct.pack("<f", scale))
            for _ in range(k_planes):
                trits = [rng.choice([-1, 0, 1]) for _ in range(128)]
                buf.extend(pack_trits_plane(trits))
        self.assertEqual(len(buf), n_blocks * block_size)

        c_blocks = (ctypes.c_ubyte * len(buf)).from_buffer(buf)
        x_vals = [rng.randint(-127, 127) for _ in range(n_blocks * 128)]
        c_x = (ctypes.c_int8 * len(x_vals))(*x_vals)

        ref = self.lib.oz_k3_dot_scalar(c_blocks, c_x, n_blocks, k_planes)
        vpsignb = self.lib.oz_k3_dot_vpsignb_avx2(c_blocks, c_x, n_blocks, k_planes)
        tmac = self.lib.oz_k3_dot_tmac_avx2(c_blocks, c_x, n_blocks, k_planes)

        self.assertEqual(abs(ref - vpsignb), 0.0)
        self.assertEqual(abs(ref - tmac), 0.0)

    def test_k2_and_k3_zero_error(self):
        self._run_k_plane_check(2, n_blocks=8)
        self._run_k_plane_check(3, n_blocks=8)


if __name__ == "__main__":
    unittest.main()
