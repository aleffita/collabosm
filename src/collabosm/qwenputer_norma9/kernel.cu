#include <stdint.h>

extern "C" {

/**
 * Zero-Float Gated DeltaNet RAM Step (SM89, pure int32/int64).
 *
 * State S has shape [num_heads, head_k_dim, head_v_dim].
 * For each head h:
 *   S'[h, r, c] = alpha * S[h, r, c] + beta * k[r] * (v[c] - dot(S[h, :, c], k[:]))
 *   out[h, c]   = dot(S'[h, :, c], q[:])
 *
 * When alpha=1, beta=1, and k is one-hot at row r0, S'[h, r0, :] = v[:]
 * and all other rows remain untouched.
 */
__global__ void gdn_ram_step_zero_float(
    int32_t* __restrict__ S,          // [H, K, V]
    const int32_t* __restrict__ q,    // [H, K]
    const int32_t* __restrict__ k,    // [H, K]
    const int32_t* __restrict__ v,    // [H, V]
    const int32_t alpha,              // 0 or 1
    const int32_t beta,               // 0 or 1
    int32_t* __restrict__ out,        // [H, V]
    const int32_t H,
    const int32_t K,
    const int32_t V
) {
    int h = blockIdx.x;
    int c = threadIdx.x;
    if (h >= H || c >= V) return;

    int32_t* S_h = S + (h * K * V);
    const int32_t* k_h = k + (h * K);
    const int32_t* q_h = q + (h * K);

    // 1. Compute S^T k for column c
    int64_t sk_c = 0;
    for (int r = 0; r < K; ++r) {
        sk_c += static_cast<int64_t>(S_h[r * V + c]) * static_cast<int64_t>(k_h[r]);
    }

    int64_t delta_c = static_cast<int64_t>(v[h * V + c]) - sk_c;

    // 2. Update S[h, :, c] and accumulate output q^T S'
    int64_t out_c = 0;
    for (int r = 0; r < K; ++r) {
        int64_t s_old = static_cast<int64_t>(S_h[r * V + c]);
        int64_t s_new = static_cast<int64_t>(alpha) * s_old
                      + static_cast<int64_t>(beta) * static_cast<int64_t>(k_h[r]) * delta_c;
        S_h[r * V + c] = static_cast<int32_t>(s_new);
        out_c += static_cast<int64_t>(q_h[r]) * s_new;
    }

    out[h * V + c] = static_cast<int32_t>(out_c);
}

/**
 * Zero-Float Systolic Parallel-Prefix Carry-Scan Addition (SM89, pure int32).
 *
 * Adds two multi-limb vectors A[0..N-1] and B[0..N-1] in base 2^limb_bits
 * using a Kogge-Stone parallel-prefix carry-propagate/generate scan.
 * Zero floating-point instructions.
 */
__global__ void systolic_carry_scan_int32(
    const int32_t* __restrict__ A,
    const int32_t* __restrict__ B,
    int32_t* __restrict__ C,
    const int32_t N,
    const int32_t limb_bits
) {
    int idx = threadIdx.x;
    if (idx >= N) return;

    const int32_t base_mask = (1 << limb_bits) - 1;
    int32_t sum = A[idx] + B[idx];
    int32_t g = (sum >> limb_bits) & 1;           // carry generate
    int32_t p = ((sum & base_mask) == base_mask); // carry propagate
    int32_t s_low = sum & base_mask;

    // Warp-level Kogge-Stone parallel prefix scan on (g, p)
    uint32_t mask = __activemask();
    for (int offset = 1; offset < 32; offset <<= 1) {
        int32_t g_prev = __shfl_up_sync(mask, g, offset);
        int32_t p_prev = __shfl_up_sync(mask, p, offset);
        if (idx >= offset) {
            g = g | (p & g_prev);
            p = p & p_prev;
        }
    }

    // Carry-in for lane idx is g from lane idx - 1
    int32_t carry_in = __shfl_up_sync(mask, g, 1);
    if (idx == 0) carry_in = 0;

    int32_t final_sum = s_low + carry_in;
    C[idx] = final_sum & base_mask;
}

/**
 * Zero-Float Ternary Gate {-1, 0, +1} with Mode-Switching Residual Isolation.
 *
 * Computes out[i] = mode_mask[i] * sum_j (W[i, j] * x[j]) in pure int32.
 */
__global__ void ternary_gate_forward_int32(
    const int8_t* __restrict__ W,         // [out_dim, in_dim] in {-1, 0, +1}
    const int32_t* __restrict__ x,        // [in_dim]
    const int32_t* __restrict__ mode_mask,// [out_dim] in {0, 1}
    int32_t* __restrict__ out,            // [out_dim]
    const int32_t out_dim,
    const int32_t in_dim
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= out_dim) return;

    int32_t acc = 0;
    const int8_t* w_row = W + i * in_dim;
    for (int j = 0; j < in_dim; ++j) {
        int8_t w = w_row[j];
        if (w == 1) {
            acc += x[j];
        } else if (w == -1) {
            acc -= x[j];
        }
    }
    out[i] = mode_mask[i] * acc;
}

} // extern "C"
