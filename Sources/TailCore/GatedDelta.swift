import Foundation
import MLX
import MLXNN

// The gated delta rule recurrence used by Qwen3.5-family linear-attention
// layers. The Metal sources are copied verbatim from mlx-lm's
// models/gated_delta.py (Copyright © 2025 Apple Inc., MIT), so the phone runs
// the same kernels, with the same reduction order, as the Mac.

/// Scalar-gate kernel specialised for Dk == 128 (mlx-lm's default prefill path).
private let packedSource = """
    constexpr int lanes_per_row = 4;
    constexpr int rows_per_simdgroup = 32 / lanes_per_row;
    constexpr int values_per_lane = Dk / lanes_per_row;
    constexpr int partials_per_lane = values_per_lane / 4;

    auto n = thread_position_in_grid.z;
    auto b_idx = n / Hv;
    auto hv_idx = n % Hv;
    auto hk_idx = hv_idx / (Hv / Hk);

    auto lane = thread_index_in_simdgroup;
    auto row_in_simdgroup = lane / lanes_per_row;
    auto lane_in_row = lane & (lanes_per_row - 1);
    auto row_group = thread_position_in_grid.y;
    auto dv_idx = row_group * rows_per_simdgroup + row_in_simdgroup;

    // q, k: [B, T, Hk, Dk]
    auto q_ = q + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
    auto k_ = k + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;

    // v, y: [B, T, Hv, Dv]
    auto v_ = v + (b_idx * T * Hv + hv_idx) * Dv;
    y += (b_idx * T * Hv + hv_idx) * Dv;

    // state_in, state_out: [B, Hv, Dv, Dk]
    auto i_state = state_in + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
    auto o_state = state_out + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;

    float state[values_per_lane];
    for (int i = 0; i < values_per_lane; ++i) {
      state[i] = static_cast<float>(i_state[i]);
    }

    // g, beta: [B, T, Hv]
    auto g_ = g + b_idx * T * Hv;
    auto beta_ = beta + b_idx * T * Hv;

    for (int t = 0; t < T; ++t) {
      float gt = static_cast<float>(g_[hv_idx]);

      // Partials mirror the generic kernel: each 4-element chain is one
      // original lane's sequential accumulation.
      float part[partials_per_lane];
      for (int pb = 0; pb < partials_per_lane; ++pb) {
        float acc = 0.0f;
        for (int i = 0; i < 4; ++i) {
          int e = pb * 4 + i;
          state[e] = state[e] * gt;
          acc += state[e] * static_cast<float>(k_[e]);
        }
        part[pb] = acc;
      }
      // Butterfly levels xor 1,2,4 stay inside this lane (commutative
      // pairwise tree); levels xor 8,16 become the row-group shuffles.
      float kv_mem =
          ((part[0] + part[1]) + (part[2] + part[3])) +
          ((part[4] + part[5]) + (part[6] + part[7]));
      kv_mem += simd_shuffle_xor(kv_mem, 1);
      kv_mem += simd_shuffle_xor(kv_mem, 2);

      auto delta =
          (static_cast<float>(v_[dv_idx]) - kv_mem) *
          static_cast<float>(beta_[hv_idx]);

      for (int pb = 0; pb < partials_per_lane; ++pb) {
        float acc = 0.0f;
        for (int i = 0; i < 4; ++i) {
          int e = pb * 4 + i;
          state[e] = state[e] + static_cast<float>(k_[e]) * delta;
          acc += state[e] * static_cast<float>(q_[e]);
        }
        part[pb] = acc;
      }
      float out =
          ((part[0] + part[1]) + (part[2] + part[3])) +
          ((part[4] + part[5]) + (part[6] + part[7]));
      out += simd_shuffle_xor(out, 1);
      out += simd_shuffle_xor(out, 2);
      if (lane_in_row == 0) {
        y[dv_idx] = static_cast<InT>(out);
      }

      q_ += Hk * Dk;
      k_ += Hk * Dk;
      v_ += Hv * Dv;
      y += Hv * Dv;
      g_ += Hv;
      beta_ += Hv;
    }

    for (int i = 0; i < values_per_lane; ++i) {
      o_state[i] = static_cast<StT>(state[i]);
    }
    """

/// The generic one-value-row-per-SIMD-group kernel (scalar gate, no mask).
private let genericSource = """
    auto n = thread_position_in_grid.z;
    auto b_idx = n / Hv;
    auto hv_idx = n % Hv;
    auto hk_idx = hv_idx / (Hv / Hk);
    constexpr int n_per_t = Dk / 32;

    // q, k: [B, T, Hk, Dk]
    auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
    auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;

    // v, y: [B, T, Hv, Dv]
    auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
    y += b_idx * T * Hv * Dv + hv_idx * Dv;

    auto dk_idx = thread_position_in_threadgroup.x;
    auto dv_idx = thread_position_in_grid.y;

    // state_in, state_out: [B, Hv, Dv, Dk]
    auto i_state = state_in + (n * Dv + dv_idx) * Dk;
    auto o_state = state_out + (n * Dv + dv_idx) * Dk;

    float state[n_per_t];
    for (int i = 0; i < n_per_t; ++i) {
      auto s_idx = n_per_t * dk_idx + i;
      state[i] = static_cast<float>(i_state[s_idx]);
    }

    // g: [B, T, Hv]
    auto g_ = g + b_idx * T * Hv;
    auto beta_ = beta + b_idx * T * Hv;

    for (int t = 0; t < T; ++t) {
      if (true) {
        float kv_mem = 0.0f;
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          state[i] = state[i] * g_[hv_idx];
          kv_mem += state[i] * k_[s_idx];
        }
        kv_mem = simd_sum(kv_mem);

        auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];

        float out = 0.0f;
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          state[i] = state[i] + k_[s_idx] * delta;
          out += state[i] * q_[s_idx];
        }
        out = simd_sum(out);
        if (thread_index_in_simdgroup == 0) {
          y[dv_idx] = static_cast<InT>(out);
        }
      } else {
        y[dv_idx] = static_cast<InT>(0);
      }
      // Increment data pointers to next time step
      q_ += Hk * Dk;
      k_ += Hk * Dk;
      v_ += Hv * Dv;
      y += Hv * Dv;
      g_ += Hv;
      beta_ += Hv;
    }
    for (int i = 0; i < n_per_t; ++i) {
      auto s_idx = n_per_t * dk_idx + i;
      o_state[s_idx] = static_cast<StT>(state[i]);
    }
    """

private let kernelInputs = ["q", "k", "v", "g", "beta", "state_in", "T"]
private let packedKernel = MLXFast.metalKernel(
    name: "gated_delta_step_packed_btree", inputNames: kernelInputs,
    outputNames: ["y", "state_out"], source: packedSource)
private let genericKernel = MLXFast.metalKernel(
    name: "gated_delta_step", inputNames: kernelInputs,
    outputNames: ["y", "state_out"], source: genericSource)

private let computeG = compile(shapeless: true) { (inputs: [MLXArray]) -> [MLXArray] in
    let (aLog, a, dtBias) = (inputs[0], inputs[1], inputs[2])
    return [exp(-exp(aLog.asType(.float32)) * softplus(a + dtBias))]
}

/// L2-normalises q and k and folds the `Dk^-0.5` readout scale into q,
/// as mlx-lm's `normalize_qk` does.
func normalizeQK(_ q: MLXArray, _ k: MLXArray, headDim: Int) -> (MLXArray, MLXArray) {
    let invScale = 1 / Double(headDim).squareRoot()
    let eps = Float(1e-6 * invScale * invScale)
    // fast.rms_norm with a unit weight equals the weightless form mlx-lm uses.
    let ones = MLXArray.ones([headDim], dtype: q.dtype)
    let qn = Float(invScale * invScale) * MLXFast.rmsNorm(q, weight: ones, eps: eps)
    let kn = Float(invScale) * MLXFast.rmsNorm(k, weight: ones, eps: eps)
    return (qn, kn)
}

/// One prompt chunk of the gated delta rule.
///
/// - Parameters: q, k `[B, T, Hk, Dk]`; v `[B, T, Hv, Dv]`; a, b `[B, T, Hv]`;
///   state `[B, Hv, Dv, Dk]` float32.
/// - Returns: y `[B, T, Hv, Dv]` and the new state.
func gatedDeltaUpdate(
    q: MLXArray, k: MLXArray, v: MLXArray, a: MLXArray, b: MLXArray,
    aLog: MLXArray, dtBias: MLXArray, state: MLXArray
) -> (MLXArray, MLXArray) {
    let beta = sigmoid(b)
    let g = computeG([aLog, a, dtBias])[0]
    let (batch, t, hk, dk) = (k.dim(0), k.dim(1), k.dim(2), k.dim(3))
    let (hv, dv) = (v.dim(2), v.dim(3))
    precondition(dk % 32 == 0, "gated delta kernel needs head_k_dim divisible by 32")

    let packed = dk == 128 && dv % 8 == 0 && g.dtype == .float32 && state.dtype == .float32
    let outputs = (packed ? packedKernel : genericKernel)(
        [q, k, v, g, beta, state, MLXArray(Int32(t))],
        template: [
            ("InT", q.dtype), ("StT", state.dtype),
            ("Dk", dk), ("Dv", dv), ("Hk", hk), ("Hv", hv),
        ],
        grid: packed ? (32, dv / 8, batch * hv) : (32, dv, batch * hv),
        threadGroup: packed ? (32, 2, 1) : (32, 4, 1),
        outputShapes: [[batch, t, hv, dv], state.shape],
        outputDTypes: [q.dtype, state.dtype])
    return (outputs[0], outputs[1])
}
