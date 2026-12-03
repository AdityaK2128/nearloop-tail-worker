import Foundation
import MLX
import MLXNN

/// The JSON spec Nearloop's App/Offload/export_tail.py stores in the shard's "getfaster" metadata.
public struct TailSpec: Decodable {
    struct LayerKind: Decodable {
        /// "attention", "gated_attention" or "linear".
        let mixer: String
        /// "dense" or "moe".
        let mlp: String
    }

    struct Rope: Decodable {
        let dims: Int
        let traditional: Bool
        let base: Float?
        let scale: Float
    }

    struct Attention: Decodable {
        let numHeads: Int
        let numKvHeads: Int
        let headDim: Int
        let scale: Float
        let rope: Rope
    }

    struct Linear: Decodable {
        let numVHeads: Int
        let numKHeads: Int
        let headKDim: Int
        let headVDim: Int
        let convKernel: Int
        let normEps: Float
    }

    struct MoE: Decodable {
        let numExperts: Int
        let topK: Int
        let normTopkProb: Bool
    }

    struct Quantization: Decodable {
        let bits: Int
        let groupSize: Int
        let mode: String
    }

    public static let format = "getfaster-tail/2"

    public let format: String
    public let modelType: String
    public let numLayers: Int
    public let tailStart: Int
    public let hiddenSize: Int
    public let numKvHeads: Int
    public let headDim: Int
    public let fingerprint: String
    let rmsNormEps: Float
    let layers: [LayerKind]
    let attention: Attention?
    let linear: Linear?
    let moe: MoE?
    let quantized: [String: Quantization]
}

public enum TailModelError: Error, CustomStringConvertible {
    case notAShard(String)
    case missingWeight(String)
    case unsupported(String)

    public var description: String {
        switch self {
        case .notAShard(let why): "not a tail shard: \(why)"
        case .missingWeight(let name): "shard is missing \(name)"
        case .unsupported(let what): "unsupported layer: \(what)"
        }
    }
}

/// A linear layer computed with the same op mlx.nn uses on the Mac, so the
/// phone's caches match a Mac-only run.
struct Linear {
    let weight: MLXArray
    let scales: MLXArray?
    let biases: MLXArray?
    let bias: MLXArray?
    let quantization: TailSpec.Quantization?

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        if let scales, let quantization {
            let y = quantizedMM(
                x, weight, scales: scales, biases: biases, transpose: true,
                groupSize: quantization.groupSize, bits: quantization.bits,
                mode: QuantizationMode(rawValue: quantization.mode) ?? .affine)
            return bias.map { y + $0 } ?? y
        }
        if let bias { return addMM(bias, x, weight.T) }
        return matmul(x, weight.T)
    }
}

/// One expert projection of a mixture-of-experts block (mlx-lm's SwitchLinear).
struct SwitchLinear {
    let weight: MLXArray
    let scales: MLXArray?
    let biases: MLXArray?
    let quantization: TailSpec.Quantization?

    func callAsFunction(_ x: MLXArray, _ indices: MLXArray, sorted: Bool) -> MLXArray {
        if let scales, let quantization {
            return gatherQuantizedMM(
                x, weight, scales: scales, biases: biases, rhsIndices: indices, transpose: true,
                groupSize: quantization.groupSize, bits: quantization.bits,
                mode: QuantizationMode(rawValue: quantization.mode) ?? .affine,
                sortedIndices: sorted)
        }
        return gatherMM(x, weight.swappedAxes(-1, -2), rhsIndices: indices, sortedIndices: sorted)
    }
}

struct MLP {
    let gate, up, down: Linear

    func callAsFunction(_ x: MLXArray) -> MLXArray { down(swiglu(gate(x), up(x))) }
}

struct MoEBlock {
    let router: Linear
    let gate, up, down: SwitchLinear
    let shared: MLP
    let sharedGate: Linear
    let topK: Int
    let normalize: Bool

    /// mlx-lm's Qwen3NextSparseMoeBlock with SwitchGLU, op for op.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let gates = softmax(router(x), axis: -1, precise: true)
        let experts = gates.dim(-1)
        let indices = argPartition(gates, kth: -topK, axis: -1)[.ellipsis, (experts - topK)...]
        var scores = takeAlong(gates, indices, axis: -1)
        if normalize { scores = scores / scores.sum(axis: -1, keepDims: true) }

        var h = x.expandedDimensions(axes: [-2, -3])
        var routed = indices
        var inverse: MLXArray?
        // Sorting tokens by expert keeps each expert's rows together (SwitchGLU).
        let sorted = indices.size >= 64
        if sorted {
            let flat = indices.flattened()
            let order = argSort(flat, axis: -1)
            inverse = argSort(order, axis: -1)
            h = h.flattened(start: 0, end: -3).take(order.floorDivide(topK), axis: 0)
            routed = flat.take(order, axis: 0)
        }
        var y = down(swiglu(gate(h, routed, sorted: sorted), up(h, routed, sorted: sorted)),
                     routed, sorted: sorted)
        if let inverse {
            y = y.take(inverse, axis: 0)
            y = y.reshaped(indices.shape + Array(y.shape.dropFirst()))
        }
        y = (y.squeezed(axis: -2) * scores.expandedDimensions(axis: -1)).sum(axis: -2)
        return y + sigmoid(sharedGate(x)) * shared(x)
    }
}

struct AttentionMixer {
    let q, k, v, o: Linear
    let qNorm, kNorm: MLXArray?
    /// Qwen3.5 gated attention: q_proj also yields a sigmoid gate on the output.
    let gated: Bool
}

struct LinearMixer {
    let inProjQKV, inProjZ, inProjB, inProjA, outProj: Linear
    let conv: MLXArray
    let dtBias, aLog, norm: MLXArray
}

enum Mixer {
    case attention(AttentionMixer)
    case linear(LinearMixer)
}

enum Feedforward {
    case dense(MLP)
    case moe(MoEBlock)

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        switch self {
        case .dense(let mlp): mlp(x)
        case .moe(let block): block(x)
        }
    }
}

struct DecoderLayer {
    let inputNorm: MLXArray
    let postAttentionNorm: MLXArray
    let mixer: Mixer
    let feedforward: Feedforward
}

private let swiglu = compile(shapeless: true) { (gate: MLXArray, x: MLXArray) in silu(gate) * x }

/// The last `numLayers - tailStart` decoder layers of a model, with their caches.
public final class TailModel {
    public let spec: TailSpec
    private let layers: [DecoderLayer]
    private let ropeFreqs: MLXArray?
    // Attention layers: K and V grow by one entry per token.
    private var keys: [MLXArray?]
    private var values: [MLXArray?]
    // Linear-attention layers: fixed-size conv window and recurrent state.
    private var convState: [MLXArray?]
    private var recurrentState: [MLXArray?]
    /// Tokens of the current prompt already processed.
    public private(set) var offset = 0
    /// Bytes of weights held in memory.
    public let weightBytes: Int

    public init(url: URL) throws {
        let (arrays, metadata) = try loadArraysAndMetadata(url: url)
        guard let json = metadata["getfaster"] else {
            throw TailModelError.notAShard("no getfaster metadata (Nearloop cuts shards when you start iPhone Offload)")
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let spec = try decoder.decode(TailSpec.self, from: Data(json.utf8))
        guard spec.format == TailSpec.format else {
            throw TailModelError.notAShard(
                "format \(spec.format), expected \(TailSpec.format); update Nearloop or this app so they match")
        }

        func weight(_ name: String) throws -> MLXArray {
            guard let array = arrays[name] else { throw TailModelError.missingWeight(name) }
            return array
        }
        func linear(_ path: String) throws -> Linear {
            Linear(
                weight: try weight("\(path).weight"), scales: arrays["\(path).scales"],
                biases: arrays["\(path).biases"], bias: arrays["\(path).bias"],
                quantization: spec.quantized[path])
        }
        func switchLinear(_ path: String) throws -> SwitchLinear {
            SwitchLinear(
                weight: try weight("\(path).weight"), scales: arrays["\(path).scales"],
                biases: arrays["\(path).biases"], quantization: spec.quantized[path])
        }
        func mlp(_ path: String) throws -> MLP {
            MLP(gate: try linear("\(path).gate_proj"), up: try linear("\(path).up_proj"),
                down: try linear("\(path).down_proj"))
        }

        self.layers = try zip(spec.tailStart ..< spec.numLayers, spec.layers).map { i, kind in
            let p = "layers.\(i)"
            let mixer: Mixer
            switch kind.mixer {
            case "attention", "gated_attention":
                guard spec.attention != nil else { throw TailModelError.unsupported("attention without spec") }
                mixer = .attention(AttentionMixer(
                    q: try linear("\(p).self_attn.q_proj"), k: try linear("\(p).self_attn.k_proj"),
                    v: try linear("\(p).self_attn.v_proj"), o: try linear("\(p).self_attn.o_proj"),
                    qNorm: arrays["\(p).self_attn.q_norm.weight"],
                    kNorm: arrays["\(p).self_attn.k_norm.weight"],
                    gated: kind.mixer == "gated_attention"))
            case "linear":
                guard spec.linear != nil else { throw TailModelError.unsupported("linear without spec") }
                mixer = .linear(LinearMixer(
                    inProjQKV: try linear("\(p).linear_attn.in_proj_qkv"),
                    inProjZ: try linear("\(p).linear_attn.in_proj_z"),
                    inProjB: try linear("\(p).linear_attn.in_proj_b"),
                    inProjA: try linear("\(p).linear_attn.in_proj_a"),
                    outProj: try linear("\(p).linear_attn.out_proj"),
                    conv: try weight("\(p).linear_attn.conv1d.weight"),
                    dtBias: try weight("\(p).linear_attn.dt_bias"),
                    aLog: try weight("\(p).linear_attn.A_log"),
                    norm: try weight("\(p).linear_attn.norm.weight")))
            default:
                throw TailModelError.unsupported("mixer \(kind.mixer)")
            }
            let feedforward: Feedforward
            switch kind.mlp {
            case "dense":
                feedforward = .dense(try mlp("\(p).mlp"))
            case "moe":
                guard let moe = spec.moe else { throw TailModelError.unsupported("moe without spec") }
                feedforward = .moe(MoEBlock(
                    router: try linear("\(p).mlp.gate"),
                    gate: try switchLinear("\(p).mlp.switch_mlp.gate_proj"),
                    up: try switchLinear("\(p).mlp.switch_mlp.up_proj"),
                    down: try switchLinear("\(p).mlp.switch_mlp.down_proj"),
                    shared: try mlp("\(p).mlp.shared_expert"),
                    sharedGate: try linear("\(p).mlp.shared_expert_gate"),
                    topK: moe.topK, normalize: moe.normTopkProb))
            default:
                throw TailModelError.unsupported("mlp \(kind.mlp)")
            }
            return DecoderLayer(
                inputNorm: try weight("\(p).input_layernorm.weight"),
                postAttentionNorm: try weight("\(p).post_attention_layernorm.weight"),
                mixer: mixer, feedforward: feedforward)
        }
        self.spec = spec
        self.ropeFreqs = arrays["rope.freqs"]
        self.weightBytes = arrays.values.reduce(0) { $0 + $1.nbytes }
        self.keys = Array(repeating: nil, count: layers.count)
        self.values = Array(repeating: nil, count: layers.count)
        self.convState = Array(repeating: nil, count: layers.count)
        self.recurrentState = Array(repeating: nil, count: layers.count)
        eval(Array(arrays.values))
    }

    public var tailLayerCount: Int { layers.count }

    public func reset() {
        keys = Array(repeating: nil, count: layers.count)
        values = Array(repeating: nil, count: layers.count)
        convState = Array(repeating: nil, count: layers.count)
        recurrentState = Array(repeating: nil, count: layers.count)
        offset = 0
    }

    // MARK: - Memory planning

    private var attentionLayers: Int { spec.layers.filter { $0.mixer != "linear" }.count }
    private var linearLayers: Int { spec.layers.count - attentionLayers }

    /// Bytes of KV each prompt token adds (bfloat16 K and V for every attention layer).
    public var kvBytesPerToken: Int { attentionLayers * 2 * spec.numKvHeads * spec.headDim * 2 }

    /// Bytes of fixed per-prompt state: float32 recurrent state plus the conv window.
    public var linearStateBytes: Int {
        guard let l = spec.linear else { return 0 }
        let convDim = 2 * l.numKHeads * l.headKDim + l.numVHeads * l.headVDim
        return linearLayers * (l.numVHeads * l.headVDim * l.headKDim * 4 + (l.convKernel - 1) * convDim * 2)
    }

    /// A slightly generous estimate of the temporaries one chunk needs. Layers
    /// are evaluated one at a time, so this is one layer's worth. Measured on
    /// a Mac: about 0.23 GB per 512-token chunk for both Qwen3.8-27B and
    /// Qwen3.6-35B-A3B; this formula gives about 0.25 GB and 0.24 GB.
    public func activationBytes(chunk: Int) -> Int {
        let widest = max(spec.hiddenSize * 4, (spec.linear.map { 2 * $0.numKHeads * $0.headKDim + $0.numVHeads * $0.headVDim } ?? 0))
        let routed = (spec.moe?.topK ?? 0) * spec.hiddenSize * 16
        let perToken = (spec.hiddenSize * 16 + widest * 8) * 2 + routed
        // State passes through the kernel twice (in and out) for one layer at a time.
        let state = spec.linear.map { $0.numVHeads * $0.headVDim * $0.headKDim * 4 * 2 } ?? 0
        return chunk * perToken + state
    }

    /// Memory a whole prompt will need on top of the weights.
    public func promptBytes(tokens: Int, chunk: Int) -> Int {
        // Growing K/V by concatenation briefly holds the old and new copy of one layer.
        let kv = tokens * kvBytesPerToken
        let concatPeak = attentionLayers > 0 ? kv / attentionLayers : 0
        return kv + concatPeak + linearStateBytes + activationBytes(chunk: chunk)
    }

    // MARK: - Prefill

    /// Runs one prompt chunk through the tail layers.
    ///
    /// - Parameters:
    ///   - hidden: `[T, hidden_size]` hidden states entering layer `tailStart`.
    ///   - returnHidden: also run the last layer's output and return the final
    ///     hidden states (the Mac folds them into an MTP head); otherwise the
    ///     last layer only fills its cache.
    /// - Returns: the chunk's K and V for every attention layer,
    ///   `[attention_layers, 2, kv_heads, T, head_dim]`, and the final hidden
    ///   states `[T, hidden_size]` when asked for.
    public func prefill(_ hidden: MLXArray, returnHidden: Bool = false) -> (kv: MLXArray, hidden: MLXArray?) {
        let t = hidden.dim(0)
        let mask: MLXFast.ScaledDotProductAttentionMaskMode = t > 1 ? .causal : .none
        let eps = spec.rmsNormEps
        var h = hidden.expandedDimensions(axis: 0)
        var chunkKV = [MLXArray]()

        for (i, layer) in layers.enumerated() {
            // Unless the Mac wants the final hidden states, nothing reads the
            // last layer's output during prefill (the Mac recomputes the final
            // token itself), so it only fills its cache.
            let needOutput = returnHidden || i < layers.count - 1
            let x = MLXFast.rmsNorm(h, weight: layer.inputNorm, eps: eps)
            let mixed: MLXArray?
            switch layer.mixer {
            case .attention(let attention):
                mixed = attend(attention, x, layer: i, mask: mask, kv: &chunkKV, needOutput: needOutput)
            case .linear(let linear):
                mixed = recur(linear, x, layer: i, needOutput: needOutput)
            }
            guard let mixed else { break }
            h = h + mixed
            h = h + layer.feedforward(MLXFast.rmsNorm(h, weight: layer.postAttentionNorm, eps: eps))
            // Evaluating per layer caps temporaries at one layer's worth; one
            // graph over the whole tail would keep every layer's alive at once.
            eval(h)
        }

        let kv = chunkKV.isEmpty
            ? MLXArray.zeros([0, 2, spec.numKvHeads, t, spec.headDim], dtype: hidden.dtype)
            : stacked(chunkKV)
        eval([kv] + keys.compactMap { $0 } + values.compactMap { $0 }
             + convState.compactMap { $0 } + recurrentState.compactMap { $0 })
        offset += t
        return (kv, returnHidden ? h[0] : nil)
    }

    /// Loads the tail layers' caches for an already-processed prefix, so a
    /// prompt whose start the Mac had cached can continue here.
    ///
    /// - Parameters:
    ///   - kv: `[attention_layers, 2, kv_heads, P, head_dim]`, or nil without attention layers.
    ///   - state: `[conv_state, recurrent_state]` per linear-attention layer, in layer order.
    ///   - offset: P, the number of prefix tokens.
    public func seed(kv: MLXArray?, state: [MLXArray], offset: Int) throws {
        reset()
        var attention = 0
        var linear = 0
        for (i, kind) in spec.layers.enumerated() {
            if kind.mixer == "linear" {
                guard 2 * linear + 1 < state.count else {
                    throw TailModelError.notAShard("seed has too few state tensors")
                }
                convState[i] = state[2 * linear]
                recurrentState[i] = state[2 * linear + 1]
                linear += 1
            } else {
                guard let kv, attention < kv.dim(0) else {
                    throw TailModelError.notAShard("seed has too few KV layers")
                }
                keys[i] = kv[attention, 0].expandedDimensions(axis: 0)
                values[i] = kv[attention, 1].expandedDimensions(axis: 0)
                attention += 1
            }
        }
        eval(keys.compactMap { $0 } + values.compactMap { $0 }
             + convState.compactMap { $0 } + recurrentState.compactMap { $0 })
        self.offset = offset
    }

    /// The `[conv_state, recurrent_state]` of every linear-attention layer, in layer order.
    public func linearState() -> [MLXArray] {
        var state = [MLXArray]()
        for case let (conv?, recurrent?) in zip(convState, recurrentState) {
            state += [conv, recurrent]
        }
        return state
    }

    private func attend(
        _ a: AttentionMixer, _ x: MLXArray, layer i: Int,
        mask: MLXFast.ScaledDotProductAttentionMaskMode, kv chunkKV: inout [MLXArray], needOutput: Bool
    ) -> MLXArray? {
        let attention = spec.attention!
        let t = x.dim(1)
        let eps = spec.rmsNormEps
        var k = a.k(x).reshaped(1, t, attention.numKvHeads, attention.headDim)
        if let kNorm = a.kNorm { k = MLXFast.rmsNorm(k, weight: kNorm, eps: eps) }
        k = rope(k.transposed(0, 2, 1, 3))
        let v = a.v(x).reshaped(1, t, attention.numKvHeads, attention.headDim).transposed(0, 2, 1, 3)
        keys[i] = keys[i].map { concatenated([$0, k], axis: 2) } ?? k
        values[i] = values[i].map { concatenated([$0, v], axis: 2) } ?? v
        chunkKV.append(stacked([k[0], v[0]]))
        guard needOutput else { return nil }

        var q: MLXArray
        var gate: MLXArray?
        if a.gated {
            let parts = a.q(x).reshaped(1, t, attention.numHeads, -1).split(parts: 2, axis: -1)
            q = parts[0]
            gate = parts[1].reshaped(1, t, -1)
        } else {
            q = a.q(x).reshaped(1, t, attention.numHeads, attention.headDim)
        }
        if let qNorm = a.qNorm { q = MLXFast.rmsNorm(q, weight: qNorm, eps: eps) }
        q = rope(q.transposed(0, 2, 1, 3))
        var out = MLXFast.scaledDotProductAttention(
            queries: q, keys: keys[i]!, values: values[i]!, scale: attention.scale, mask: mask)
            .transposed(0, 2, 1, 3).reshaped(1, t, -1)
        if let gate { out = out * sigmoid(gate) }
        return a.o(out)
    }

    /// Gated DeltaNet, following mlx-lm's qwen3_5.GatedDeltaNet.
    private func recur(_ l: LinearMixer, _ x: MLXArray, layer i: Int, needOutput: Bool) -> MLXArray? {
        let config = spec.linear!
        let t = x.dim(1)
        let keyDim = config.numKHeads * config.headKDim
        let convDim = 2 * keyDim + config.numVHeads * config.headVDim
        let keep = config.convKernel - 1

        let qkv = l.inProjQKV(x)
        let previous = convState[i] ?? MLXArray.zeros([1, keep, convDim], dtype: x.dtype)
        let convInput = concatenated([previous, qkv], axis: 1)
        let total = convInput.dim(1)
        convState[i] = contiguous(convInput[0..., (total - keep) ..< total, 0...])
        let convOut = silu(conv1d(convInput, l.conv, groups: convDim))

        let parts = convOut.split(indices: [keyDim, 2 * keyDim], axis: -1)
        var q = parts[0].reshaped(1, t, config.numKHeads, config.headKDim)
        var k = parts[1].reshaped(1, t, config.numKHeads, config.headKDim)
        let v = parts[2].reshaped(1, t, config.numVHeads, config.headVDim)
        (q, k) = normalizeQK(q, k, headDim: config.headKDim)

        let state = recurrentState[i]
            ?? MLXArray.zeros([1, config.numVHeads, config.headVDim, config.headKDim], dtype: .float32)
        let (y, newState) = gatedDeltaUpdate(
            q: q, k: k, v: v, a: l.inProjA(x), b: l.inProjB(x),
            aLog: l.aLog, dtBias: l.dtBias, state: state)
        recurrentState[i] = newState
        guard needOutput else { return nil }

        // RMSNormGated with mlx-lm's precise_swiglu: computed in float32.
        let z = l.inProjZ(x).reshaped(1, t, config.numVHeads, config.headVDim)
        let normed = MLXFast.rmsNorm(y, weight: l.norm, eps: config.normEps)
        let gatedOut = (silu(z.asType(.float32)) * normed.asType(.float32)).asType(y.dtype)
        return l.outProj(gatedOut.reshaped(1, t, -1))
    }

    private func rope(_ x: MLXArray) -> MLXArray {
        let r = spec.attention!.rope
        return MLXFast.RoPE(
            x, dimensions: r.dims, traditional: r.traditional,
            base: r.base, scale: r.scale, offset: offset, freqs: ropeFreqs)
    }
}
