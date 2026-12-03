import Foundation
import MLX

/// Serves one coordinator at a time: takes hidden-state chunks, runs the tail
/// layers, streams each chunk's KV back, and hands over the linear-attention
/// state when the prompt ends. See Nearloop's App/Offload/phone_prefill.py for the Mac side.
///
/// It refuses work instead of risking the app: when the app leaves the
/// foreground, when the phone is critically hot, or when a prompt would not fit
/// in the memory iOS still allows. The Mac then prefills that prompt alone.
public final class TailServer {
    public enum Event {
        case listening(port: UInt16)
        case connected(peer: String)
        case prompt(tokens: Int, chunks: Int, computeMs: Double)
        case refused(reason: String)
        case disconnected(reason: String)
    }

    public struct Stats {
        public var state = "starting"
        public var peer: String?
        public var promptDone = 0
        public var promptTotal = 0
        public var lastChunkTokens = 0
        public var lastChunkMs = 0.0
        public var tokensServed = 0
        public var promptsServed = 0
        public var refusals = 0
        public var bytesIn = 0
        public var bytesOut = 0
        public var lastProblem: String?

        public init() {}
    }

    /// Memory to leave untouched below the limit iOS enforces on this app.
    public static let reserve = 600 * 1024 * 1024

    /// Largest number of tokens run through the layers at once.
    static let piece = 512

    private let model: TailModel
    private let port: UInt16
    private let onEvent: (Event) -> Void
    private let lock = NSLock()
    private var _stats = Stats()
    private var _paused = false

    public init(model: TailModel, port: UInt16 = defaultPort, onEvent: @escaping (Event) -> Void) {
        self.model = model
        self.port = port
        self.onEvent = onEvent
    }

    public var stats: Stats { lock.withLock { _stats } }

    /// Set while the app is not in the foreground: iOS does not let background
    /// apps use the GPU, so new work is refused until it returns.
    public var paused: Bool {
        get { lock.withLock { _paused } }
        set { lock.withLock { _paused = newValue } }
    }

    private func update(_ change: (inout Stats) -> Void) { lock.withLock { change(&_stats) } }

    /// Blocks forever, accepting coordinators one after another.
    public func run() throws {
        let listener = try Listener(port: port)
        update { $0.state = "waiting for the Mac" }
        onEvent(.listening(port: port))
        while true {
            let (connection, peer) = try listener.accept()
            update { $0.state = "connected"; $0.peer = peer }
            onEvent(.connected(peer: peer))
            do {
                try serve(connection)
            } catch {
                onEvent(.disconnected(reason: "\(error)"))
            }
            model.reset()
            Memory.clearCache()
            update { $0.state = "waiting for the Mac"; $0.peer = nil; $0.promptTotal = 0; $0.promptDone = 0 }
        }
    }

    private func serve(_ connection: Connection) throws {
        // KV goes out on its own queue so the next chunk can start computing
        // while the previous one is still on the wire. The loop below must
        // never wait for a send: if it stops reading while the Mac is still
        // streaming chunks, a relay like iproxy can stall both directions.
        let sender = DispatchQueue(label: "TailServer.send")
        let failureLock = NSLock()
        var sendFailure: Error?
        func send(_ header: [String: Any], _ payload: Data = Data()) {
            update { $0.bytesOut += payload.count }
            sender.async {
                guard failureLock.withLock({ sendFailure }) == nil else { return }
                do { try connection.send(header, payload: payload) } catch {
                    failureLock.withLock { sendFailure = error }
                }
            }
        }
        defer { sender.sync {} }

        var current: String?
        var chunks = 0
        var computeMs = 0.0

        func refuse(_ reason: String) {
            send(["type": "error", "message": reason])
            current = nil
            model.reset()
            Memory.clearCache()
            update { $0.refusals += 1; $0.lastProblem = reason; $0.state = "connected" }
            onEvent(.refused(reason: reason))
        }

        while true {
            if let failure = failureLock.withLock({ sendFailure }) { throw failure }
            let (header, payload) = try connection.receive()
            update { $0.bytesIn += payload.count }
            switch header["type"] as? String {
            case "hello":
                if let mismatch = mismatch(with: header) {
                    send(["type": "error", "message": "model mismatch: \(mismatch)"])
                    return
                }
                var ready: [String: Any] = [
                    "type": "ready", "version": protocolVersion,
                    "tail_start": model.spec.tailStart, "tail_end": model.spec.numLayers,
                    "device": "mlx-swift on \(deviceName())",
                ]
                if let available = availableMemory() {
                    ready["memory"] = [
                        "shard": model.weightBytes, "available": available, "footprint": currentFootprint(),
                        "max_tail_layers": model.maxTailLayers(available: available),
                    ]
                }
                send(ready)
            case "begin":
                model.reset()
                Memory.clearCache()
                let tokens = header["total_tokens"] as? Int ?? 0
                let prefix = header["prefix_tokens"] as? Int ?? 0
                let chunk = min(header["chunk"] as? Int ?? Self.piece, Self.piece)
                if let reason = refusal(forPrompt: prefix + tokens, chunk: chunk) {
                    refuse(reason)
                } else {
                    current = header["req"] as? String
                    chunks = 0
                    computeMs = 0
                    update { $0.state = "prefilling"; $0.promptTotal = tokens; $0.promptDone = 0 }
                    // Acknowledge now, or after the seed when there is a cached prefix.
                    if prefix == 0 { send(["type": "begun", "req": current ?? ""]) }
                }
            case "seed":
                // The Mac had the prompt's start cached: load this tail's part of it.
                guard let req = header["req"] as? String, req == current else { continue }
                do {
                    try withError {
                        let entries = header["state"] as? [[String: Any]] ?? []
                        let hasKV = header["kv"] is [String: Any]
                        var tensors = try unpackTensors(entries, from: payload, skipping: 0, extra: header["kv"])
                        let kv = hasKV ? tensors.removeFirst() : nil
                        try model.seed(kv: kv, state: tensors, offset: header["offset"] as? Int ?? 0)
                    }
                    update { $0.promptDone = model.offset }
                    send(["type": "begun", "req": req])
                } catch {
                    refuse("could not load the cached prefix: \(error)")
                }
            case "chunk":
                // After a refusal the Mac may still have chunks in flight; drop them.
                guard let req = header["req"] as? String, req == current else { continue }
                guard let shape = header["shape"] as? [Int], let offset = header["offset"] as? Int,
                    let dtypeName = header["dtype"] as? String, let dtype = DType(wireName: dtypeName)
                else { throw WireError.malformed("chunk header \(header)") }
                if let reason = refusal(forChunk: min(shape[0], Self.piece)) {
                    refuse(reason)
                    continue
                }
                guard offset == model.offset else {
                    refuse("chunk at \(offset), expected \(model.offset)")
                    continue
                }
                let wantState = header["want_state"] as? Bool ?? false
                let wantHidden = header["want_hidden"] as? Bool ?? false
                let start = Date()
                var data = Data()
                var reply: [String: Any] = [:]
                do {
                    // MLX failures (including out-of-memory) become Swift errors here
                    // instead of terminating the app.
                    try withError {
                        // Big chunks run in pieces, so the phone's temporaries stay
                        // at one piece's worth whatever chunk size the Mac picks.
                        let hidden = MLXArray(payload, shape, dtype: dtype)
                        var kvParts = [MLXArray]()
                        var hiddenParts = [MLXArray]()
                        for start in stride(from: 0, to: shape[0], by: Self.piece) {
                            let piece = hidden[start ..< min(start + Self.piece, shape[0])]
                            let out = model.prefill(piece, returnHidden: wantHidden)
                            kvParts.append(out.kv)
                            if let h = out.hidden { hiddenParts.append(h) }
                        }
                        let kv = kvParts.count == 1 ? kvParts[0] : concatenated(kvParts, axis: 3)
                        let finalHidden = hiddenParts.isEmpty
                            ? nil : (hiddenParts.count == 1 ? hiddenParts[0] : concatenated(hiddenParts, axis: 0))
                        let out = (kv: kv, hidden: finalHidden)
                        data.append(out.kv.asData(access: .copy).data)
                        reply["shape"] = out.kv.shape
                        reply["dtype"] = out.kv.dtype.wireName
                        // State at this chunk's end, for an SSD-cache boundary snapshot.
                        if wantState {
                            let state = model.linearState()
                            for array in state { data.append(array.asData(access: .copy).data) }
                            reply["state_tensors"] = state.map { ["shape": $0.shape, "dtype": $0.dtype.wireName] }
                        }
                        if let hidden = out.hidden {
                            data.append(hidden.asData(access: .copy).data)
                            reply["hidden"] = ["shape": hidden.shape, "dtype": hidden.dtype.wireName]
                        }
                    }
                } catch {
                    refuse("prefill failed on the phone: \(error)")
                    continue
                }
                let ms = Date().timeIntervalSince(start) * 1000
                chunks += 1
                computeMs += ms
                update {
                    $0.promptDone = offset + shape[0]
                    $0.lastChunkTokens = shape[0]
                    $0.lastChunkMs = ms
                    $0.tokensServed += shape[0]
                }
                reply["type"] = "kv"
                reply["req"] = req
                reply["idx"] = header["idx"] ?? 0
                reply["offset"] = offset
                reply["compute_ms"] = ms
                send(reply, data)
            case "end":
                guard let req = header["req"] as? String, req == current else { continue }
                let state = model.linearState()
                var payload = Data()
                for array in state { payload.append(array.asData(access: .copy).data) }
                let device = DeviceStats.sample()
                send(
                    [
                        "type": "state", "req": req,
                        "tensors": state.map { ["shape": $0.shape, "dtype": $0.dtype.wireName] },
                        "device": [
                            "thermal": device.thermal.label, "footprint": device.footprint,
                            "available": device.available ?? -1, "mlx_peak": device.mlxPeak,
                        ],
                    ], payload)
                onEvent(.prompt(tokens: model.offset, chunks: chunks, computeMs: computeMs))
                update { $0.promptsServed += 1; $0.state = "connected" }
                current = nil
                model.reset()
                Memory.clearCache()
            case "echo":
                send(["type": "echo"], payload)
            case let other:
                send(["type": "error", "message": "unknown message \(other ?? "nil")"])
            }
        }
    }

    /// Why a new prompt can't be taken right now, if it can't.
    private func refusal(forPrompt tokens: Int, chunk: Int) -> String? {
        if paused { return "the Tail Worker app is not in the foreground" }
        if ProcessInfo.processInfo.thermalState == .critical { return "the phone is too hot (thermal state critical)" }
        if let available = availableMemory() {
            let need = model.promptBytes(tokens: tokens, chunk: chunk)
            if need + Self.reserve > available {
                return "a \(tokens)-token prompt needs about \(formatBytes(need)) on the phone, "
                    + "but only \(formatBytes(max(0, available - Self.reserve))) is free"
            }
        }
        return nil
    }

    /// Re-checked before every chunk, since memory and temperature change mid-prompt.
    private func refusal(forChunk tokens: Int) -> String? {
        if paused { return "the Tail Worker app left the foreground" }
        if ProcessInfo.processInfo.thermalState == .critical { return "the phone is too hot (thermal state critical)" }
        if let available = availableMemory(), available < model.activationBytes(chunk: tokens) + Self.reserve / 2 {
            return "the phone is running out of memory (\(formatBytes(available)) left)"
        }
        return nil
    }

    /// Fields of the coordinator's hello that disagree with this shard, if any.
    private func mismatch(with hello: [String: Any]) -> String? {
        let spec = model.spec
        let expected: [(String, Any)] = [
            ("version", protocolVersion), ("model_type", spec.modelType),
            ("num_layers", spec.numLayers), ("hidden_size", spec.hiddenSize),
            ("num_kv_heads", spec.numKvHeads), ("head_dim", spec.headDim),
            ("fingerprint", spec.fingerprint),
        ]
        // JSON numbers arrive as NSNumber, so compare printed forms.
        let wrong = expected.filter { key, value in "\(hello[key] ?? "missing")" != "\(value)" }
        return wrong.isEmpty ? nil : wrong.map { "\($0.0) is \(hello[$0.0] ?? "missing"), shard has \($0.1)" }
            .joined(separator: "; ")
    }
}

extension TailModel {
    /// How many layers of this model the phone could hold while still taking
    /// a 32k-token prompt in 512-token chunks, given the memory left now.
    public func maxTailLayers(available: Int) -> Int {
        let perLayer = weightBytes / max(1, tailLayerCount)
        let perPrompt = promptBytes(tokens: 32768, chunk: 512) / max(1, tailLayerCount)
        let budget = weightBytes + available - TailServer.reserve - activationBytes(chunk: 512)
        return max(0, budget / max(1, perLayer + perPrompt))
    }

    /// Throws if a shard file is too big for the memory iOS allows this app.
    public static func checkFits(url: URL) throws {
        guard let available = availableMemory() else { return }
        let size = (try FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int) ?? 0
        if size + TailServer.reserve > available {
            throw TailModelError.notAShard(
                "\(url.lastPathComponent) is \(formatBytes(size)) but the app can only use "
                    + "\(formatBytes(max(0, available - TailServer.reserve))) more; export fewer --tail-layers")
        }
    }
}

/// Splits a payload into tensors described by `{shape, dtype}` entries; an
/// optional `extra` entry comes first.
private func unpackTensors(
    _ entries: [[String: Any]], from payload: Data, skipping start: Int, extra: Any?
) throws -> [MLXArray] {
    var all = entries
    if let extra = extra as? [String: Any] { all.insert(extra, at: 0) }
    var offset = start
    return try all.map { entry in
        guard let shape = entry["shape"] as? [Int], let name = entry["dtype"] as? String,
            let dtype = DType(wireName: name)
        else { throw WireError.malformed("tensor entry \(entry)") }
        let count = shape.reduce(1, *) * dtype.size
        guard offset + count <= payload.count else { throw WireError.malformed("payload too short") }
        let array = MLXArray(payload.subdata(in: offset ..< offset + count), shape, dtype: dtype)
        offset += count
        return array
    }
}

extension DType {
    /// Names used on the wire, as in Nearloop's phone_prefill.py.
    init?(wireName: String) {
        switch wireName {
        case "bfloat16": self = .bfloat16
        case "float16": self = .float16
        case "float32": self = .float32
        default: return nil
        }
    }

    var wireName: String {
        switch self {
        case .bfloat16: "bfloat16"
        case .float16: "float16"
        default: "float32"
        }
    }
}

private func deviceName() -> String {
    #if os(iOS)
        let key = "hw.machine"
    #else
        let key = "hw.model"
    #endif
    var size = 0
    sysctlbyname(key, nil, &size, nil, 0)
    var name = [CChar](repeating: 0, count: size)
    sysctlbyname(key, &name, &size, nil, 0)
    return String(cString: name)
}
