import MLX
import SwiftUI
import TailCore
import UIKit

/// Owns the worker and samples device and worker stats once a second.
@MainActor
final class WorkerMonitor: ObservableObject {
    @Published var shards: [URL] = []
    @Published var selected: URL?
    @Published private(set) var running = false
    @Published private(set) var log: [String] = []
    @Published private(set) var device = DeviceStats.sample()
    @Published private(set) var worker = TailServer.Stats()
    @Published private(set) var battery: Float = -1
    @Published private(set) var charging = false
    @Published private(set) var shardSummary: String?
    @Published private(set) var maxTailLayers: Int?

    private var server: TailServer?
    private var timer: Timer?
    private var lastTokens = 0
    private var lastSample = Date()
    @Published private(set) var tokensPerSecond = 0.0

    init() {
        UIDevice.current.isBatteryMonitoringEnabled = true
        timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.sample() }
        }
        NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification, object: nil, queue: .main
        ) { [weak self] _ in
            Memory.clearCache()
            Task { @MainActor in self?.append("iOS memory warning: cleared MLX's buffer cache") }
        }
        refreshShards()
        sample()
    }

    func refreshShards() {
        shards = ((try? FileManager.default.contentsOfDirectory(at: .documentsDirectory, includingPropertiesForKeys: nil)) ?? [])
            .filter { $0.pathExtension == "safetensors" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        if selected == nil || !shards.contains(selected!) { selected = shards.first }
    }

    /// iOS stops GPU work for apps that are not in front, so stop taking work then.
    func setForeground(_ foreground: Bool) {
        server?.paused = !foreground
        if !foreground, running { append("app left the foreground: refusing new work") }
    }

    func start(named name: String? = nil) {
        if let name, let match = shards.first(where: { $0.lastPathComponent == name }) { selected = match }
        guard !running, let url = selected else { return }
        running = true
        UIApplication.shared.isIdleTimerDisabled = true
        append("loading \(url.lastPathComponent)…")
        Thread.detachNewThread { [weak self] in
            do {
                Memory.cacheLimit = 256 * 1024 * 1024
                try TailModel.checkFits(url: url)
                let model = try TailModel(url: url)
                let spec = model.spec
                let fit = availableMemory().map { model.maxTailLayers(available: $0) }
                let server = TailServer(model: model) { event in
                    let line: String
                    switch event {
                    case .listening(let port): line = "listening on port \(port)"
                    case .connected(let peer): line = "Mac connected (\(peer))"
                    case .prompt(let tokens, let chunks, let ms):
                        line = "prefilled \(tokens) tokens in \(chunks) chunks, \(Int(ms)) ms of compute"
                    case .refused(let reason): line = "refused: \(reason)"
                    case .disconnected(let reason): line = "Mac disconnected: \(reason)"
                    }
                    Task { @MainActor in self?.append(line) }
                }
                Task { @MainActor in
                    guard let self else { return }
                    self.server = server
                    self.maxTailLayers = fit
                    self.shardSummary = "\(spec.modelType), layers \(spec.tailStart)–\(spec.numLayers - 1) "
                        + "(\(model.tailLayerCount) of \(spec.numLayers)), \(formatBytes(model.weightBytes))"
                    self.append("loaded \(self.shardSummary!)")
                }
                try server.run()
            } catch {
                Task { @MainActor in
                    guard let self else { return }
                    self.append("error: \(error)")
                    self.running = false
                    self.server = nil
                    UIApplication.shared.isIdleTimerDisabled = false
                }
            }
        }
    }

    private func sample() {
        device = DeviceStats.sample()
        battery = UIDevice.current.batteryLevel
        charging = [.charging, .full].contains(UIDevice.current.batteryState)
        if let server {
            worker = server.stats
            let now = Date()
            let elapsed = now.timeIntervalSince(lastSample)
            tokensPerSecond = elapsed > 0 ? Double(worker.tokensServed - lastTokens) / elapsed : 0
            lastTokens = worker.tokensServed
            lastSample = now
        }
    }

    private func append(_ line: String) {
        let time = Date().formatted(date: .omitted, time: .standard)
        log.append("\(time)  \(line)")
        if log.count > 200 { log.removeFirst(log.count - 200) }
    }
}
