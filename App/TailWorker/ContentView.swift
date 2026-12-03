import SwiftUI
import TailCore

/// Live view of the worker: what it is doing, and what it is doing to the phone.
/// Shards are copied into the app's Documents (Finder > iPhone > Files, or
/// `xcrun devicectl device copy to`). The app has to stay in front while it
/// serves, so the screen is kept on.
struct ContentView: View {
    @StateObject private var monitor = WorkerMonitor()
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        NavigationStack {
            List {
                workerSection
                memorySection
                deviceSection
                shardSection
                Section("Log") {
                    ForEach(Array(monitor.log.enumerated().reversed()), id: \.offset) { _, line in
                        Text(line).font(.caption.monospaced())
                    }
                }
            }
            .navigationTitle("Tail Worker")
            .refreshable { monitor.refreshShards() }
            .onAppear(perform: autostartIfRequested)
            .onChange(of: scenePhase) { _, phase in monitor.setForeground(phase == .active) }
        }
    }

    // MARK: - Sections

    private var workerSection: some View {
        let w = monitor.worker
        return Section("Worker") {
            LabeledContent("Status", value: monitor.running ? w.state : "stopped")
            if w.state == "prefilling", w.promptTotal > 0 {
                ProgressView(value: Double(w.promptDone), total: Double(w.promptTotal)) {
                    Text("\(w.promptDone) of \(w.promptTotal) prompt tokens")
                        .font(.caption)
                }
            }
            if w.lastChunkTokens > 0 {
                LabeledContent(
                    "Last chunk",
                    value: "\(w.lastChunkTokens) tokens in \(Int(w.lastChunkMs)) ms "
                        + "(\(Int(Double(w.lastChunkTokens) / max(w.lastChunkMs, 1) * 1000)) tok/s)")
            }
            LabeledContent("Right now", value: "\(Int(monitor.tokensPerSecond)) tok/s")
            LabeledContent("Served", value: "\(w.promptsServed) prompts, \(w.tokensServed) tokens")
            LabeledContent("Link", value: "\(formatBytes(w.bytesIn)) in, \(formatBytes(w.bytesOut)) out")
            if w.refusals > 0 || w.lastProblem != nil {
                LabeledContent("Refused", value: "\(w.refusals)")
                if let problem = w.lastProblem {
                    Text(problem).font(.caption).foregroundStyle(.orange)
                }
            }
        }
    }

    private var memorySection: some View {
        let d = monitor.device
        return Section {
            if let limit = d.limit {
                Gauge(value: Double(d.footprint), in: 0 ... Double(limit)) {
                    Text("App memory")
                } currentValueLabel: {
                    Text("\(formatBytes(d.footprint)) of \(formatBytes(limit))")
                }
                .tint(memoryTint(used: d.footprint, limit: limit))
                LabeledContent("Free before iOS stops the app", value: formatBytes(d.available ?? 0))
            }
            LabeledContent("MLX in use", value: formatBytes(d.mlxActive))
            LabeledContent("MLX cache", value: formatBytes(d.mlxCache))
            LabeledContent("MLX peak", value: formatBytes(d.mlxPeak))
            LabeledContent("Phone RAM", value: formatBytes(d.physicalMemory))
        } header: {
            Text("Memory")
        } footer: {
            if let layers = monitor.maxTailLayers {
                Text("With this model, the phone can hold about \(layers) layers and still take a 32k-token prompt.")
            }
        }
    }

    private var deviceSection: some View {
        let d = monitor.device
        return Section("Device") {
            LabeledContent("CPU (this app)", value: String(format: "%.0f%%", d.cpuPercent))
            LabeledContent("Thermal") {
                HStack(spacing: 6) {
                    Circle().fill(thermalColor(d.thermal)).frame(width: 10, height: 10)
                    Text(d.thermal.label)
                }
            }
            LabeledContent(
                "Battery",
                value: monitor.battery < 0
                    ? "unknown"
                    : "\(Int(monitor.battery * 100))%\(monitor.charging ? ", charging" : "")")
            if d.lowPowerMode {
                Text("Low Power Mode is on: the GPU runs slower.").font(.caption).foregroundStyle(.orange)
            }
        }
    }

    private var shardSection: some View {
        Section {
            if monitor.shards.isEmpty {
                Text("No model layers yet. Start iPhone Offload in Nearloop on your Mac and it copies them here.")
                    .font(.footnote).foregroundStyle(.secondary)
            }
            ForEach(monitor.shards, id: \.self) { url in
                Button {
                    monitor.selected = url
                } label: {
                    HStack {
                        Text(url.lastPathComponent)
                        Spacer()
                        if url == monitor.selected { Image(systemName: "checkmark") }
                    }
                }
                .disabled(monitor.running)
            }
            if let summary = monitor.shardSummary {
                Text(summary).font(.caption).foregroundStyle(.secondary)
            }
            Button(monitor.running ? "Serving on port \(defaultPort)" : "Start worker") { monitor.start() }
                .disabled(monitor.running || monitor.selected == nil)
        } header: {
            Text("Shard")
        } footer: {
            Text("USB: on the Mac use the iPhone's USB network address or `iproxy \(defaultPort):\(defaultPort)`, then --worker. Keep this app in front: the worker refuses work while it is in the background, and the Mac prefills alone.")
        }
    }

    // MARK: - Helpers

    /// `devicectl device process launch … --autostart [shard.safetensors]`
    /// starts serving without a tap on the phone.
    private func autostartIfRequested() {
        let arguments = ProcessInfo.processInfo.arguments
        guard let flag = arguments.firstIndex(of: "--autostart") else { return }
        monitor.start(named: flag + 1 < arguments.count ? arguments[flag + 1] : nil)
    }

    private func memoryTint(used: Int, limit: Int) -> Color {
        let share = Double(used) / Double(max(limit, 1))
        return share > 0.85 ? .red : share > 0.7 ? .orange : .green
    }

    private func thermalColor(_ state: ProcessInfo.ThermalState) -> Color {
        switch state {
        case .nominal: .green
        case .fair: .yellow
        case .serious: .orange
        case .critical: .red
        @unknown default: .gray
        }
    }
}
