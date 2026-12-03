import Foundation
import MLX

#if canImport(Darwin)
    import Darwin
#endif
#if os(iOS)
    import os
#endif

/// A snapshot of what the worker is doing to the device.
public struct DeviceStats {
    /// Memory iOS charges to this app (what jetsam compares against its limit).
    public let footprint: Int
    /// Memory the app can still allocate before iOS terminates it. nil on macOS.
    public let available: Int?
    public let physicalMemory: Int
    public let mlxActive: Int
    public let mlxCache: Int
    public let mlxPeak: Int
    /// CPU time of all the app's threads, in percent of one core.
    public let cpuPercent: Double
    public let thermal: ProcessInfo.ThermalState
    public let lowPowerMode: Bool

    public static func sample() -> DeviceStats {
        DeviceStats(
            footprint: currentFootprint(), available: availableMemory(),
            physicalMemory: Int(ProcessInfo.processInfo.physicalMemory),
            mlxActive: Memory.activeMemory, mlxCache: Memory.cacheMemory, mlxPeak: Memory.peakMemory,
            cpuPercent: currentCPUPercent(), thermal: ProcessInfo.processInfo.thermalState,
            lowPowerMode: ProcessInfo.processInfo.isLowPowerModeEnabled)
    }

    /// Footprint plus what is still available: where iOS draws the line for this app.
    public var limit: Int? { available.map { $0 + footprint } }
}

/// Bytes the app may still allocate before iOS would terminate it, or nil
/// where there is no such limit (macOS).
public func availableMemory() -> Int? {
    #if os(iOS)
        return Int(os_proc_available_memory())
    #else
        return nil
    #endif
}

public func currentFootprint() -> Int {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    let result = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    return result == KERN_SUCCESS ? Int(info.phys_footprint) : 0
}

private func currentCPUPercent() -> Double {
    var threads: thread_act_array_t?
    var count = mach_msg_type_number_t(0)
    guard task_threads(mach_task_self_, &threads, &count) == KERN_SUCCESS, let threads else { return 0 }
    defer {
        vm_deallocate(
            mach_task_self_, vm_address_t(UInt(bitPattern: threads)),
            vm_size_t(Int(count) * MemoryLayout<thread_t>.stride))
    }
    var total = 0.0
    for i in 0 ..< Int(count) {
        var info = thread_basic_info()
        var infoCount = mach_msg_type_number_t(MemoryLayout<thread_basic_info>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(infoCount)) {
                thread_info(threads[i], thread_flavor_t(THREAD_BASIC_INFO), $0, &infoCount)
            }
        }
        if result == KERN_SUCCESS, info.flags & TH_FLAGS_IDLE == 0 {
            total += Double(info.cpu_usage) / Double(TH_USAGE_SCALE) * 100
        }
        mach_port_deallocate(mach_task_self_, threads[i])
    }
    return total
}

extension ProcessInfo.ThermalState {
    public var label: String {
        switch self {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }
}

public func formatBytes(_ bytes: Int) -> String {
    let value = Double(bytes)
    if value >= 1e9 { return String(format: "%.2f GB", value / 1e9) }
    if value >= 1e6 { return String(format: "%.0f MB", value / 1e6) }
    return String(format: "%.0f KB", value / 1e3)
}
