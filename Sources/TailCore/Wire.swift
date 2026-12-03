import Foundation

#if canImport(Darwin)
    import Darwin
#endif

/// Must match `PROTOCOL_VERSION` in Nearloop's App/Offload/phone_prefill.py.
public let protocolVersion = 3
public let defaultPort: UInt16 = 9100

public enum WireError: Error, CustomStringConvertible {
    case closed
    case system(String)
    case malformed(String)

    public var description: String {
        switch self {
        case .closed: "peer closed the connection"
        case .system(let call): "\(call) failed: \(String(cString: strerror(errno)))"
        case .malformed(let what): "malformed message: \(what)"
        }
    }
}

/// One framed TCP connection, the Swift half of Nearloop's phone_prefill.py:
///
///     u32 header_len | u64 payload_len | header (UTF-8 JSON) | payload
///
/// Integers are little-endian; tensors travel as raw row-major bytes.
final class Connection {
    private let fd: Int32

    init(fd: Int32) {
        self.fd = fd
        var one: Int32 = 1
        setsockopt(fd, Int32(IPPROTO_TCP), TCP_NODELAY, &one, socklen_t(MemoryLayout<Int32>.size))
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, socklen_t(MemoryLayout<Int32>.size))
    }

    deinit { Darwin.close(fd) }

    func receive() throws -> (header: [String: Any], payload: Data) {
        let prefix = try read(12)
        let headerLength = prefix.withUnsafeBytes { Int(UInt32(littleEndian: $0.loadUnaligned(as: UInt32.self))) }
        let payloadLength = prefix.withUnsafeBytes {
            Int(UInt64(littleEndian: $0.loadUnaligned(fromByteOffset: 4, as: UInt64.self)))
        }
        guard let header = try JSONSerialization.jsonObject(with: read(headerLength)) as? [String: Any] else {
            throw WireError.malformed("header is not a JSON object")
        }
        return (header, try read(payloadLength))
    }

    func send(_ header: [String: Any], payload: Data = Data()) throws {
        let json = try JSONSerialization.data(withJSONObject: header)
        var prefix = Data(count: 12)
        prefix.withUnsafeMutableBytes {
            $0.storeBytes(of: UInt32(json.count).littleEndian, as: UInt32.self)
            $0.storeBytes(of: UInt64(payload.count).littleEndian, toByteOffset: 4, as: UInt64.self)
        }
        try write(prefix + json)
        if !payload.isEmpty { try write(payload) }
    }

    private func read(_ count: Int) throws -> Data {
        var data = Data(count: count)
        try data.withUnsafeMutableBytes { buffer in
            var got = 0
            while got < count {
                let n = Darwin.read(fd, buffer.baseAddress! + got, count - got)
                if n == 0 { throw WireError.closed }
                if n < 0 {
                    if errno == EINTR { continue }
                    throw WireError.system("read")
                }
                got += n
            }
        }
        return data
    }

    private func write(_ data: Data) throws {
        try data.withUnsafeBytes { buffer in
            var sent = 0
            while sent < buffer.count {
                let n = Darwin.write(fd, buffer.baseAddress! + sent, buffer.count - sent)
                if n < 0 {
                    if errno == EINTR { continue }
                    throw WireError.system("write")
                }
                sent += n
            }
        }
    }
}

/// A dual-stack listening TCP socket on every interface: Wi-Fi, the loopback
/// that usbmuxd (`iproxy`) delivers USB connections to, and the IPv6-only
/// network interface a recent iPhone exposes over its USB cable.
final class Listener {
    private let fd: Int32

    init(port: UInt16) throws {
        fd = socket(AF_INET6, SOCK_STREAM, 0)
        guard fd >= 0 else { throw WireError.system("socket") }
        var one: Int32 = 1
        var zero: Int32 = 0
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, socklen_t(MemoryLayout<Int32>.size))
        setsockopt(fd, Int32(IPPROTO_IPV6), IPV6_V6ONLY, &zero, socklen_t(MemoryLayout<Int32>.size))

        var address = sockaddr_in6()
        address.sin6_len = UInt8(MemoryLayout<sockaddr_in6>.size)
        address.sin6_family = sa_family_t(AF_INET6)
        address.sin6_port = port.bigEndian
        address.sin6_addr = in6addr_any
        let bound = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in6>.size))
            }
        }
        guard bound == 0 else { throw WireError.system("bind") }
        guard listen(fd, 1) == 0 else { throw WireError.system("listen") }
    }

    deinit { Darwin.close(fd) }

    func accept() throws -> (Connection, String) {
        var address = sockaddr_storage()
        var length = socklen_t(MemoryLayout<sockaddr_storage>.size)
        let client = withUnsafeMutablePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.accept(fd, $0, &length) }
        }
        guard client >= 0 else { throw WireError.system("accept") }
        var host = [CChar](repeating: 0, count: Int(NI_MAXHOST))
        var service = [CChar](repeating: 0, count: Int(NI_MAXSERV))
        withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                _ = getnameinfo($0, length, &host, socklen_t(host.count), &service, socklen_t(service.count),
                                NI_NUMERICHOST | NI_NUMERICSERV)
            }
        }
        return (Connection(fd: client), "\(String(cString: host)) port \(String(cString: service))")
    }
}
