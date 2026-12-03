// The tail worker as a macOS command-line tool: the same TailCore code the
// iPhone app runs, for checking the Swift layers against the Mac before
// putting them on a phone.
//
//     tail-worker --shard shards/qwen3-1.7b-tail8.safetensors [--port 9100]

import Foundation
import MLX
import TailCore

var shardPath: String?
var port = defaultPort
var arguments = CommandLine.arguments.dropFirst().makeIterator()
while let argument = arguments.next() {
    switch argument {
    case "--shard": shardPath = arguments.next()
    case "--port": port = arguments.next().flatMap { UInt16($0) } ?? port
    default:
        FileHandle.standardError.write(Data("unknown argument \(argument)\n".utf8))
        exit(2)
    }
}
guard let shardPath else {
    FileHandle.standardError.write(Data("usage: tail-worker --shard FILE.safetensors [--port N]\n".utf8))
    exit(2)
}

setvbuf(stdout, nil, _IOLBF, 0)
do {
    let url = URL(fileURLWithPath: shardPath)
    try TailModel.checkFits(url: url)
    let model = try TailModel(url: url)
    let spec = model.spec
    print("loaded \(formatBytes(model.weightBytes)) of weights; KV \(formatBytes(model.kvBytesPerToken)) per token, "
        + "linear-attention state \(formatBytes(model.linearStateBytes)) per prompt")
    let server = TailServer(model: model, port: port) { event in
        switch event {
        case .listening(let port):
            print("tail worker: \(spec.modelType) layers \(spec.tailStart)..\(spec.numLayers - 1) listening on :\(port)")
        case .connected(let peer):
            print("coordinator connected from \(peer)")
        case .prompt(let tokens, let chunks, let ms):
            print("prefilled \(tokens) tokens in \(chunks) chunks, \(String(format: "%.0f", ms)) ms compute, "
                + "peak MLX memory \(formatBytes(Memory.peakMemory))")
        case .refused(let reason):
            print("refused: \(reason)")
        case .disconnected(let reason):
            print("coordinator disconnected (\(reason))")
        }
    }
    try server.run()
} catch {
    FileHandle.standardError.write(Data("tail-worker: \(error)\n".utf8))
    exit(1)
}
