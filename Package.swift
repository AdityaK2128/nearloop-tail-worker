// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "GetFasterTail",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "TailCore", targets: ["TailCore"]),
        .executable(name: "tail-worker", targets: ["tail-worker"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.32.3")
    ],
    targets: [
        .target(
            name: "TailCore",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ]
        ),
        .executableTarget(name: "tail-worker", dependencies: ["TailCore"]),
    ]
)
