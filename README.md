# Tail Worker

The iPhone app behind [Nearloop](https://github.com/AdityaK2128/nearloop)'s **iPhone Offload**. While your Mac reads a long prompt, the Mac runs a model's first layers and the iPhone runs the last ones, over the USB cable. Replies are still written by the Mac.

It isn't on the App Store. You build it yourself with Xcode and install it on your own iPhone, which takes about ten minutes the first time.

## What you need

- A Mac with [Xcode](https://apps.apple.com/app/xcode/id497799835) installed.
- An iPhone on iOS 17 or later, and a cable to connect it to the Mac. USB‑C is fastest; Wi‑Fi works but is slow.
- An Apple ID. A free one is enough (see [Free Apple ID](#free-apple-id) for its limits).
- Nearloop on the Mac, with iPhone Offload's other needs from its README (oMLX installed).

## Install it on your iPhone

1. Get the code:

   ```bash
   git clone https://github.com/AdityaK2128/nearloop-tail-worker.git
   ```

   Or use **Code › Download ZIP** on this page and unzip it.

2. Open `App/TailWorker.xcodeproj` in Xcode. Xcode downloads [MLX](https://github.com/ml-explore/mlx-swift) the first time, which takes a minute.
3. Connect the iPhone and unlock it. If it asks, tap **Trust This Computer**.
4. In Xcode, click **TailWorker** at the top of the file list, then the **Signing & Capabilities** tab. Under **Team**, pick your Apple ID. If it isn't listed, choose **Add an Account…** and sign in.
   - The bundle ID fills in by itself from your team (`com.<team>.tailworker`), so you don't need to change it. If you do change it, keep the `.tailworker` ending: Nearloop looks for that.
5. At the top of the Xcode window, pick your iPhone as the run destination, then press **Run** (⌘R).
6. The first time, the iPhone needs two things before the app opens:
   - **Developer Mode:** Settings › Privacy & Security › Developer Mode, turn it on and restart the phone when asked. The setting appears after the phone has been connected to Xcode.
   - **Trust your Apple ID:** Settings › General › VPN & Device Management, tap your Apple ID and tap **Trust**.

   Then press Run in Xcode again.
7. Open **Tail Worker** on the iPhone once. Allow local network access if asked.

## Use it with Nearloop

1. In Nearloop, turn on **Settings › General › Show Experimental Features**.
2. Open **iPhone Offload** in the sidebar. Its checklist should now show the Tail Worker app as found.
3. Keep the iPhone plugged in and unlocked, with Tail Worker open, and press **Start with iPhone**.

Nearloop does the rest: it measures how much memory the phone can give, cuts the model's last layers into one file, copies it into Tail Worker and starts it. You don't need to copy anything yourself.

## Free Apple ID

- **The app stops opening after 7 days.** Connect the phone and press Run in Xcode again to renew it. A paid Apple Developer Program membership makes it last a year.
- A free Apple ID can have up to 3 of your own apps on a device at once.

## More memory (paid membership)

iOS limits how much memory one app may use. With a paid membership you can ask for a higher limit, so more of the model's layers fit on the phone:

1. In **Signing & Capabilities**, click **+ Capability** and add **Increased Memory Limit**.
2. Press Run again.

If Xcode says your team can't use it, remove it again. The app works without it; the phone just takes fewer layers.

## Updating

Pull the latest code (or download the ZIP again) and press Run. Nearloop and Tail Worker check that they speak the same version when they connect, so if the phone stops working after you update Nearloop, update Tail Worker too.

## Checking the layers on a Mac (optional)

The same code builds as a command-line tool for the Mac, for checking a layer file before it goes on a phone:

```bash
xcodebuild -scheme tail-worker -destination 'platform=macOS,arch=arm64' -derivedDataPath .build/xcode -configuration Release build
```

```bash
.build/xcode/Build/Products/Release/tail-worker --shard <file>.safetensors
```

## Credits

- Started as getFaster, a prototype for splitting prefill between a Mac and an iPhone.
- Built on [MLX Swift](https://github.com/ml-explore/mlx-swift) (MIT).
- The Gated DeltaNet Metal kernels are copied from [mlx-lm](https://github.com/ml-explore/mlx-lm) (MIT); see `NOTICE`.

## License

Apache License 2.0, the same as Nearloop. See `LICENSE` and `NOTICE`.
