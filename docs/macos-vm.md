[Documentation](README.md) / [Development](development.md) / macOS testing

# Test the macOS launcher

Choose the environment for the question you need to answer.

| Goal | Environment |
| --- | --- |
| Check both CPU families or build from another OS | [macOS App CI](https://github.com/alexyorke/clatterdrive/actions/workflows/ci-macos.yml) |
| Reproduce packaging and WebDAV tests from a clean Mac | Local Apple silicon Mac with Tart |
| Inspect the SwiftUI window, Finder and audio device selection | A Mac desktop or an interactive macOS guest |

## Hosted checks

Run **macOS App CI** from Actions on the branch you want to test, or inspect its pull request runs. The [workflow](../.github/workflows/ci-macos.yml) selects `macos-latest` for arm64 and `macos-15-intel` for x64. Each job checks Python and Swift, runs WebDAV transfers with the built-in client and repeats them with the packaged disk image. The workflow publishes architecture-specific build artifacts. A CI artifact may lack a Developer ID signature or notarization.

## Repeat the checks in Tart

Use an Apple silicon Mac with Homebrew, free space for a macOS VM and an isolated test environment. Review [the helper](../scripts/test-macos-tart.sh) before running. It can install Tart and sshpass, download a VM image, share your working directory with the guest and install uv inside it.

```sh
bash scripts/test-macos-tart.sh
```

| Setting | Default |
| --- | --- |
| `CLATTERDRIVE_TART_IMAGE` | `ghcr.io/cirruslabs/macos-runner:tahoe` |
| `CLATTERDRIVE_TART_VM` | `clatterdrive-macos-runner` |
| `CLATTERDRIVE_TART_USER` and `CLATTERDRIVE_TART_PASSWORD` | The image’s test credentials, both `admin` |
| Shared checkout | `/Volumes/My Shared Files/clatterdrive` |
| Host log | `.runtime/tart/clatterdrive-macos-runner.log` |

The script reuses a VM with the same name. Choose another name when switching images. The helper assumes a disposable test guest and disables SSH host verification. Keep the guest isolated and the shared checkout free of secrets.

```sh
CLATTERDRIVE_TART_IMAGE=ghcr.io/cirruslabs/macos-tahoe-xcode:latest \
CLATTERDRIVE_TART_VM=clatterdrive-tahoe-xcode \
bash scripts/test-macos-tart.sh
```

The guest runs `scripts/test-macos.sh` and both `scripts/test-macos-e2e.sh` commands from the [desktop build guide](development.md#macos). If it cannot connect, check the host log and whether the shared checkout appears in the guest. Stop the VM with `tart stop clatterdrive-macos-runner`, substituting the chosen VM name.

## Inspect the desktop

On a Mac, or in a [UTM macOS guest](https://docs.getutm.app/guest-support/macos/) on Apple hardware, use a checkout named `clatterdrive`. For a UTM shared directory containing the checkout, mount it in the guest if necessary.

```sh
mkdir -p "$HOME/workspace"
mount_virtiofs share "$HOME/workspace"
cd "$HOME/workspace/clatterdrive"
bash scripts/test-macos.sh
bash scripts/package-macos.sh
open .runtime/package/macos-arm64/ClatterDrive.app
```

Choose an empty folder with a space in its name. Start the backend, copy the mount command, write and read a file, then unmount and stop. Check the logs for errors and confirm that a second start can reuse the same port. Check audible playback on the intended device. A guest may route sound differently from a physical Mac.

## References

[Apple Virtualization framework](https://developer.apple.com/documentation/virtualization/running-macos-in-a-virtual-machine-on-apple-silicon) · [Apple license terms](https://www.apple.com/legal/sla/docs/macOSTahoe.pdf) · [Hosted runners](https://docs.github.com/en/actions/reference/runners/github-hosted-runners) · [Tart](https://github.com/cirruslabs/tart) · [EC2 Mac hosts](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-mac-instances.html)
