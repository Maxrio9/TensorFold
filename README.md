<p align="center">
  <img src="assets/tensorfold-logo.png" alt="TensorFold logo" width="140">
</p>

# TensorFold for Inkling 2 Mini

This is a fork of [TensorFold](https://github.com/ashhart/TensorFold) built for one model: Thinking Machines'
[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), a looped MoE reasoning and vision model, served
from EXL3 weights on NVIDIA GPUs through an OpenAI-compatible API.

The fork adds fused EXL3 expert kernels, batched DFlash2 speculative decoding, FP8 KV caching, a shared paged KV pool and
memory features that fit long context on 16 GB cards. The other model families of upstream TensorFold were removed from this
fork; use upstream for those.

| Supported | |
|---|---|
| GPUs | RTX 30 (`sm_86`), RTX 40 (`sm_89`), RTX 50 and RTX PRO Blackwell (`sm_120`), DGX Spark (`sm_121`) |
| Weights | [Maxrio/Inkling-2-Mini-exl3](https://huggingface.co/Maxrio/Inkling-2-Mini-exl3) (`3.3bpw`, `4.0bpw`) |
| Drafter | [Inco AI DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2), [FP8 package for Blackwell](https://huggingface.co/Maxrio/Inkling-2-Mini-DFlash2-FP8) |
| Platform | Linux x86_64 and aarch64, glibc 2.28+, NVIDIA driver with CUDA 13 |

## Run it

The easiest way is the recipes repository. It picks a configuration for your card, downloads and verifies the engine
release, weights and drafter, and starts the server:

```sh
git clone https://github.com/Maxrio9/inkling-2-mini-exl3-recipes.git
cd inkling-2-mini-exl3-recipes
./start.sh
```

Card-by-card capacities, measured speeds and quality checks are in the
[recipes README](https://github.com/Maxrio9/inkling-2-mini-exl3-recipes#readme). Prebuilt engine archives are on this
repository's [releases page](https://github.com/Maxrio9/TensorFold/releases) (tags `inkling2-mini-exl3-v*`).

To start the server by hand from a release archive:

```sh
tensorfold-native serve /path/to/Inkling-2-Mini-exl3/3.3bpw --name inkling-2-mini \
  --drafter /path/to/Inkling-2-Mini-DFlash2-FP8 --kv-cache fp8 --context 65536 --parallel 4
```

`tensorfold-native plan MODEL --device-mib N ...` prints what fits on a card without needing a GPU.

## Build from source

Requires Zig 0.17.0 and CUDA `nvcc` 13.2 or newer (13.4 recommended for Blackwell).

```sh
zig build native -Dsm=120 -Dnvcc="$(command -v nvcc)" -Doptimize=safe
```

Use `-Dsm=86,89,120` for an x86_64 build covering RTX 30 to Blackwell, or `-Dsm=121` with
`-Dtarget=aarch64-linux-gnu.2.28` for DGX Spark. The binary is `zig-out/native/bin/tensorfold-native`.
Host tests: `zig build test-inkling2-host test-inkling2-cuda-host`.

## Branches

- `inkling2-mini`: the current development line (default branch).
- `inkling2-mini-exl3-v*`: the engine source of each release.
- `main`: an old mirror of upstream TensorFold, kept for reference.

Each release's changes are also published as a patch series in the recipes repository (`patches/tensorfold-v*`).

## Contributing

Bug reports and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). Security problems go through
[SECURITY.md](SECURITY.md).

## Credits

TensorFold is by [@ashhart](https://github.com/ashhart) and the TensorFold contributors. The Inkling 2 Mini port, EXL3 kernels
and releases in this fork are by [Maxrio9](https://github.com/Maxrio9). Work adapted from other projects (MiaAI-Lab, Inco AI,
z-lab DFlash, ExLlamaV3, knapcio, Frankengine and others) is credited with its license in [NOTICE](NOTICE) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

Apache License 2.0 ([LICENSE](LICENSE)). Code written before TensorFold 0.6.0 keeps its MIT notice
([LICENSES/MIT.txt](LICENSES/MIT.txt)). Model weights have their own licenses: Inkling 2 Mini is Apache-2.0 with the
[Thinking Machines Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/).
