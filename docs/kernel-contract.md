# Kernel contract

The Inkling 2 Mini kernel tests register their production launchers against independent arithmetic references. The contracts cover finite and non-finite results, repeatability, buffer bounds and aliasing, tested shapes, and accumulation. Planted controls check that the gates detect specific faults. Launch records track resource limits independently for CUDA, Metal, and HIP.

## Host checks

```sh
zig build test-kernel-contract
zig build test-inkling2-cuda-host test-inkling2-host test-inkling2-hip-host -Dhip=true
```

The host suite exercises the contract machinery and verifies registered launch limits without a driver. The Mini family checks also cover checkpoint admission and launch geometry.

## CUDA

```sh
zig build tf-inkling2-mini-exl3-test -Dnvcc="$(command -v nvcc)" -Dsm=120
zig-out/bin/tf-inkling2-mini-exl3-test inkling2-contract
zig-out/bin/tf-inkling2-mini-exl3-test inkling2-mini-exl3-contract
zig-out/bin/tf-inkling2-mini-exl3-test inkling2-mini-regressions
zig-out/bin/tf-inkling2-mini-exl3-test inkling2-mini-dspark-contract
zig-out/bin/tf-inkling2-mini-exl3-test inkling2-mini-kv-contract
zig-out/bin/tf-inkling2-mini-exl3-test inkling2-mini-paged-contract
zig-out/bin/tf-inkling2-mini-exl3-test inkling2-mini-slide-contract
zig-out/bin/tf-inkling2-mini-exl3-test inkling2-mini-head-contract
```

Use the SM of the test GPU. Pass a checkpoint and a frozen token fixture to the tool's teacher-forced commands for whole-model fidelity.

## Metal

On macOS, `zig build kernel-contract` runs the Inkling 2 Mini Metal suites. Use `zig build tf-inkling2-metal-contract` to build the runner separately.

## HIP

`zig build hip-kernel-contract -Dhip=true -Dhip-arch=gfx1100` runs Mini's attention contract on a matching device. The `hip-kernel-contract-limits` step audits the compiled objects for all recorded RDNA architectures.

## Changing a kernel

Preserve the actual checkpoint layout, precision, served dimensions, launch ordering, and buffer lifetime. A replacement that promises identical output compares bytes against its predecessor. Keep the matching launch records and run the whole-model checks when changing serving arithmetic.
