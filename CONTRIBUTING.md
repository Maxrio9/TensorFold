# Contributing

Thanks for helping with TensorFold for Inkling 2 Mini. This is a small fork maintained by one person, so the process is light.
For other models or general TensorFold work, contribute to [upstream TensorFold](https://github.com/ashhart/TensorFold)
instead.

## Reporting a problem

Open an issue with:

- your GPU, driver version, and whether the GPU also drives a display;
- the engine release (or commit), model branch (`3.3bpw` or `4.0bpw`) and drafter you used;
- the full `serve` command or recipe config, and the server's startup log (the lines starting with `info: Mini CUDA` and
  `[tensorfold] CUDA`);
- what you expected, what happened, and a request that reproduces it if you can share one.

Speed reports are most useful with the prompt length, concurrency, sampling settings, and whether thinking was on.

## Pull requests

Small, focused pull requests are easiest to review. Please open an issue first for anything large (a new kernel, a change to
memory planning or to default settings) so we can agree on the approach.

A pull request should:

- target the `inkling2-mini` branch and pass `zig fmt --check`, `git diff --check` and
  `zig build test-inkling2-host test-inkling2-cuda-host`;
- build for the GPUs it touches (`zig build native -Dsm=...`);
- say how it was tested. Kernel or numerics changes need a comparison against the current branch on the same GPU: greedy
  output parity, or the KL divergence of the logits if exact output cannot be kept, plus before/after speed;
- keep `tensorfold-native plan` capacities for 16 GB cards unchanged unless the change is about memory;
- credit adapted code from other projects in the file header and in `NOTICE` or `THIRD_PARTY_NOTICES.md` with its license.

Contributions are accepted under the Apache License 2.0, the license of this repository.

## Coding agents

Agents working in this repository follow [AGENTS.md](AGENTS.md).
