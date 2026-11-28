## What this changes

<!-- What it does and why. Link the issue if there is one. -->

## How it was tested

<!-- GPU(s) and commands. For kernel or numerics changes: greedy parity or logits KL against the current branch,
and before/after speed on the same GPU. For memory changes: `tensorfold-native plan` capacities before/after. -->

- [ ] `zig fmt --check` and `git diff --check` clean
- [ ] `zig build test-inkling2-host test-inkling2-cuda-host` passes
- [ ] Builds for the GPUs this touches (`zig build native -Dsm=...`)
- [ ] Adapted code from other projects is credited with its license
