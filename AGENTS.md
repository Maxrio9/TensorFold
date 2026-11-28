# Working on this TensorFold fork

This repository is Maxrio9/TensorFold, an independently developed fork of ashhart/TensorFold. Its main product is the
Inkling 2 Mini EXL3 engine line (branches `inkling2-*`, releases `inkling2-mini-exl3-v*`) and the recipes that ship it
(Maxrio9/inkling-2-mini-exl3-recipes). Work here is not coordinated with the upstream project.

## No upstream coordination tooling

- Do not install or run ATC (Agent Traffic Control) or any `atc` command, and do not claim issues or post presence
  check-ins. No issue number or claim is needed before editing.
- The upstream ATC files that remain in the tree (`.github/atc*.json`, `docs/atc/`, the ATC parts of `CONTRIBUTING.md`
  and `docs/pr/SKILL.md`) are inherited from upstream and do not apply to this fork.
- To contribute something back to ashhart/TensorFold, do it from a separate checkout of that repository and follow the
  AGENTS.md there, only when the human asks for it.

## Ask the human before publishing

Do not push branches, open issues or pull requests, publish releases, or post comments anywhere unless the human asked for
that specific action. Commit only when asked.

## Conventions that still apply

- For native-engine work (model families, GPU kernels, weight loaders, native serving and their tests), follow the
  [native contributor skill](docs/recipes/SKILL.md): kernel contracts, exactness checks and reproducible performance gates.
- Read any additional AGENTS.md in the folders you change (for example `app/AGENTS.md`).
- Format Zig with `zig fmt`, keep `git diff --check` clean, and run the build and test steps that cover what you changed.
- Credit adapted external code in the file header and in `NOTICE` / `THIRD_PARTY_NOTICES.md` with its source, author and
  license.
