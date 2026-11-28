# Security

## Reporting a vulnerability

Report security problems privately through this repository's Security tab ("Report a vulnerability"), not in a public issue
or pull request. This fork is maintained by one person: expect a reply within a week, and a fix in the next release once it
is verified.

If the problem is also in upstream TensorFold, please report it to [upstream](https://github.com/ashhart/TensorFold/security)
as well.

## Supported versions

Only the latest `inkling2-mini-exl3-v*` release gets fixes.

## What is in scope

- The native server (`tensorfold-native serve`): its HTTP API, request handling, prompt cache and the files it keeps on disk.
- Loading model and drafter checkpoints: a crafted checkpoint should fail to load, not corrupt memory.
- The release archives published on this repository.

Out of scope: the content a model generates, and denial of service from requests an operator chose to allow (very long
prompts or many concurrent requests). Run the server bound to localhost or behind an authenticating proxy, and set
`--api-key` when other people can reach it.
