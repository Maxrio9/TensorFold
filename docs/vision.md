# Image input

Inkling 2 Mini accepts image and text content parts through the OpenAI-compatible chat API on CUDA. Use a checkpoint with its vision tower and tokenizer.

## Start a server

```sh
tensorfold-native serve /path/to/inkling-2-mini --name inkling-2-mini --host 127.0.0.1 --port 8080 --vision
```

`--vision-max-images` defaults to 4, `--vision-image-tokens` to 4,096, and `--vision-image-share` to `request`. A fixed allocation uses `--vision-image-share fixed`.

Inkling 2 Mini's EXL3 packs carry the BF16 tower in `model-vision.safetensors`. The processor applies EXIF
orientation, composites alpha over a checkerboard, and downsizes only when the image exceeds its token share.
Each 40 × 40 cell takes one prompt token. `--vision-max-images` accepts up to 100 images, subject to the shared
token budget and request byte limits. Pass the same vision flags to `tensorfold-native plan MODEL --device-mib N
--parallel N` to include the tower, its working memory and the projected rows held per stream.

## Send an image

Use OpenAI `image_url` content parts in user messages, interleaved with text in the intended order:

```python
import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen

image = base64.b64encode(Path('photo.png').read_bytes()).decode()
body = {
    'model': 'inkling-2-mini',
    'messages': [{
        'role': 'user',
        'content': [
            {'type': 'text', 'text': 'Describe this image.'},
            {'type': 'image_url', 'image_url': {
                'url': 'data:image/png;base64,' + image,
                'detail': 'auto',
            }},
        ],
    }],
    'max_tokens': 128,
    'stream': False,
}
request = Request('http://127.0.0.1:8080/v1/chat/completions',
                  data=json.dumps(body).encode(),
                  headers={'Content-Type': 'application/json'})
with urlopen(request) as response:
    print(json.load(response)['choices'][0]['message']['content'])
```

`GET /v1/models` gives the exact model ID for the running server.
Tool results (`role: "tool"`) take `image_url` parts the same way, as agents send screenshots; the model's chat
template renders them inside the tool response.
Remote image URLs are off by default, so a server other machines can reach never fetches URLs on a client's behalf.
Start the server with `--vision-urls` to accept public HTTPS URLs on port 443 that serve `image/jpeg`, `image/png` or `image/webp`; plain HTTP, other ports, private, loopback, link-local and metadata addresses, file URLs and redirects to any of them are still refused.
For a local image, send a data URL as above.
`stream: true` uses the usual text completion stream.
Image output is not generated.

## Native image processing

- Images arrive as `image_url` data URLs in user messages and tool results. With `--vision-urls` (it needs
  `--vision`), a part may name a public HTTPS URL instead, fetched as 0.6.6 fetched it: port 443 without credentials
  or a fragment; every address the host resolves to public (no private, loopback, link-local, carrier-grade NAT,
  documentation, multicast or metadata address, and for IPv6 global unicast only, without 6to4 or Teredo); TLS
  verified for the host against the system's certificates, on the address that was checked; up to 3 redirects,
  each checked again; a declared `image/jpeg`, `image/png` or `image/webp`, uncompressed; 10 MB an image and 20 MB
  a request across data URLs and downloads; 10 s a download and 30 s a request's downloads. The refusals are
  0.6.6's words; a TLS failure, like any other failed connection, is "image download failed or timed out". Host
  names that aren't ASCII and IPv6 address literals are refused. Without the flag, an HTTPS URL is refused with the
  flag's name.
- PNG and JPEG are decoded to the pixels 0.6.6 decoded with Pillow 12.3 (`zig/src/core/picture/`): PNG from the PNG specification, JPEG by libjpeg-turbo 3.1.4.1's TurboJPEG library
  (`libturbojpeg`, the release Pillow 12.3 bundles) at Pillow's settings. TensorFold does not ship that library;
  [JPEG input](#jpeg-input) says where the server looks for it and what its warnings mean.
- WebP is decoded by libwebp 1.6.0's decoder library (`libwebpdecoder`, the release Pillow 13.0.0 bundles), to the
  RGB bytes Pillow 13.0.0 gives the same file (lossy and lossless, with and without alpha, EXIF-oriented:
  `zig/tests/fixtures/picture/webp.json`, from `tools/zig/picture_webp_fixtures.py`). TensorFold does not ship it
  either; the server checks it at startup with `--vision`, or when running `capabilities --json`, from the file
  `TENSORFOLD_LIBWEBP` names, else `lib/` beside the
  server's folder, beside the server, Homebrew's `webp` on macOS, then the system's library path, and refuses WebP
  images by name when it is missing or another release (`WebPGetDecoderVersion`). Animated WebP is refused as
  animated pictures are. Other formats are refused.
- Startup warns about unusable JPEG and WebP decoders without refusing PNG or text requests. In
  `capabilities --json`, optional libraries' `found` field means the loader opened a candidate. JPEG and WebP also
  report `usable`, checked against the decoder's required exports and exact version, and a `problem` when refused.
  For other libraries, `usable` and `problem` are null and further checks remain unchecked. No pixels are decoded
  by these diagnostics. Restart after changing a codec library, because each process caches its decoder check.
- The prompt cache keys each image's placeholder rows by the image's content, so a kept state resumes the same image
  and never another one under the same placeholders. Image conversations reuse their history like text ones.

## JPEG input

JPEG images are decoded by libjpeg-turbo 3.1.4.1 and no other release. Decoders can give different pixels for the
same file from one release to the next, and different pixels give the image tower different rows, so the image's
tokens, and the reply, could change with the library installed. 3.1.4.1 is the release Pillow 12.3 decoded with for
0.6.6, so the server gets 0.6.6's pixels. The release archives do not include it.

The server tries these in order and uses the first that has TurboJPEG 3's `tj3` functions and whose version string,
which libjpeg-turbo writes into the file, is exactly `3.1.4.1`:

1. The file `TENSORFOLD_LIBTURBOJPEG` names. While the variable is set, even to an empty value, nothing else is tried.
2. `lib/` in the folder above the executable's (`../lib/` from `bin/`).
3. The executable's own folder.
4. On macOS only, `/opt/homebrew/opt/jpeg-turbo/lib/`, then `/usr/local/opt/jpeg-turbo/lib/`.
5. The file name alone, through the system loader's search, never from the working directory: `LD_LIBRARY_PATH` and
   the system directories on Linux, `DYLD_LIBRARY_PATH` and then `DYLD_FALLBACK_LIBRARY_PATH` (or `/usr/lib`) on
   macOS, the DLL search order with `PATH` on Windows.

| Platform | File name |
| --- | --- |
| macOS | `libturbojpeg.0.dylib` |
| Linux | `libturbojpeg.so.0` |
| Windows | `turbojpeg.dll` |

From step 2 on, a file of another release is skipped and the search goes on, as is one without the `tj3` functions.
Homebrew's `jpeg-turbo` is a search location, not the pin: a newer package is skipped like any other release, and
updating it does not satisfy the pin. Put a separately built 3.1.4.1 in `lib/` or beside the server, or name it with
the variable. The Homebrew formula (`ashhart/tensorfold/tensorfold`) builds 3.1.4.1 into the install's `lib/`, so a
tap install serves JPEG with no setup; an older install picks it up with `brew reinstall tensorfold`.

With `--vision`, the server checks the library before it loads the model, and `capabilities --json` runs the same
check. Neither decodes an image. A failed check is a warning, not a refusal: the server starts and PNG, WebP and text
requests still serve, but each JPEG image is refused with the warning's words.

- `FILE is not libjpeg-turbo 3.1.4.1; JPEG images are refused until it is`: that candidate was another release and
  was skipped. If no warning below follows, a later candidate was 3.1.4.1 and JPEG images serve.
- `JPEG images need libjpeg-turbo 3.1.4.1 (libturbojpeg); the library has another release, whose pixels can
  differ; ...`: a library was found, but every one found was another release.
- `libturbojpeg.0.dylib is required for JPEG inputs (--vision); install libjpeg-turbo 3.1.4.1 and set
  TENSORFOLD_LIBTURBOJPEG to its file, or put it on the documented loader path`: nothing usable was found, or the
  named file did not load or lacks the `tj3` functions. The file name is the platform's, and the documented loader
  path is the list above.

In `capabilities --json`, `found: true` with `usable: false` means a candidate opened but was refused; `problem`
holds the warning's words.

## PDF inputs

With `--vision --vision-pdf`, user messages and tool results also accept inline PDF documents: `file` parts in
`/v1/chat/completions`, `input_file` parts in `/v1/responses`, `document` blocks in `/v1/messages`, or
`data:application/pdf;base64,...` URLs. Without `--vision-pdf`, PDF parts are refused with the flag's name. Remote URLs
(`file_url` or `document.source.type: "url"`) are refused.

- **Libraries:** rendering requires PDFium (`chromium/7725`, `libpdfium.so` on Linux, `libpdfium.dylib` on macOS,
  `pdfium.dll` on Windows) installed in `lib/` beside the server or named by `TENSORFOLD_LIBPDFIUM` (the ambient loader
  search path is not used), plus libjpeg-turbo 3.1.4.1 (`libturbojpeg`, `TENSORFOLD_LIBTURBOJPEG`). At startup with
  `--vision-pdf`, the server logs the loaded PDFium file path and its SHA-256 digest; missing libraries are reported in
  `capabilities --json`, logged at startup, and return HTTP `501` at request time.
- **Request-wide limits before rendering:** across the entire request, PDF pages and regular images share one running
  count and byte/pixel budget: at most `min(16, --vision-max-images)` PDF pages (`TENSORFOLD_MAX_PDF_PAGES` can lower
  or raise the 16-page cap up to `--vision-max-images`), `--vision-max-images` total images, 20 MiB encoded image
  bytes, and 32 megapixels. A request that would cross any of those limits is refused before rendering the page that
  would exceed them, and a page that fails to load or render is refused explicitly rather than skipped.
- **Images only, no text layer:** each page is rendered at 144 DPI (bounded to 2,048 pixels a side and 3.6 megapixels)
  and passed to the vision tower as a JPEG image (bounded by the 10 MiB per-image and 20 MiB per-request encoded byte
  limits). No PDF text layer is extracted.
- **Resource and crash isolation:** on POSIX (`Linux` and `macOS`), each PDF renders in a fresh worker process, the
  server's own executable started again (`posix_spawn` on macOS) to run only the renderer, so no framework state is
  inherited from the multithreaded server. The worker reads the PDF on its standard input and replies on its standard
  output, closes every other inherited descriptor, sets `setrlimit` CPU, core, file-size, and (on Linux) 1 GiB
  address-space growth limits before it opens PDFium, checks progressive-rendering pauses (`IFSDK_PAUSE`), and is held
  to a 10-second wall-clock deadline (`SIGKILL` on timeout) under a serializing lock so one PDF renders at a time and
  the OS reclaims PDFium's heap after each document. A worker stopped at a limit is reported as `PDF rendering exceeded
  resource limits or failed`; one killed by any other signal is reported by name, for example `the PDF render worker
  crashed (SIGSEGV)`.
