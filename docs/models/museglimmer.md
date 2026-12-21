# Muse Glimmer 1.5

Meta's Muse Glimmer 1.5 30B (Apache-2.0): text, images and video, with Meta's DFlash 2 drafter. Runs with the same command
as any model: `basalt serve PACK`. What it supports next to the others: [models](index.md). Rounding and quality:
[precision](../precision/museglimmer.md).

## Pack

`Muse-Glimmer-1.5-30B-NVFP4.basalt` ([Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt), 17.98 GiB),
or build it from Meta's NVFP4 release and its `assistant` checkpoint (the drafter) with `tools/convert/convert.py
--checkpoint DIR --drafter DIR` (16.24 GiB without `--drafter`). Every tensor in it is the release's bytes, the vision
tower's included, and `convert.py --verify` checks that ([model file](../model-file/museglimmer.md)).

### GGUF on Ada

Convert a single [Unsloth Glimmer 1.5 30B GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)
before serving it. The matching drafter and image projector are optional.

```sh
python tools/convert/convert.py --gguf Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf --drafter dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --mmproj mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --out glimmer.basalt
basalt serve glimmer.basalt --max-context 8192 --kv int8 --spec 0
```

Use the same sources with `--verify glimmer.basalt` in place of `--out glimmer.basalt` to check the pack.
The converter preserves the text matrix formats in mixed IQ and K quants, Q8_0, BF16 and NVFP4.
For NVFP4 GGUF it also preserves each projection's F32 multiplier. Use the GGUF command above for
that file. The original NVFP4 checkpoint uses a separate pack layout and activation path.

Full text packs tested on Ada include Unsloth UD-IQ2_XXS, UD-IQ3_XXS and NVFP4, and AtomicChat
IQ2_XXS and IQ3_XXS. BF16 projections were tested in a mixed pack. Individual Unsloth variants
can use different combinations of tensor formats and have different memory requirements.

The AtomicChat Q4_0 drafter and F16 projector can be supplied in the same way. Use `--vision dynamic`
with the server to read pictures. Glimmer GGUF packs default to plain decoding. To try the embedded
drafter, pass `--spec 16`. Check throughput with your own prompts since verification can cost more than
the accepted drafts save.

A GGUF pack uses one GPU. If VRAM is tight, the GPU can read the embedding and then layer matrices
from mapped system RAM over PCIe. This slows generation, especially when layers spill. The default
placement budget is up to 4 GiB of mapped RAM, keeping at least 4 GiB available when planning.
With one slot and drafting off, Basalt caches mapped matrices on the GPU, prioritizing layer
projections over the embedding. It uses the vision workspace during text and checks remaining
space after allocating scratch, preserving the configured context and VRAM reserve. The
`GGUF text` log line reports final placement. Cached matrices retain their mapped RAM copies.
`--resident-budget-gib` sets the mapped weight budget. A larger context, vision or drafting can
increase the spill. For example, the Unsloth NVFP4 GGUF on a 12 GiB card used about 5.6 GiB of
mapped RAM with `--max-context 2048 --kv int8 --spec 0 --vram-reserve-mib 256 --resident-budget-gib 8`.
The mapped budget is a ceiling. A full BF16 model needs substantially more memory.
The projector is staged separately in pinned RAM. The figures below describe
the original NVFP4 checkpoint.

## Architecture

The `museglimmer` architecture (code in `src/models/museglimmer`): 52 layers, 6,656 wide, dense.

- **Attention:** 32 query heads, 2 key/value heads of 128. Every fourth layer (3, 7, ..., 51) attends every position with
  no rotary positions; the other 39 attend a window of 2,048 with NeoX rotary positions. Queries and keys pass a weightless
  RMS norm, the queries scaled by a learned constant; a sigmoid gate per query channel on the attention's output.
- **MLP:** SwiGLU, 19,968 wide.
- **Norms:** centered RMS norms (weight 1 + w) before and after the attention and the MLP; the embedding's rows pass a
  weightless RMS norm.
- **Head:** 202,048 tokens, softcapped (`20 tanh(x / 20)` after a fixed scale).

## Arithmetic

- **Weights:** every product reads the release's NVFP4 codes, E4M3 scales and FP32 tensor scale as stored.
- **Decode:** the projections and the head read their weights once per window of up to 16 rows against bf16 activations;
  the attention splits each row's keys in chunks by its own position on the fp16 tensor cores (the query as two fp16 terms)
  and merges them, so a row's result does not depend on the rows beside it.
- **Prompt:** chunks of up to 2,048 positions, each ending at a multiple of 2,048 (a piece that ends within its chunk's
  first 16 rows runs as a decode window), so a prompt's rows get the same arithmetic in one call or in parts, unless a
  part ends within a chunk's first 16 rows. On Ada, the W4A4 path widens
  NVFP4 operands for FP16 tensor cores. The MLP uses the release's static input scales and quantizes the SwiGLU
  output in a separate step. The attention projections use per-token scales for the normed residual and gated attention.
  The attention runs flash style on the fp16 tensor cores. The chunk does not run the head.
- **Upstream prompt precision measurements** use rows whose context was read as a prompt (every 32nd assistant row of the quality
  suite's conversations, 10,151 rows, `--kv int8`), against Meta's BF16 model and against the NVFP4 release
  as vLLM serves it (mean KLD over the top 256 / its p99 / same top-1):

  | prompt attention projections | vs BF16 | vs the NVFP4 release in vLLM |
  | --- | --- | --- |
  | W4A4, per-token scales (this path) | 0.0612 / 0.691 / 92.32% | 0.0430 / 0.472 / 93.60% |
  | A16 (the release's recipe) | 0.0534 / 0.618 / 92.77% | 0.0354 / 0.383 / 94.37% |

  Decode is A16 either way.

## Memory

Weights 14.6 GiB on the main card. Each slot's caches: the 39 window layers keep rings of 4,096 positions (the window and
a chunk; 156 MiB with fp16 keys and values), and the 13 global layers grow with `--max-context`, up to 1,048,576:

| `--kv` | per position (13 global layers) | a cell (a layer's keys, or values, at one position) |
| --- | --- | --- |
| `fp16` (default) | 13 KiB | 512 bytes |
| `int8` | 6.9 KiB | 272 bytes: 256 signed codes, an fp16 scale per 64 channels |
| `fp8` | 6.5 KiB | 256 bytes, unit-scale E4M3 |
| `nvfp4` | 3.7 KiB | 144 bytes: 128 bytes of E2M1 codes (two channels a byte) and 16 E4M3 scale bytes, a scale per 16 channels |

`nvfp4` is Meta's recipe for the release (its model card and GETTING_STARTED: global layers NVFP4 in 1x16 blocks without a
tensor scale, sliding-window layers BF16): only the 13 global layers' cells are quantized, and the 39 rings stay fp16. A
group's scale is its largest magnitude divided by 6 rounded to E4M3, and each channel takes the nearest E2M1 code
(0, 0.5, 1, 1.5, 2, 3, 4 or 6, ties to the even code) against that scale; a decoded value is exact in fp16. `fp8` and `int8`
quantize the rings too. Every reader decodes the cells to fp16 tiles for the same attention: a decode window, a prompt chunk
(the same tensor-core kernel), the slots' batch windows, a split's cards, a parked conversation's cells (stored as
quantized) and a tree window's kept path.

## Experimental ZHA on Ada

Use `--kv zha --max-running 1 --spec 0` on a single GPU. This mode is opt-in. It disables
automatic drafting and rejects an explicit drafting window or multiple slots. Choose a context
that fits host RAM. For example, start with
`basalt serve PACK --kv zha --max-context 65536 --max-running 1 --spec 0`.

Global attention keeps its INT8 keys and values in mapped, pinned host RAM. The GPU keeps the
sliding windows, a recent ring, and summaries of older chunks. Host storage for 13 global layers
is 6.91 KiB per token (442 MiB at 64K, 1,768 MiB at 256K), allocated at startup for the full
configured context. Leave room for any mapped weights and the vision encoder.
The tradeoff is PCIe traffic and [approximate attention](../precision/museglimmer.md#experimental-zha).
A VRAM saving does not guarantee faster generation.

## Slots

One request runs at a time unless `--max-running N` asks for up to 64 ([running](../running.md#concurrent-requests)). A
slot's caches, its logits and the drafter's rings come from the KV pool ([continuous batching](../architecture/continuous.md))
while it holds a conversation, beside one conversation of the whole `--max-context`, so an idle slot costs only a few
small buffers; the batch windows' scratch is sized for N slots' rows. `--kv-pool N` and `--kv-pool full` hold a floor as
for every pooled model, and a start whose `--max-context` or floor does not fit is refused with the numbers.

The running slots decode together in batch windows of up to 64 rows, which read the weights once. A request's tokens and
log probabilities are the same alone and batched, drafted or not (greedy). Below 16 running slots each slot drafts into
its share of the window's rows, and the slots' drafter blocks run together in passes of four; from 16 slots a round takes
one row a slot without drafts, which is faster there, and those rounds skip the drafter's view of the rows: once fewer
slots run, a slot's drafter reads its context from its first drafted round on.

## Drafter

A pack converted with `--drafter` carries Meta's DFlash 2 drafter (`dflash.*`, 1.74 GiB):
five layers that read the target's hidden rows at layers 1, 13, 25, 37 and 49 and draft a block of 16 tokens in one
pass. `--spec 16` is the default with such a pack (`--spec 0` decodes plainly); a window checks the drafts against the target,
so greedy output is the target's token for token.

## Images and video

`--vision dynamic` (the only mode) reads pictures and video with the release's vision tower (a 50-layer ViT: its attention and
second MLP products MXFP8 as released, the first MLP's NVFP4 codes widened to BF16 on the card), on the main card. The tower's weights stay in page-locked RAM and
stream in two layers at a time while a request's pictures are encoded, into the prompt path's buffers and the room the
model budgets beside its caches. When this space holds GGUF weights, encoding borrows it and
restores the weights at the same addresses before text resumes. Pictures are sized and cut as Meta's
processor does (cells of 56 pixels); a video is sampled at 2 frames a second (at most 600), each two-frame group one picture
with its time in the prompt, each 2 x 2 square of its patches averaged as the release's video compression ratio asks
([video](../running.md#video)).

## Several cards

`--gpu 0,1 --gpu-mode split` (up to 8 cards) divides the layers in order: each card holds its layers' weights and their
cells, the main card also the embedding, the head, sampling and the drafter. Without `--gpu-share` the main card takes every layer it has
room for at the context and the later cards the rest, so a model that nearly fits one card keeps its decode speed there;
`--gpu-share` divides by the shares instead. The split's tokens and logits are bitwise those of one card, at every
`--kv` ([several GPUs](../architecture/multi-gpu.md)). Uses: a context whose cells do not fit one card (1,048,576 positions
with fp16 cells), or two 16 GB cards for the pack.

## Chat

The dialect (`serve/models/museglimmer.py`) renders the checkpoint's template, its `Current date` line included, except that
`<|`, `<image>` and `<video>` inside a text stay as written (the template puts a space in them). A reply
is addressed: `<|start|>assistant to=self<|message|>` holds reasoning, `to=user` the answer, `to=commentary` an update,
and `to=NAME` a call of tool NAME written as `<atem:function_calls>`, `<atem:invoke name="...">` and
`<atem:parameter name="...">` blocks; the parser turns them into JSON arguments, a parameter the tool's schema types as
other than a string read as JSON. The schema of a `json_schema` response format is stated in the system message, as the template
writes it. Reasoning effort `low`, `medium`, `high` and `xhigh` (8, 32, 256 and 512 in the template); `max`
is `xhigh`, `none` and `minimal` are `low`, and a number picks the nearest.

## Quality

Against Meta's BF16 model over [quality suite v2](../precision/quality-suite.md) (417 conversations, 322,164 assistant
rows, `--kv int8`, decode): mean KLD 0.0493, top-1 agreement 93.09% (`--kv nvfp4`: 0.0538, 92.74%); the prompt path's rows and the per-kind numbers are on
the [precision](../precision/museglimmer.md) page.

## Speed

`basalt-bench`, `--kv int8`, `--seed 1`, one RTX 5090 at 400 W, each row a cold engine (the mean of two runs). Decode, one
request at a time, tok/s (the fixtures are `conv`, `struct` and `prose`):

| Drafter | Conversation | Structured output | Prose |
| --- | ---: | ---: | ---: |
| off (`--spec 0`) | 91 | 89 | 90 |
| DFlash 2 (`--spec 16`, the default) | 292 | 999 | 199 |

The drafter's acceptance on the three: 22% of the drafts in conversation, 97% in structured output, 13% in prose, about 15
drafts a window.

Prompt read, tok/s (`-p`):

| Prompt | 2K | 4K | 8K | 16K | 32K | 64K | 128K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tok/s | 9,637 | 11,715 | 10,964 | 10,268 | 9,154 | 7,409 | 5,295 |

Several requests at once (`--slots`, `tools/batch_identity.py`: each slot decodes 256 tokens of one of the three fixtures,
all slots together), tok/s of all of them; every slot's tokens are the ones it decodes alone:

| Requests | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| drafter on (`--spec 16`) | 236 | 388 | 476 | 635 | 921 | 1,276 | 1,545 |
| drafter off (`--spec 0`) | 90 | 176 | 336 | 620 | 985 | 1,277 | 1,433 |

The drafter pays most where its drafts are taken: structured output accepts nearly every draft, conversation about one in
five, prose about one in eight. From 8 requests on the drafter adds little: the two stay within 8% of each other.

## Not supported

- `--gpu-mode peer`: a dense model has no experts to lend; it runs split.
