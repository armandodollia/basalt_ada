# Community runs

[Basalt-Ada's community runs](community/runs/) use the [same preset](community/preset.json).
Each run is one file under `docs/community/runs/<model>/<id>.json`.
The [upstream table](https://basaltllm.com/community/) is maintained separately.

## Add your run

1. Free the GPUs and stop any running Basalt server. Replace `PACK` with the path to your model
   and `NAME` with your public handle (one word, up to 40 characters). From the repository root, run
   `basalt-bench --community --model PACK --submitter NAME --community-dir docs/community`.
   The bench starts its own engine, prints the row and saves it under `docs/community/runs/`.
   Without `--community-dir`, it looks for the checkout used to build the binary. If that directory
   is missing, as it often is with a release binary, the bench prints the row without saving it.
2. Use an `sm_89` main GPU as described in the [requirements](../README.md#requirements).
   To select a single card, append `--gpu 0` for card 0. For a supported peer setup, list the main
   card first. For example, append `--gpu 1,0 --gpu-mode peer` for card 1 as the main GPU and
   card 0 as its peer. Use the device indices visible to CUDA.
   The optional `-DPEER_AMPERE=ON` build flag enables supported older cards as expert-tier peers only.
3. Review the generated file. For example, [Mistral 5 Nano runs](community/runs/mistral-5-nano/)
   use the model name `Mistral-5-Nano`. You may add a `notes` field (up to 200 characters).
   If you repeat a setup, the bench updates the same file and preserves its notes.
   To write elsewhere, replace `docs/community` with the directory containing `runs/`.
4. Run `python3 tools/check_benchmarks.py docs/community` from the repository root.
   Submit only the generated row in a [community benchmark pull request](../.github/PULL_REQUEST_TEMPLATE.md).

The row records the executable version and commit, the model name reported by the engine,
the weight format (`quant`) and the KV cache format (`kv`). The bench chooses `int8` when the
model supports it, otherwise the model's community KV format if available, or its default.
Compare rows for the same model.

You need enough free RAM that no expert is read from the SSD; the bench checks this and refuses to print a row otherwise. The 27B has no experts: the bench instead refuses a row if any of its weights sit in host RAM; its token embedding, which the engine keeps in page-locked RAM by design, and the `--vision dynamic` encoder, which waits in RAM and loads per request, do not count.

Optional fields, recorded by `--community` before the engine starts (`basalt-bench --hardware` prints them alone):

- `cpu`: the processor and its physical core count, e.g. "AMD Ryzen 9 9950X, 16 cores".
- `ram_gbps`: host RAM read speed in GB/s, one thread per physical core streaming a 2 GiB buffer, best of several passes.
- per GPU, `pcie`: the link as the driver reports it, e.g. "5.0 x16": the maximum generation (the current one drops at idle) and the current width (the maximum width is the card's, not the slot's, so a slot shared between two cards reads x8).
- per GPU, `h2d_gbps`: pinned host-to-device copy speed in GB/s, best of several 256 MiB copies.

After each measured benchmark request, `--community` samples the SM and memory clocks of the engine's GPUs. The row's optional per-GPU `sm_mhz` and `mem_mhz` report the highest positive reading of each clock (MHz); a field is omitted when it was never observed.

Optional fields, recorded by `--community` from the same three decode requests (older rows lack them; `decode_tps` keeps its meaning, so old and new rows compare):

- `decode_conv_tps`, `decode_struct_tps`, `decode_prose_tps`: that fixture's generated tokens over its decode time. `decode_tps` stays the sum of the three fixtures' tokens over the sum of their decode times (token-weighted, not the mean of these three).
- `accept_conv_pct`, `accept_struct_pct`, `accept_prose_pct`: draft tokens the model accepted over draft tokens it offered, in percent, and `draft_len_conv`, `draft_len_struct`, `draft_len_prose`: the mean number of draft tokens offered per decode window. Both are left out for a fixture the model did not draft in.
- `engine_args`: the arguments the preset passed the engine, without the model path (at most 300 characters).

After editing the notes, run `python3 tools/check_benchmarks.py --fix docs/community` to format and validate the rows. Check the diff before committing.

One run per setup: the checker refuses two files whose rows have the same submitter (ASCII letters compared without case), model, quant, every GPU (name, VRAM, power limit, in that order), CPU, RAM size and system. A field one of the two rows lacks counts as matching, so rows from before a field existed still match. The KV format is not compared. To change a run, change its file (`--community` overwrites it itself); do not add another.

The file's place says which run it is. The folder is the model's name in ASCII lower case (`qwen3.8-flash-next`) and the file name is the run's id, the first 12 hex digits of the SHA-256 of the setup above taken as exact values: the submitter in lower case, model, quant, CPU, RAM size, system and every GPU's name, VRAM and power limit. The text hashed is the compact JSON array `[submitter, model, quant, cpu, ram_gib, os, [[gpu name, vram_gib, power_w], ...]]` with the numbers as whole numbers and a missing CPU as `""`; `row_id` in `tools/check_benchmarks.py` spells it out and `basalt-bench` computes the same id. The same submitter and setup always give the same file, so a new run overwrites your own, and no file name holds a user name. The checker refuses a file whose name or folder does not match its content.
