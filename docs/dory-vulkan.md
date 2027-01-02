# Dory2 on Vulkan (RDNA2)

License and provenance references for the Dori 2.0 package are in
[dory-distribution.md](dory-distribution.md).

`GGML_VK_DORY_STABLE=1` enables experimental dispatch settings for short Dory2
verification batches on AMD RDNA2. Set it before starting the process. It is
disabled by default. Use a dedicated process: the backend matches operation
shapes, so other models with matching shapes can also be affected.

The option keeps 256-to-3072 adapter inputs unquantized for short matrix-vector
batches, uses the single-query KV partition for dense single-sequence GQA
(24 query heads, 8 KV heads, head size 128), and skips the single-row partial
RMS reduction after 3072-wide additions. Explicit MMVQ overrides take precedence.

Example in PowerShell, with a Vulkan build:

```powershell
$env:GGML_VK_DORY_STABLE = "1"
$env:LLAMA_DORY_SHARE_INPUT = "1"
.\llama-server.exe -m .\Dory2.0-4B-Q5_K_M.gguf -dev Vulkan0 -ngl 99 -np 1 -c 4096 -fa on -ctk f16 -ctv f16 --spec-dory-loops 1 --spec-draft-n-max 5
```

For faster scalar prefill on the RX 6600, also set
`$env:GGML_VK_DORY_PREFILL = "1"` before launching. This requires
`GGML_VK_DORY_STABLE=1`. It selects four rows instead of eight for dense
single-sequence 24:8 attention with 128-wide heads, at least 64 queries
and effective F16 keys and values. This includes Q8 caches converted
to F16 for attention. Small rounding differences can change greedy
continuations. Unset the prefill option and restart for the V26 dispatch.

For a direct reference, omit both `--spec-*` options and keep the same stability
setting. To revert, unset the environment variables and restart the server.

Tested on RX 6600 with Q5_K_M, `per_loop`, 2/3/4 target loops, greedy sampling
and a one-loop draft. Compare `return_tokens` IDs with `cache_prompt=false`,
`temperature=0`, `seed=42` and `ignore_eos=true`. Include generation limits
30, 32 and 128: changing the final batch length can change the greedy winner
when logits are close. One sensitive prompt (JSON string):

```json
"def fibonacci(n):\n    \"\"\"Return the first n Fibonacci numbers.\"\"\"\n    "
```

This setting can change direct output compared with the default backend.
It does not guarantee bitwise determinism or equivalence across devices,
drivers, context lengths or model quantizations.

## Adaptive draft length

Set `LLAMA_DORY_ADAPTIVE=2` before starting the server to try a wider
adaptive draft. With the example above it starts at four proposals, grows
to five after six consecutive fully accepted rounds, and returns to four
on rejection. Replay and shortened final batches do not update the policy.
The configured minimum and maximum still apply.

`LLAMA_DORY_ADAPTIVE=1` keeps the original policy, which starts at two
and can shrink to one. Unset the variable to use a fixed maximum.
Set `LLAMA_DORY_STATS=1` to log the proposed, accepted and next lengths.

## Experimental single-slot server options

`LLAMA_DORY_ALIGNED_CHECKPOINTS=1` places Dory2 text checkpoints on
microbatch boundaries. Use `--ctx-checkpoints 2 -b 2048 -ub 512` and
`cache_prompt=true` for a conversation with a long shared prefix. This
can reuse fewer tokens than the default checkpoint policy. It reduces
changes in prompt batching when restoring recurrent state. Only saved
prompt checkpoints are eligible. Live state after token-by-token generation
can differ from a fresh prompt evaluation even at a microbatch boundary.
If a local Auto request starts in Direct mode and is canceled during
prefill, the server can keep a completed aligned prompt batch for the next
request. Cancellation still waits for the current batch. No background
prefill is started by the server.

`LLAMA_DORY_AUTO=1` enables two heuristics for greedy Dory drafting:

- For text requests without token probabilities, skip drafting for prompts
  of at least 1024 tokens when the prompt is at least five times the positive
  generation limit. Use either no checkpoints or aligned checkpoints.
  To use this with prompt caching,
  enable aligned checkpoints, set `--cache-ram 0` and omit `--slot-save-path`.
  Keep the current mode when a matching checkpoint covers at least 1024
  tokens of the prompt. Changing modes discards the old prefix.
- For uncached text requests without token probabilities, switch to direct
  decoding after three restores in the last six completed draft rounds.
  The switch lasts until the request ends. This also applies when the local
  aligned cache is enabled and the prompt fits in one microbatch, including
  exactly 512 tokens with `-ub 512`.

The server does not infer a generation limit from the expected response
length. An unlimited request or a very large `max_tokens` value can prevent
the initial direct selection. A nonzero temperature disables both heuristics.
`Dory direct prefill` confirms an initial direct selection, while
`Dory direct after` indicates a switch during generation.

`LLAMA_DORY_ALIGN_KV=1` limits a draft so that verification stays inside
one 256-row KV block. This avoids changing the attention split for earlier
queries in the batch. Use with `GGML_VK_DORY_STABLE=1` and one slot.

These settings default to off. These thresholds were tested with Q5_K_M on
an RX 6600. Compare token IDs with your own direct baseline before relying
on the settings for a different workload.

## Manual regression checks

The following command starts local servers sequentially. Run it only on an
idle GPU. It requires Python 3, a Vulkan server built from the same sources
and a new output directory. In PowerShell:

```powershell
python scripts/dory-regression.py --server .\llama-server.exe --model .\Dory2.0-4B-Q5_K_M.gguf --out .\dory-results --long --batch 1024 --skip-standard --prefill 1
```

The script uses the same prefill setting for all servers, including uncached Direct.
`--prefill` overrides `GGML_VK_DORY_PREFILL` and defaults to `1` when the variable is unset.
Use `--prefill 0` with a separate output directory to test the V26 dispatch.
Each `*-command.json` records the selected setting.

The script compares greedy token IDs against uncached Direct at four loops.
It covers 511/512/513 and 1023/1024 tokens, regeneration, mode switches and
a rejection-heavy prompt. It checks fallback eligibility separately from
actual fallback. A different model may not trigger the rejection case.
`--long` adds three synthetic conversation turns with 1024 forced tokens
per answer, reusing the reference token history verbatim. It also checks
a continuation after generation ends on a 1024-token live state. It compares
aligned and standard checkpoints against full evaluation. Use `--batch 1024`
to change the logical batch size while keeping the microbatch at 512.
Remove `--skip-standard` to include the unaligned control, which can diverge
from the reference on Dory2. A mismatch in any enabled profile stops
the run; the raw responses, commands and logs remain in the output directory.

With `LLAMA_DORY_STATS=1`, `Dory route` reports the initial choice and
`watch_replay` flag. `Dory round` reports the original proposal count,
accepted proposals, verified tokens including the target token, replay
status and elapsed microseconds. The timer includes draft and verification
work plus any replay, before streaming or stop handling. Use these logs for
diagnosis; logging can affect throughput.
