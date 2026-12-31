# Dory2 on Vulkan (RDNA2)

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
