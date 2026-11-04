# Muse Glimmer: compile plans locally (Windows, RTX 5070 Ti)

`compile_plan(narration)` normally asks Muse Spark (paid, budgeted). With
`ASSEMVIO_COMPILER=glimmer` it asks Muse Glimmer, Meta's open-weight model
(Apache-2.0), through a local Ollama instead: free, offline, slower. The answer
gets the same schema check and board check (`Plan.from_dict`) as Spark's
(`assemvio/glimmer.py`, `assemvio/compile_text.py`).

**Measured:** Offline plan compile with Muse Glimmer 30B (Ollama, 4-bit, RTX 5070 Ti laptop): plan
validated; 102 s and 92.9 s at ~6 tok/s (measured Nov 2 on branch glimmer-run, before merge).
The sizes below come from Ollama's listing. The "Expected speed" row and the 16 GB figure are pre-run
estimates from memory bandwidth, kept for comparison.

## The numbers

| | |
|---|---|
| Model tag | `muse-glimmer:30b-q4_K_M` (Q4_K_M GGUF, 27.9B params per Ollama's listing) |
| Download | ~17 GB weights + ~1.4 GB vision projector |
| Ollama | 0.32.7 or newer (the first version with Muse Glimmer) |
| VRAM | 12 GB: does **not** fit. Partial offload: about 10 GB on the GPU, the other ~7 GB on the CPU |
| System RAM | the CPU share (~7 GB) + Windows: **free at least 8 GB before you start** |
| Expected speed | **~4 to 7 tok/s** at 12 GB (estimate). A plan reply is ~150 to 300 tokens, so ~30 to 75 s, plus a 10 to 30 s first load |

Why so slow: every token reads all the weights. The ~10 GB on the GPU take about
11 ms, but the ~7 GB in system RAM take about 100 to 150 ms over DDR5. The CPU
share sets the pace. For a one-time compile that's fine. It's too slow for anything live.

Check your card: a stock RTX 5070 Ti has **16 GB** (the RTX 5070 has 12 GB).
Look in Task Manager → Performance → GPU → "Dedicated GPU memory". At 16 GB,
about 14 GB fits on the GPU, and the estimate rises to roughly 15 to 25 tok/s.

## Setup (PowerShell)

1. **Free memory first.** Close Chrome, games, and other apps that use the GPU. Task Manager →
   Performance → Memory should show **Available ≥ 8 GB**, and GPU dedicated memory
   should be nearly empty. If RAM runs short, Windows pages to disk and speed drops
   to under 1 tok/s.
2. **Install Ollama for Windows** (0.32.7+) from ollama.com, then check:
   ```
   ollama --version
   ```
3. **Pull the model** (~18 GB, once):
   ```
   ollama pull muse-glimmer:30b-q4_K_M
   ```
4. **Partial offload.** Ollama picks how many layers go on the GPU by itself. Leave
   that alone first, run step 6, then look at the split:
   ```
   ollama ps
   ```
   The PROCESSOR column shows something like `40%/60% CPU/GPU`. To set it by hand,
   find the layer count (`block_count`) with `ollama show muse-glimmer:30b-q4_K_M`,
   start with about `block_count × 10 / 17`, and raise it until Ollama runs out of
   memory, then go back one:
   ```
   $env:ASSEMVIO_GLIMMER_GPU_LAYERS = "36"
   ```
   (36 is an example. Use your own count.) Too many layers and Ollama fails or
   spills into shared GPU memory, which is slower than the CPU.
5. **Select Glimmer** for this shell:
   ```
   $env:ASSEMVIO_COMPILER = "glimmer"
   ```
   Optional: `$env:ASSEMVIO_GLIMMER_MODEL` (another tag), `$env:ASSEMVIO_OLLAMA_URL`
   (default `http://localhost:11434`).
6. **Compile once and measure:**
   ```
   python -c "from assemvio.board import Board; from assemvio.glimmer import make_ask; from assemvio.compile_text import compile_plan; a = make_ask(); import time; t = time.time(); print(compile_plan('First the red wire goes into terminal 2. Then blue into terminal 3.', Board.load('config/board_paper.json'), ask=a)); print(round(time.time() - t, 1), 's')"
   ```
   Run it twice. The second run skips the model load. `Reply.tok_per_s` (Ollama's
   `eval_count / eval_duration`) gives the real generation speed. Put the measured
   tok/s and seconds in the table above.

## Notes

- `ASSEMVIO_GLIMMER_THINK` (default `low`) goes to Ollama's `think` field: `low`, `medium` or `high` (a level the model lists in `ollama show`; an unknown one falls back to the model's default), `true`/`false`, or `default` to send nothing. Less thinking means fewer tokens before the plan. Not verified on Muse Glimmer.
- Temperature is 0: the same narration gives the same plan.
- `json_schema` goes to Ollama's `format`, so the model's output is constrained to
  the plan schema. compile_plan still validates it, since the schema doesn't know the board.
- Text only. The compiler sends no image, and an image is refused rather than dropped.
- The 1.4 GB vision projector may still be loaded and take VRAM. Check `ollama ps`. (Not verified.)
- If Ollama isn't running, the error says to start it with `ollama serve`.
