# The local language model (Windows, PowerShell)

Assemvio uses one language model for three jobs: turning an expert's narration into a plan, answering a worker's
typed question about the last look, and the two sentences on a shift report. It runs on this computer through
[Ollama](https://ollama.com). No camera image and no text leaves the machine, and there is no API key.

It never decides a verdict. Its plan passes the same schema and board checks as a hand-written one
(`assemvio/compile_text.py`), and its answers go through `answer.guard`. Without it, checks still work: learn mode
saves a camera-only plan and questions are answered "not sure".

| | |
|---|---|
| Default model | `qwen3.5:9b` ([Qwen3.5 9B](https://huggingface.co/Qwen/Qwen3.5-9B)) |
| Licence | Apache-2.0 |
| Reads images | yes; needed for questions about what is in the picture |
| Download | about 6.6 GB |

**First run on the Assemvio laptop (Dec 22, 2026, Ollama 0.40.14):** the first call took 131 s, later answers 2.6 to
5.1 s. All four answers were correct. Both compiled plans were wrong: the model marked the wire steps "human" and
placed nothing. `compile_text.place_wire_steps` now corrects that in code. It has not been re-run on the model since.

`assemvio-mentor` loads the model in the background when it starts. Wait for "language model ready" in the terminal
before asking a question or pressing L: until then a question holds up the wire checks queued behind it.

## Setup

1. Install Ollama for Windows from ollama.com.
2. Download the model, once:
   ```
   ollama pull qwen3.5:9b
   ```
3. Check it:
   ```
   python scripts/compile_once.py   # one narration to a plan; fails if it is not the job narrated
   python scripts/llm_check.py      # the plan plus four questions, one of which needs the picture
   ```

## Settings (`.env` or the shell; all optional)

| Name | What it does | Default |
|---|---|---|
| `ASSEMVIO_LLM_MODEL` | Any other Ollama model tag | `qwen3.5:9b` |
| `ASSEMVIO_OLLAMA_URL` | Where Ollama listens | `http://localhost:11434` |
| `ASSEMVIO_LLM_GPU_LAYERS` | Layers on the GPU (`num_gpu`), if the model doesn't fit | Ollama's choice |
| `ASSEMVIO_LLM_THINK` | `off`, `on`, `low`, `medium`, `high`, or `default` (the model decides) | `off` |

A computer without internet access needs the model copied over: pull it on another machine and copy Ollama's
`models` folder.
