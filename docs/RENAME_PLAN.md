# Rename plan: Knowforge → Assemvio

Inventory taken on `origin/main` (f2e0e67) before the rename. Goal: zero behaviour change.

## Tracked paths containing the name (34)

```
knowforge/__init__.py
knowforge/answer.py
knowforge/block.py
knowforge/board.py
knowforge/budget.py
knowforge/colour.py
knowforge/compile.py
knowforge/compile_text.py
knowforge/crosscheck.py
knowforge/gate.py
knowforge/glimmer.py
knowforge/hcache.py
knowforge/judge.py
knowforge/loop.py
knowforge/mentor.py
knowforge/normalize.py
knowforge/observe.py
knowforge/perceive.py
knowforge/plan.py
knowforge/shift_report.py
knowforge/spark.py
knowforge/tts_piper.py
knowforge/verifier.py
knowforge/voice/README.md
knowforge/voice/__init__.py
knowforge/voice/api.py
knowforge/voice/audio.py
knowforge/voice/client.py
knowforge/voice/config.py
knowforge/voice/cue.py
knowforge/voice/mic_state.py
knowforge/voice/record.py
knowforge/voice/schema.py
knowforge/voice/tts.py
```

## Content hits: `git grep -n -i knowforge` (226)

```
.gitignore:7:KNOWFORGE.md
CLAUDE.md:1:# Knowforge: project context for the coding agent
CLAUDE.md:11:Read this whole file before doing anything. Everything here is decided unless it is under "Open items." This repo will be **public**, so this file holds no keys, emails, or account details. The longer handoff brief (`KNOWFORGE.md`) stays local and gitignored.
CLAUDE.md:17:**Knowforge: show it once, and your new hire builds it right.** An expert assembles a job once while talking. Knowforge turns the recording into an approved, executable step plan. A new hire then builds with a voice in their ear while the camera checks every part, slot, and orientation, catches mistakes before they're buried, and says "not sure" instead of guessing.
CLAUDE.md:39:- **Before every push:** `git status`; confirm `.env`, `KNOWFORGE.md`, `frames/`, and `eval/recordings/` are not tracked.
CLAUDE.md:83:knowforge/
config/terminal_block.json:2:  "_note": "The green pluggable terminal block (knowforge/block.py). pitch_mm: 0.2 in. hole1_mm: from the full-depth body's front corner (p0) to hole 1; minimax fit over 60 SAM wire ends with known holes in 40 frames (Oct 28, Oct 29 before and after the block moved): worst margin 1.01 mm. body_length_mm: full-depth body, no end piece, no latch (42.5-44.0 measured in every frame). latch_mm: the narrow latch tab past the body (4.5-5.7 measured). hsv/close/area: set from the 10 Oct 28 frames; tune on new light.",
docs/GLIMMER.md:4:`KNOWFORGE_COMPILER=glimmer` it asks Muse Glimmer, Meta's open-weight model
docs/GLIMMER.md:7:(`knowforge/glimmer.py`, `knowforge/compile_text.py`).
docs/GLIMMER.md:56:   $env:KNOWFORGE_GLIMMER_GPU_LAYERS = "36"
docs/GLIMMER.md:62:   $env:KNOWFORGE_COMPILER = "glimmer"
docs/GLIMMER.md:64:   Optional: `$env:KNOWFORGE_GLIMMER_MODEL` (another tag), `$env:KNOWFORGE_OLLAMA_URL`
docs/GLIMMER.md:68:   python -c "from knowforge.board import Board; from knowforge.glimmer import make_ask; from knowforge.compile_text import compile_plan; a = make_ask(); import time; t = time.time(); print(compile_plan('First the red wire goes into terminal 2. Then blue into terminal 3.', Board.load('config/board_paper.json'), ask=a)); print(round(time.time() - t, 1), 's')"
docs/OVERNIGHT.md:12:| 2 | Muse Spark 1.3 (Standard) client, `knowforge/spark.py` | **done**, built from the docs (URLs below) |
docs/OVERNIGHT.md:37:3. **The colour witness (`knowforge/colour.py`)** sees red, blue and yellow only.
docs/OVERNIGHT.md:42:4. **What the cross-check does (`knowforge/crosscheck.py`).** If SAM and colour agree, the verdict comes straight from that one frame: a mismatch is FAIL in **one look**, an empty slot is INCOMPLETE, otherwise PASS. If they disagree, it's VERIFYING, which triggers the one recheck per press. `StepVerifier` (the belief tracker) is unchanged and still used by `loop.py`.
docs/OVERNIGHT.md:116:cd C:\Users\dang\knowforge
docs/OVERNIGHT.md:120:git worktree remove "C:\Users\dang\AppData\Local\Temp\claude\C--Users-dang-knowforge\dff35858-f46f-4309-a09f-e168cf3b54d0\scratchpad\voice-drop-review"
knowforge/__init__.py:1:"""Knowforge: show it once, and your new hire builds it right."""
knowforge/answer.py:14:log = logging.getLogger("knowforge.answer")
knowforge/compile_text.py:80:        ask = compiler_ask()   # KNOWFORGE_COMPILER=glimmer|spark, default spark
knowforge/glimmer.py:3:    KNOWFORGE_COMPILER=glimmer   compile_plan asks the local model (free, offline, slower)
knowforge/glimmer.py:4:    KNOWFORGE_COMPILER=spark     (default) compile_plan asks Muse Spark (paid, budgeted)
knowforge/glimmer.py:18:COMPILER_ENV = "KNOWFORGE_COMPILER"
knowforge/glimmer.py:19:URL = os.environ.get("KNOWFORGE_OLLAMA_URL", "http://localhost:11434") + "/api/chat"
knowforge/glimmer.py:38:        self.model = model or os.environ.get("KNOWFORGE_GLIMMER_MODEL", DEFAULT_MODEL)
knowforge/glimmer.py:39:        env_layers = os.environ.get("KNOWFORGE_GLIMMER_GPU_LAYERS")
knowforge/glimmer.py:79:    """The ask compile_plan uses when none is passed: KNOWFORGE_COMPILER=glimmer|spark (default spark)."""
knowforge/mentor.py:32:log = logging.getLogger("knowforge.mentor")
knowforge/shift_report.py:22:log = logging.getLogger("knowforge.shift_report")
knowforge/spark.py:35:log = logging.getLogger("knowforge.spark")
knowforge/tts_piper.py:6:No model file (KNOWFORGE_PIPER_MODEL, else voices/en_US-lessac-medium.onnx with its .onnx.json beside it), no
knowforge/tts_piper.py:8:voice. Same contract as knowforge.voice.speak: blocks until done, mutes the mic meanwhile, never raises.
knowforge/tts_piper.py:10:Check its license (MODEL_CARD) and fill the voice license field in knowforge/voice/README.md before a demo.
knowforge/tts_piper.py:22:log = logging.getLogger("knowforge.voice")
knowforge/tts_piper.py:25:MODEL_ENV = "KNOWFORGE_PIPER_MODEL"
knowforge/tts_piper.py:117:    """The drop-in for knowforge.voice.speak."""
knowforge/voice/README.md:1:# knowforge/voice
knowforge/voice/README.md:3:The ears and mouth of Knowforge: push-to-talk listening, spoken replies, and
knowforge/voice/README.md:7:from knowforge import voice
knowforge/voice/README.md:36:## Piper voice (knowforge/tts_piper.py)
knowforge/voice/README.md:45:Or set `KNOWFORGE_PIPER_MODEL` to any `.onnx` voice (its `.onnx.json` beside it). `voices/` is gitignored.
knowforge/voice/README.md:66:| Stop at `MAX_API_CALLS` | `client.py` + `knowforge/budget.py`: counted per day in the ledger shared with SAM (`cache/sam/calls.json`), thread-safe |
knowforge/voice/README.md:98:knowforge/voice/
knowforge/voice/__init__.py:1:"""knowforge.voice: the ears and mouth of Knowforge.
knowforge/voice/__init__.py:3:    from knowforge import voice
knowforge/voice/__init__.py:9:See docs/VOICE_SPEC.md for the contract and knowforge/voice/README.md for setup.
knowforge/voice/api.py:24:log = logging.getLogger("knowforge.voice")
knowforge/voice/client.py:5:  * Calls are counted per day in the ledger shared with every paid client (knowforge/budget.py);
knowforge/voice/client.py:39:log = logging.getLogger("knowforge.voice")
knowforge/voice/config.py:1:"""Settings for knowforge.voice.
knowforge/voice/config.py:25:log = logging.getLogger("knowforge.voice")
knowforge/voice/config.py:38:# knowforge/voice/config.py -> repo root is two levels above the package dir.
knowforge/voice/config.py:86:    ledger: Path = LEDGER  # the daily call count shared with every other paid client (knowforge/budget.py)
knowforge/voice/cue.py:13:log = logging.getLogger("knowforge.voice")
knowforge/voice/record.py:26:log = logging.getLogger("knowforge.voice")
knowforge/voice/tts.py:22:log = logging.getLogger("knowforge.voice")
requirements.txt:6:# Meta's parser for SAM 3.1 Responses output (record markup, base85 masks): knowforge/perceive.py
requirements.txt:8:# knowforge/voice: mic capture (PortAudio), hold-SPACE key listener, offline TTS (SAPI5 on Windows)
requirements.txt:12:# knowforge/tts_piper.py: local neural TTS (GPL-3.0). Voice models go in voices/ (gitignored), each with its own license
scripts/blind_eval.py:8:Knowforge said (PASS, FAIL, UNKNOWN, VERIFYING, INCOMPLETE). time_s: seconds the placement took.
scripts/camera_settings.py:173:    from knowforge.board import Board
scripts/check_rig.py:25:from knowforge.board import ARUCO_DICT, Board  # noqa: E402
scripts/check_rig.py:26:from knowforge.hcache import HomographyCache  # noqa: E402
scripts/check_rig.py:27:from knowforge.normalize import PAPER_PATCH_MM, PaperNormalizer, warp_board  # noqa: E402
scripts/make_markers.py:21:from knowforge.board import ARUCO_DICT, Board  # noqa: E402
scripts/make_markers.py:76:    _text(img, f"Knowforge board markers  |  DICT_4X4_50, ids 0-3  |  marker {size_mm:g} mm",
scripts/make_paper_board.py:20:from knowforge.board import ARUCO_DICT  # noqa: E402
scripts/make_paper_board.py:97:    _text(img, "Knowforge paper board", *_px(0, -22), scale=1.4)
scripts/mentor_demo.py:7:frame that is still for 1 s, shows all four markers and has no hand goes to SAM 3.1 (knowforge/mentor.py's
scripts/mentor_demo.py:25:from knowforge.block import Block  # noqa: E402
scripts/mentor_demo.py:26:from knowforge.colour import colour_observation  # noqa: E402
scripts/mentor_demo.py:27:from knowforge.crosscheck import Look  # noqa: E402
scripts/mentor_demo.py:28:from knowforge.board import Board  # noqa: E402
scripts/mentor_demo.py:29:from knowforge.budget import BUDGET_ENV, DailyBudget  # noqa: E402
scripts/mentor_demo.py:30:from knowforge.mentor import Mentor, ViewGate  # noqa: E402
scripts/mentor_demo.py:31:from knowforge.plan import Plan  # noqa: E402
scripts/mentor_demo.py:38:log = logging.getLogger("knowforge.mentor")
scripts/mentor_demo.py:159:    from knowforge.tts_piper import speak   # Piper if voices/ has a model, else the pyttsx3 voice
scripts/mentor_demo.py:160:    from knowforge.voice.cue import prewarm, tick
scripts/mentor_demo.py:190:        return run(cap, ViewGate(board, block), mentor, show=lambda img: cv2.imshow("Knowforge mentor", img),
scripts/perceive_photo.py:13:(knowforge/block.py, no SAM call); take the wire end nearest the block's front edge (observe.wire_ends); it
scripts/perceive_photo.py:29:from knowforge.block import Block, BlockUnsure, assign, find_block  # noqa: E402
scripts/perceive_photo.py:30:from knowforge.board import Board  # noqa: E402
scripts/perceive_photo.py:31:from knowforge.normalize import normalize_paper, warp_board  # noqa: E402
scripts/perceive_photo.py:32:from knowforge.observe import (Observation, Seen, axis_projection, classify_color, is_wire,  # noqa: E402
scripts/perceive_photo.py:34:from knowforge.perceive import PROMPTS, PerceiveError, save_overlay, segment  # noqa: E402
scripts/perceive_photo.py:35:from knowforge.budget import BudgetExceeded  # noqa: E402
scripts/perceive_photo.py:75:    block hole nearest that end along the block axis (knowforge/block.assign), if the end is at most reach_mm
scripts/spark_check.py:40:    from knowforge.answer import guard, messages_for
scripts/spark_check.py:67:    from knowforge.answer import answer, build_context
scripts/spark_check.py:68:    from knowforge.block import Block
scripts/spark_check.py:69:    from knowforge.board import Board
scripts/spark_check.py:70:    from knowforge.colour import colour_observation
scripts/spark_check.py:71:    from knowforge.compile_text import compile_plan
scripts/spark_check.py:72:    from knowforge.crosscheck import Look
scripts/spark_check.py:73:    from knowforge.mentor import Mentor, View
scripts/spark_check.py:74:    from knowforge.plan import Plan
scripts/spark_check.py:75:    from knowforge.spark import SparkClient
scripts/tts_bench.py:15:from knowforge import tts_piper   # noqa: E402
scripts/tts_bench.py:42:        from knowforge.voice.tts import speak as old
scripts/voice_demo.py:21:from knowforge import voice  # noqa: E402
scripts/voice_demo.py:22:from knowforge.voice.api import get_client  # noqa: E402
tests/synth.py:4:from knowforge.board import Board
tests/synth.py:5:from knowforge.observe import Detection
tests/test_answer.py:1:"""knowforge/answer.py: Spark explains what the verifier decided; a guard keeps it to what was seen or planned."""
tests/test_answer.py:8:from knowforge.answer import NOT_SURE, SYSTEM, answer, build_context, guard
tests/test_answer.py:9:from knowforge.budget import BudgetExceeded
tests/test_answer.py:10:from knowforge.crosscheck import Look
tests/test_answer.py:11:from knowforge.observe import Observation, Seen
tests/test_answer.py:12:from knowforge.plan import Placement, Step
tests/test_answer.py:13:from knowforge.spark import SparkError
tests/test_answer.py:14:from knowforge.verifier import Verdict
tests/test_block.py:1:"""knowforge/block.py: the terminal block's pose from its green color, and wires assigned to its holes."""
tests/test_block.py:8:from knowforge.block import Block, BlockPose, assign, find_block
tests/test_block.py:9:from knowforge.board import Board
tests/test_block.py:168:        from knowforge.normalize import normalize_paper, warp_board
tests/test_board.py:7:from knowforge.board import Board, estimate_homography, render_markers
tests/test_budget.py:1:"""The shared paid-call ledger: knowforge/budget.py."""
tests/test_budget.py:6:from knowforge.budget import BudgetExceeded, DailyBudget
tests/test_check_rig.py:7:from knowforge.board import Board
tests/test_check_rig_live.py:13:from knowforge.board import Board
tests/test_colour.py:1:"""knowforge/colour.py: wires found by HSV alone (no SAM), assigned to block holes, as SAM's second witness."""
tests/test_colour.py:8:from knowforge.block import Block, find_block
tests/test_colour.py:9:from knowforge.board import Board
tests/test_colour.py:10:from knowforge.colour import WIRE_COLOURS, colour_mask, colour_observation
tests/test_colour.py:11:from knowforge.observe import classify_color
tests/test_colour.py:120:        from knowforge.normalize import normalize_paper, warp_board
tests/test_colour.py:160:        from knowforge.block import assign
tests/test_colour.py:161:        from knowforge.crosscheck import disagreements
tests/test_colour.py:162:        from knowforge.normalize import normalize_paper, warp_board
tests/test_colour.py:163:        from knowforge.observe import Observation, Seen
tests/test_colour.py:198:        from knowforge.block import assign
tests/test_colour.py:199:        from knowforge.crosscheck import disagreements
tests/test_colour.py:200:        from knowforge.normalize import normalize_paper, warp_board
tests/test_colour.py:201:        from knowforge.observe import Observation, Seen
tests/test_compile.py:4:from knowforge.compile import compile_plan
tests/test_compile.py:5:from knowforge.observe import Observation, Seen, observe
tests/test_compile.py:6:from knowforge.plan import Plan, PlanError
tests/test_compile.py:7:from knowforge.verifier import StepVerifier
tests/test_compile_text.py:1:"""knowforge/compile_text.py: expert narration -> plan JSON (plan_example.json format), schema-checked."""
tests/test_compile_text.py:7:from knowforge.board import Board
tests/test_compile_text.py:8:from knowforge.compile_text import PLAN_SCHEMA, SYSTEM, CompileError, check_schema, compile_plan
tests/test_compile_text.py:9:from knowforge.plan import PlanError
tests/test_crosscheck.py:1:"""knowforge/crosscheck.py: one SAM look + the colour witness on the same frame decide a step."""
tests/test_crosscheck.py:4:from knowforge.crosscheck import CrossCheckVerifier, Look, disagreements, merged
tests/test_crosscheck.py:5:from knowforge.observe import Observation, Seen
tests/test_crosscheck.py:6:from knowforge.plan import Plan
tests/test_cue.py:1:"""knowforge/voice/cue.py: the short tick that marks a SAM look, played without blocking."""
tests/test_cue.py:6:from knowforge.voice import cue
tests/test_cue.py:51:        with self.assertLogs("knowforge.voice", level="WARNING"):
tests/test_edge_width.py:12:from knowforge.board import Board
tests/test_gate.py:5:from knowforge.gate import ChangeGate
tests/test_glimmer.py:1:"""knowforge/glimmer.py: Muse Glimmer through a local Ollama, for compile_plan. Fake HTTP: no Ollama, no model."""
tests/test_glimmer.py:11:from knowforge import glimmer
tests/test_glimmer.py:12:from knowforge.board import Board
tests/test_glimmer.py:13:from knowforge.compile_text import PLAN_SCHEMA, compile_plan
tests/test_glimmer.py:14:from knowforge.plan import PlanError
tests/test_glimmer.py:84:        from knowforge import spark
tests/test_hcache.py:8:from knowforge.board import Board
tests/test_hcache.py:9:from knowforge.hcache import MAX_ZONE_SHIFT_MM, HomographyCache, zone_shift_mm
tests/test_judge.py:6:from knowforge.gate import ChangeGate
tests/test_judge.py:7:from knowforge.judge import Judge
tests/test_judge.py:8:from knowforge.loop import CheckLoop
tests/test_judge.py:9:from knowforge.observe import Observation, Seen
tests/test_judge.py:10:from knowforge.plan import Plan
tests/test_judge.py:11:from knowforge.verifier import StepVerifier
tests/test_loop.py:6:from knowforge.gate import ChangeGate
tests/test_loop.py:7:from knowforge.loop import CheckLoop
tests/test_loop.py:8:from knowforge.plan import Plan
tests/test_loop.py:9:from knowforge.verifier import StepVerifier
tests/test_make_markers.py:11:from knowforge.board import ARUCO_DICT, Board
tests/test_make_paper_board.py:9:from knowforge.board import Board, estimate_homography
tests/test_make_paper_board.py:10:from knowforge.observe import Detection, observe
tests/test_mentor.py:12:from knowforge.board import Board
tests/test_mentor.py:13:from knowforge.block import BlockUnsure
tests/test_mentor.py:14:from knowforge.budget import BudgetExceeded
tests/test_mentor.py:15:from knowforge.crosscheck import Look
tests/test_mentor.py:16:from knowforge.mentor import Mentor, Stillness, View, ViewGate, find_board, say_instruction
tests/test_mentor.py:17:from knowforge.observe import Observation, Seen
tests/test_mentor.py:18:from knowforge.plan import Plan
tests/test_mentor.py:19:from knowforge.verifier import Verdict
tests/test_mentor_demo.py:6:from knowforge.mentor import View
tests/test_mentor_demo.py:89:        from knowforge.block import Block, BlockPose
tests/test_normalize.py:7:from knowforge.board import Board
tests/test_normalize.py:8:from knowforge.normalize import (PAPER_PATCH_MM, PAPER_TARGET, PaperNormalizer, normalize_paper, paper_gains,
tests/test_observe.py:3:from knowforge.observe import observe
tests/test_observe_wires.py:9:from knowforge.board import Board
tests/test_observe_wires.py:10:from knowforge.observe import classify_color, observe
tests/test_perceive.py:14:from knowforge import perceive
tests/test_perceive.py:15:from knowforge.observe import Detection
tests/test_perceive.py:16:from knowforge.perceive import DailyBudget, PerceiveError, SamClient
tests/test_perceive.py:17:from knowforge.budget import BudgetExceeded
tests/test_perceive_photo.py:10:from knowforge.block import Block, BlockPose
tests/test_perceive_photo.py:11:from knowforge.board import Board
tests/test_perceive_photo.py:12:from knowforge.observe import Detection
tests/test_perceive_photo.py:51:        from knowforge import observe
tests/test_perceive_photo.py:253:        from knowforge import normalize
tests/test_plan.py:4:from knowforge.board import Board
tests/test_plan.py:5:from knowforge.plan import Plan, PlanError
tests/test_polarity.py:5:from knowforge.observe import Observation, Seen, observe
tests/test_polarity.py:6:from knowforge.plan import Plan
tests/test_polarity.py:7:from knowforge.verifier import StepVerifier
tests/test_shift_report.py:1:"""knowforge/shift_report.py: numbers from code, one Spark call for prose, guarded. Fake Spark only."""
tests/test_shift_report.py:8:from knowforge import shift_report as sr
tests/test_spark.py:1:"""knowforge/spark.py: Muse Spark 1.3 (Standard) over Chat Completions, offline with a fake post()."""
tests/test_spark.py:10:from knowforge.budget import BudgetExceeded
tests/test_spark.py:11:from knowforge.spark import MAX_CALLS, MODEL, URL, SparkClient, SparkError
tests/test_spark.py:169:        with self.assertLogs("knowforge.spark", level="INFO") as logs:
tests/test_spark.py:179:        with self.assertLogs("knowforge.spark", level="INFO") as logs:
tests/test_tts_piper.py:1:"""knowforge/tts_piper.py: Piper behind speak(text), with the old voice as fallback. Fake voice and player: no
tests/test_tts_piper.py:9:from knowforge import tts_piper
tests/test_tts_piper.py:10:from knowforge.voice import mic_state
tests/test_verifier.py:3:from knowforge.observe import Observation, Seen
tests/test_verifier.py:4:from knowforge.plan import Plan
tests/test_verifier.py:5:from knowforge.verifier import StepVerifier
tests/test_voice.py:1:"""Offline tests for knowforge.voice. No API calls, no mic, no speakers.
tests/test_voice.py:29:from knowforge.budget import DailyBudget
tests/test_voice.py:30:from knowforge.voice import api, audio, mic_state, record, tts
tests/test_voice.py:31:from knowforge.voice.client import (
tests/test_voice.py:37:from knowforge.voice.config import VoiceConfig, load_config, parse_env_file
tests/test_voice.py:38:from knowforge.voice.schema import Transcript, Utterance
tests/test_voice.py:44:logging.getLogger("knowforge.voice").addHandler(logging.NullHandler())
tests/test_voice.py:387:        with self.assertLogs("knowforge.voice", level="DEBUG") as logs:
tests/test_voice.py:443:        with self.assertLogs("knowforge.voice", level="ERROR"):  # the traceback is logged, not raised
tests/test_voice.py:572:        with self.assertLogs("knowforge.voice", level="ERROR"):
```
