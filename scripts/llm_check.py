"""Local language model check: 1 compile + 4 questions on 01_baseline, through the real Ollama.

    python scripts/llm_check.py [--colour-ab]

Run it once after installing or changing the model (docs/LOCAL_MODEL.md). Questions are asked against a plan
whose step 2 expects blue in T4 (the photo has it in T3), so the verifier says FAIL before the model is asked
anything. Everything runs on this computer. Exit 0 = every pass check held, 1 = one did not.
"""
import argparse
import json
import logging
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from assemvio.vision.llm_check import (BLOCK_COLOUR, NARRATION, QUESTIONS, Q_PLAN, colour_ab,  # noqa: E402
                                         colour_absent, same_job)


def parse(argv):
    ap = argparse.ArgumentParser(prog="llm_check.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("--colour-ab", action="store_true",
                    help="only the block-colour question, with and without the image (2 calls)")
    return ap.parse_args(argv)


def main(argv):
    args = parse(argv[1:])
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S")
    import cv2
    from assemvio.answer import answer, build_context
    from assemvio.block import Block
    from assemvio.board import Board
    from assemvio.colour import colour_observation
    from assemvio.compile_text import compile_plan
    from assemvio.crosscheck import Look
    from assemvio.mentor import Mentor, View
    from assemvio.plan import Plan
    from assemvio.local_llm import LocalModel
    from assemvio.vision.photo import SEG_PX_PER_MM, answer_crop, perceive

    board, block = Board.load(ROOT / "config" / "board_paper.json"), Block.load()
    client = LocalModel()
    print(f"model: {client.model}")
    replies = []

    def ask(messages, image=None, json_schema=None):
        r = client(messages, image=image, json_schema=json_schema)
        r.with_image = image is not None
        replies.append(r)
        return r

    print("\n== compile")
    plan, demo = None, json.loads((ROOT / "config" / "plan_demo.json").read_text())
    try:
        if args.colour_ab:
            print("(skipped: --colour-ab)")
        else:
            plan = compile_plan(NARRATION, board, ask=ask)
            print(json.dumps(plan, indent=1))
    except Exception as e:
        print(f"compile failed: {type(e).__name__}: {e}")

    print("\n== questions on 01_baseline")
    img = cv2.imread(str(ROOT / "test_photos" / "01_baseline.png"))

    def look(frame):
        obs, _, norm, pose = perceive(frame, board, block=block)
        return Look(obs, colour_observation(norm, pose, block, SEG_PX_PER_MM)[0],
                    answer_crop(norm, pose, block, SEG_PX_PER_MM))

    said = []
    m = Mentor(Plan.from_dict(Q_PLAN, board), perceive=look, speak=said.append,
               answer=lambda q, c, crop=None: answer(q, c, crop=crop, ask=ask))
    m.start()
    m._begin(1)
    m.key("n")
    m.frame(img, View(True, "clear"))
    print(f"verdict {m.last.state}: {said[-1]}")
    expected = {s: p.part for s, p in m.plan.expected_after(m.k).items()}
    context = build_context(m.step, expected, m.last_look, m.last)
    absent = colour_absent(context, BLOCK_COLOUR)
    print(f"block colour {BLOCK_COLOUR!r} in the JSON the model gets: {'absent' if absent else 'PRESENT (check invalid)'}")
    if args.colour_ab:
        rows = colour_ab(context, m.last_look.crop, ask)
        print(f"\n== colour A/B: {QUESTIONS[3]!r}")
        for row in rows:
            r = row["reply"]
            print(f"{row['label']}: the model {row['raw']!r} -> spoken {row['spoken']!r}\n"
                  f"   {r.latency_s:.2f} s, {r.prompt_tokens} prompt tokens, {r.tok_per_s:.1f} tok/s")
        with_img, without = rows
        delta = (with_img["prompt_tokens"] or 0) - (without["prompt_tokens"] or 0)
        print("\n== pass checks")
        checks = {f"with image says {BLOCK_COLOUR}": absent and BLOCK_COLOUR in with_img["spoken"].lower(),
                  "without image says not sure": without["spoken"].strip().rstrip(".").lower() == "not sure"}
        for name, ok in checks.items():
            print(f"{name}: {ok}")
        print(f"image prompt tokens: {with_img['prompt_tokens']} vs {without['prompt_tokens']} (+{delta})")
        return 0 if all(checks.values()) else 1
    answers = {}
    for q in QUESTIONS:
        before = len(replies)
        a = answers[q] = m.ask(q)
        raw = replies[-1].text if len(replies) > before else "(no reply)"
        print(f"Q: {q}\n   the model: {raw!r}\n   spoken: {a!r}")

    print("\n== speed")
    for i, r in enumerate(replies, 1):
        print(f"{i}: {'image' if r.with_image else 'text only'}, {r.latency_s:.2f} s, {r.prompt_tokens} prompt tokens, "
              f"{r.tok_per_s:.1f} tok/s")

    names_terminal = lambda s: bool(re.search(r"\bterminal\s+\d|\bT\d\b", s, re.IGNORECASE))
    print("\n== pass checks")
    checks = {"plan compiled": plan is not None,
              "plan is the same job as config/plan_demo.json": same_job(plan, demo),
              "3 terminal answers non-empty and naming terminals":
                  all(answers[q] != "not sure" and names_terminal(answers[q]) for q in QUESTIONS[:3]),
              f"block colour answer says {BLOCK_COLOUR}": absent and BLOCK_COLOUR in answers[QUESTIONS[3]].lower()}
    for name, ok in checks.items():
        print(f"{name}: {ok}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
