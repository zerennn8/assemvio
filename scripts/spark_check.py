"""Muse Spark check: 1 compile + 4 questions on 01_baseline (the overnight Oct 29 run + an image check).

    python scripts/spark_check.py --max-calls N

N is Spark's daily cap for this run (cache/spark/calls.json counts per calendar day, so N must cover calls
already spent today; on Oct 29 the overnight run spent 4). SAM is switched off (MAX_API_CALLS=0 for this
process): 01_baseline's SAM masks come from the cache, and a cache miss is refused, not paid for.
Questions are asked against a plan whose step 2 expects blue in T4 (the photo has it in T3), so the verifier
says FAIL before Spark is asked anything. Repeating a request that already got an answer costs nothing.
"""
import argparse
import json
import logging
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from assemvio.redact import install as install_redaction, redact  # noqa: E402
from assemvio.vision.spark_check import (BLOCK_COLOUR, NARRATION, QUESTIONS, Q_PLAN, colour_ab,  # noqa: E402
                                         colour_absent, sam_off)


def parse(argv):
    ap = argparse.ArgumentParser(prog="spark_check.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("--max-calls", type=int, required=True, help="Spark daily cap for this run (no default)")
    ap.add_argument("--colour-ab", action="store_true",
                    help="only the block-colour question, with and without the image (2 calls)")
    ap.add_argument("--cache-dir", type=Path, help="Spark reply cache and ledger (default cache/spark)")
    return ap.parse_args(argv)


def main(argv):
    args = parse(argv[1:])
    sam_off()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S")
    install_redaction()   # every handler masks keys
    import cv2
    from assemvio.answer import answer, build_context
    from assemvio.block import Block
    from assemvio.board import Board
    from assemvio.colour import colour_observation
    from assemvio.compile_text import compile_plan
    from assemvio.crosscheck import Look
    from assemvio.mentor import Mentor, View
    from assemvio.plan import Plan
    from assemvio.spark import SparkClient
    from assemvio.vision.photo import SEG_PX_PER_MM, answer_crop, perceive

    board, block = Board.load(ROOT / "config" / "board_paper.json"), Block.load()
    client = SparkClient(max_calls=args.max_calls, **({"cache_dir": args.cache_dir} if args.cache_dir else {}))
    print(f"Spark ledger today: {client.budget.used}/{client.budget.max_calls}")
    replies = []

    def ask(messages, image=None, json_schema=None):
        r = client.ask(messages, image=image, json_schema=json_schema)
        r.with_image = image is not None
        replies.append(r)
        return r

    print("\n== compile")
    checks = {}   # required pass checks: exit 1 unless every one is True
    try:
        if args.colour_ab:
            print("(skipped: --colour-ab)")
        else:
            plan = compile_plan(NARRATION, board, ask=ask)
            print(json.dumps(plan, indent=1))
            checks["compile"] = plan == json.loads((ROOT / "config" / "plan_demo.json").read_text())
            print("equals config/plan_demo.json:", checks["compile"])
    except Exception as e:
        print(redact(f"compile failed: {type(e).__name__}: {e}"))
        checks["compile"] = False

    print("\n== questions on 01_baseline")
    img = cv2.imread(str(ROOT / "test_photos" / "01_baseline.png"))

    def look(frame):
        obs, _, norm, _, pose = perceive(frame, board, ["wire"], block=block)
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
    print(f"block colour {BLOCK_COLOUR!r} in the JSON Spark gets: {'absent' if absent else 'PRESENT (check invalid)'}")
    if args.colour_ab:
        rows = colour_ab(context, m.last_look.crop, ask)
        print(f"\n== colour A/B: {QUESTIONS[3]!r}")
        for row in rows:
            r, u = row["reply"], row["reply"].usage
            print(f"{row['label']}: Spark {row['raw']!r} -> spoken {row['spoken']!r}\n"
                  f"   {r.latency_s:.2f} s, prompt {u.get('prompt_tokens')}, completion {u.get('completion_tokens')} "
                  f"(reasoning {(u.get('completion_tokens_details') or {}).get('reasoning_tokens')}), "
                  f"${r.cost_usd:.5f}{' (cached)' if r.cached else ''}")
        with_img, without = rows
        delta = (with_img["prompt_tokens"] or 0) - (without["prompt_tokens"] or 0)
        print(f"total ${sum(r['reply'].cost_usd for r in rows):.5f}; Spark ledger today "
              f"{client.budget.used}/{client.budget.max_calls}")
        print("\n== pass checks")
        checks["with image"] = absent and BLOCK_COLOUR in with_img["spoken"].lower()
        checks["without image"] = without["spoken"].strip().rstrip(".").lower() == "not sure"
        print(f"with image says {BLOCK_COLOUR}:", checks["with image"])
        print("without image says not sure:", checks["without image"])
        print(f"image prompt tokens: {with_img['prompt_tokens']} vs {without['prompt_tokens']} (+{delta})")
        return 0 if all(checks.values()) else 1
    answers = {}
    for q in QUESTIONS:
        before = len(replies)
        a = answers[q] = m.ask(q)
        raw = replies[-1].text if len(replies) > before else "(no reply)"
        print(f"Q: {q}\n   Spark: {raw!r}\n   spoken: {a!r}")

    print("\n== cost")
    for i, r in enumerate(replies, 1):
        u = r.usage
        print(f"{i}: {'image' if r.with_image else 'text only'}, {r.latency_s:.2f} s, prompt {u.get('prompt_tokens')}, "
              f"completion {u.get('completion_tokens')} "
              f"(reasoning {(u.get('completion_tokens_details') or {}).get('reasoning_tokens')}), "
              f"${r.cost_usd:.5f}{' (cached)' if r.cached else ''}")
    print(f"total ${sum(r.cost_usd for r in replies):.5f}; Spark ledger today {client.budget.used}/{client.budget.max_calls}")

    names_terminal = lambda s: bool(re.search(r"\bterminal\s+\d|\bT\d\b", s, re.IGNORECASE))
    print("\n== pass checks")
    checks["terminals"] = all(answers[q] != "not sure" and names_terminal(answers[q]) for q in QUESTIONS[:3])
    checks["colour"] = absent and BLOCK_COLOUR in answers[QUESTIONS[3]].lower()
    print("3 terminal answers non-empty and naming terminals:", checks["terminals"])
    print(f"block colour answer says {BLOCK_COLOUR}:", checks["colour"])
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
