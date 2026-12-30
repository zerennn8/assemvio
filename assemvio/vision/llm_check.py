"""The model image check helpers (used by scripts/llm_check.py)."""
import json

NARRATION = "First the red wire goes into terminal 2. Then blue into terminal 3."
QUESTIONS = ("what's in terminal 2?", "why isn't this step done?", "what is this?",
             "What color is the terminal block?")   # the block's colour is only in the image, never in the JSON
BLOCK_COLOUR = "green"
Q_PLAN = {"steps": [
    {"id": 1, "instruction": "Red wire into terminal 2.", "place": [{"slot": "T2", "part": "red wire"}],
     "verification": "visual"},
    {"id": 2, "instruction": "Blue wire into terminal 4.", "place": [{"slot": "T4", "part": "blue wire"}],
     "verification": "visual"}]}


def colour_absent(context, colour):
    """True if `colour` appears nowhere in the JSON the model gets, so naming it proves the image was seen."""
    return colour.lower() not in json.dumps(context).lower()


def same_job(plan, wanted):
    """True if both plans place the same parts in the same terminals in the same order, with the same steps left to
    the worker. Wording and "why" may differ: they change what is said, not what is checked."""
    def job(p):
        return [(s["verification"], [(q["slot"], q["part"]) for q in s["place"]]) for s in p["steps"]]
    return plan is not None and job(plan) == job(wanted)


def colour_ab(context, crop, ask):
    """The block-colour question twice, with the crop and without; the messages are identical, so the
    prompt-token difference is the image. Rows: label, raw, spoken (guarded), prompt_tokens, reply."""
    from assemvio.answer import guard, messages_for
    messages = messages_for(QUESTIONS[3], context)
    rows = []
    for label, image in (("with image", crop), ("without image", None)):
        r = ask(messages, image=image)
        rows.append({"label": label, "raw": r.text, "spoken": guard(r.text, context),
                     "prompt_tokens": r.prompt_tokens, "reply": r})
    return rows
