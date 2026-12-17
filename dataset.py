import json, random
from pathlib import Path
import bfcl_eval

ROOT = Path(bfcl_eval.__file__).parent
MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
CATS = ["simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance"]
OUT = Path("results")


def rows(cat, answers=False):
    folder = ROOT / "data"
    if answers:
        folder /= "possible_answer"
    return [
        json.loads(s)
        for s in (folder / f"BFCL_v4_{cat}.json").read_text().splitlines()
        if s.strip()
    ]


def samples():
    rng = random.Random(42)
    groups = [rng.sample(rows(c), 6)[:3] for c in CATS]
    for batch in zip(*groups):
        yield from batch


if __name__ == "__main__":
    with open("tasks.jsonl", "w") as fp:
        for q in samples():
            print(json.dumps(q, ensure_ascii=False), file=fp)
