"""Student entry point. Run --smoke without an API key."""

import argparse
import json
from pathlib import Path
from environment import MODEL, tasks, reset, user, tools, execute
from dataset import samples
from check import evaluate
from grade import grade


def single_turn(q):
    # Build a Native Function Calling request, then normalize all calls.
    # Example normalized result: [{"weather":{"city":"Paris"}}]
    # Use [] for an intentional refusal, None for a broken response.
    raise NotImplementedError


def multi_turn(q, mode):
    fs = reset(q)
    trace = {"id": q["id"], "variant": mode, "status": "complete", "steps": []}
    for t in range(len(q["question"])):
        new_messages = user(q, t)
        available = tools(q, t)
        # TODO: extend history, request, execute each call via execute(fs,call,available),
        # append observations, then request again until the model answers.
        # Count every successful inference, including the final text response.
        # Use only new_messages and available from this turn, never the future turns.
        raise NotImplementedError
    return trace


def smoke():
    assert len(list(samples())) == 15 and len(list(tasks())) == 10
    q = next(iter(tasks()))
    fs = reset(q)
    print("Model:", MODEL)
    print("First message:", user(q, 0))
    available = tools(q, 0)
    mock = {
        "function": {"name": "pwd", "arguments": "{}"},
        "id": "demo",
        "type": "function",
    }
    print("Mock observation:", execute(fs, mock, available))
    assert not grade(q, {"status": "cap", "steps": []})[0]
    print("Ready")


def run(validate=False):
    questions = list(samples())
    scenarios = list(tasks())
    if validate:
        questions = questions[:5]
        scenarios = scenarios[:1]

    results = {"model": MODEL, "single": [], "multi": []}
    for q in questions:
        calls = single_turn(q)
        passed = evaluate(q, calls)
        print(q["id"], passed)
        results["single"].append({"id": q["id"], "calls": calls, "passed": passed})

    for q in scenarios:
        for mode in ("base", "guided"):
            trace = multi_turn(q, mode)
            env, strict, reason = grade(q, trace)
            print(q["id"], mode, env, strict, reason)
            results["multi"].append({
                "id": q["id"], "variant": mode, "environment": env,
                "strict": strict, "reason": reason, "trace": trace,
            })

    path = Path("validation.json" if validate else "evaluation.json")
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Check setup offline")
    mode.add_argument("--validate", action="store_true", help="Run the student subset")
    args = p.parse_args()
    if args.smoke:
        smoke()
    else:
        run(args.validate)
