"""Student entry point. Run --smoke without an API key."""

import argparse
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


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        smoke()
    else:
        for q in samples():
            print(q["id"], evaluate(q, single_turn(q)))
        for q in tasks():
            for mode in ("base", "guided"):
                print(q["id"], mode, grade(q, multi_turn(q, mode)))
