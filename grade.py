"""Offline replay and paired per-task metrics, without API requests."""

import csv, json, uuid, sys
from pathlib import Path
from environment import DATA, read, tasks, tools, decode
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (
    multi_turn_checker,
    multi_turn_irrelevance_checker,
)


def truth(q):
    cat = q["id"].rsplit("_", 1)[0]
    return next(
        r["ground_truth"]
        for r in read(DATA / "possible_answer" / f"BFCL_v4_{cat}.json")
        if r["id"] == q["id"]
    )


def literal(call, available):
    # Never forward model-generated source code to BFCL. Only whitelisted
    # function identifiers and JSON scalar constants are accepted.
    name, args = decode(call, available)
    return name + "(" + ",".join(k + "=" + repr(v) for k, v in args.items()) + ")"


def check(q, turns):
    gt = truth(q)
    if len(turns) != len(gt):
        return False, False, "incomplete"
    basic = multi_turn_checker(
        turns, gt, q, q["id"].rsplit("_", 1)[0], "mini" + uuid.uuid4().hex
    )
    abstain = multi_turn_irrelevance_checker(turns, gt)
    return (
        basic["valid"],
        abstain["valid"],
        basic.get("error_type", abstain.get("error_type", "")),
    )


def grade(q, trace):
    turns = [[] for _ in q["question"]]
    t = 0
    if trace["status"] not in ("complete", "cap"):
        return False, False, trace["status"]
    if len(trace["steps"]) > 15:
        return False, False, "cap"
    for step in trace["steps"]:
        if step["turn"] != t or t >= len(turns):
            return False, False, "turn_order"
        if not step["calls"]:
            if not (step.get("text") or "").strip():
                return False, False, "empty"
            t += 1
            continue
        try:
            turns[t].append([literal(c, tools(q, t)) for c in step["calls"]])
        except (KeyError, TypeError, ValueError):
            return False, False, "invalid_call"
    if trace["status"] == "cap":
        reached_last = (
            bool(trace["steps"]) and trace["steps"][-1]["turn"] == len(turns) - 1
        )
        return bool(reached_last and check(q, turns)[0]), False, "cap"
    if t != len(turns):
        return False, False, "incomplete"
    basic, quiet, reason = check(q, turns)
    return basic, basic and quiet, reason


def summarize(root):
    for q in tasks():
        for mode in ("base", "guided"):
            folder = root / mode / q["id"]
            path = folder / "trajectory.json"
            if not path.exists():
                continue
            trace = json.loads(path.read_text())
            basic, strict, reason = grade(q, trace)
            stats = [json.loads(f.read_text()) for f in sorted(folder.glob("??.json"))]
            assert len(stats) == len(trace["steps"])
            yield dict(
                task=q["id"],
                mode=mode,
                status=trace["status"],
                bfcl=int(basic),
                strict=int(strict),
                reason=reason,
                requests=len(stats),
                calls=sum(len(s["calls"]) for s in trace["steps"]),
                tokens=sum(s["response"]["usage"]["total_tokens"] for s in stats),
                cost=sum(s["response"]["usage"]["cost"] for s in stats),
                retries=sum(s["retries"] for s in stats),
                seconds=round(sum(s["seconds"] for s in stats), 2),
            )


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "runs")
    rs = list(summarize(root))
    if not rs:
        raise SystemExit("No completed trajectories")
    with open(root / "scores.csv", "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=rs[0])
        w.writeheader()
        w.writerows(rs)
    for r in rs:
        print(r["mode"], r["task"], r["strict"], r["requests"], r["reason"])
    for mode in ("base", "guided"):
        group = [r for r in rs if r["mode"] == mode]
        print(
            mode,
            len(group),
            {
                k: sum(r[k] for r in group)
                for k in (
                    "bfcl",
                    "strict",
                    "requests",
                    "calls",
                    "tokens",
                    "cost",
                    "retries",
                )
            },
        )
