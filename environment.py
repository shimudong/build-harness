import json, copy, bfcl_eval
from pathlib import Path
from bfcl_eval.constants.default_prompts import (
    DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC,
)
from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI
from bfcl_eval.eval_checker.multi_turn_eval.func_source_code.gorilla_file_system import (
    GorillaFileSystem,
)

DATA = Path(bfcl_eval.__file__).parent / "data"
MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
IDS = {"base": [3, 9, 12, 1], "miss_param": [16, 25, 26], "miss_func": [29, 37, 38]}


def read(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def tasks():
    for cat, idx in IDS.items():
        name = "multi_turn_" + cat
        entries = {q["id"]: q for q in read(DATA / f"BFCL_v4_{name}.json")}
        for i in idx:
            q = entries[f"{name}_{i}"]
            assert q["involved_classes"] == ["GorillaFileSystem"]
            yield q


def schema(d):
    d = dict(d)
    d["type"] = GORILLA_TO_OPENAPI[d["type"]]
    if "properties" in d:
        d["properties"] = {k: schema(v) for k, v in d["properties"].items()}
    return d


DOCS = read(DATA / "multi_turn_func_doc/gorilla_file_system.json")


def tools(q, t):
    hide = set(q.get("excluded_function", []))
    for idx, names in q.get("missed_function", {}).items():
        if t < int(idx):
            hide.update(names)
    return [
        dict(
            type="function",
            function=dict(
                name=f["name"],
                description=f["description"],
                parameters=schema(f["parameters"]),
            ),
        )
        for f in DOCS
        if f["name"] not in hide
    ]


def user(q, t):
    return q["question"][t] or [
        dict(role="user", content=DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC)
    ]


def reset(q):
    fs = GorillaFileSystem()
    fs._load_scenario(
        copy.deepcopy(q["initial_config"].get("GorillaFileSystem", {})),
        long_context=False,
    )
    return fs


def decode(call, available):
    f = call["function"]
    n = f["name"]
    if n not in {a["function"]["name"] for a in available}:
        raise ValueError("Unavailable tool")
    args = json.loads(f["arguments"])
    if not isinstance(args, dict) or not all(
        k.isidentifier()
        and not k.startswith("_")
        and type(v) in (str, bool, int, float, type(None))
        for k, v in args.items()
    ):
        raise ValueError("Invalid arguments")
    return n, args


def execute(fs, call, available):
    try:
        name, args = decode(call, available)
        result = getattr(fs, name)(**args)
        return json.dumps(result) if isinstance(result, dict) else str(result)
    except Exception as e:
        return "Error during execution: " + str(e)
