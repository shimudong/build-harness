import types, sys
from unittest.mock import patch
from dataset import CATS, rows, samples
from bfcl_eval.constants.enums import Language

# Only the dot-to-underscore flag is used by the official AST checker.
# Avoid importing dozens of unrelated provider SDKs via model_config.
config = types.ModuleType("bfcl_eval.constants.model_config")
config.MODEL_CONFIG_MAPPING = {"mini": types.SimpleNamespace(underscore_to_dot=True)}
with patch.dict(sys.modules, {config.__name__: config}):
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker


truth = {a["id"]: a["ground_truth"] for c in CATS[:-1] for a in rows(c, True)}


def evaluate(q, calls):
    """Pass None for invalid responses, [] for a genuine no-call."""
    if not isinstance(calls, list) or not all(
        isinstance(c, dict) and len(c) == 1 and isinstance(next(iter(c.values())), dict)
        for c in calls
    ):
        return False
    cat = q["id"].rsplit("_", 1)[0]
    if cat == "irrelevance":
        return not calls
    if not calls:
        return False
    return ast_checker(
        q["function"], calls, truth[q["id"]], Language.PYTHON, cat, "mini"
    )["valid"]


if __name__ == "__main__":
    q = next(iter(samples()))
    assert not evaluate(q, [{"nonexistent_function": {}}])
    assert not evaluate(q, None)
    print("Checker ready.", q["id"])
