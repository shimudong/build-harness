# Build an LLM Agent Harness

This is a short, introductory assessment of LLM API use and tool calling. You have **48 hours** to build a Python agent that uses OpenRouter to complete [BFCL v4](https://gorilla.cs.berkeley.edu/leaderboard) tasks in a simulated filesystem. Test whether one change improves accuracy or reduces API requests.

## Quick start

```sh
uv venv --python 3.12
uv pip install --no-deps -r requirements.txt
.venv/bin/python starter.py --smoke
```

The offline test should print `Ready`. Implement `single_turn()` and `multi_turn()` in [starter.py](starter.py), then run the student validation below. Read your key from `OPENROUTER_API_KEY`. Never commit keys or request headers.

## Model and API budget

Use the same [OpenRouter](https://openrouter.ai/) settings for both variants:

- Model: `nvidia/nemotron-3-ultra-550b-a55b:free` (`environment.MODEL`)
- Temperature: `0` · Reasoning: disabled · Tool calling: native
- Limit: 15 model responses per multi-turn task per variant, including final replies

## Required student validation

Run a **live OpenRouter test** after implementing both functions. The offline smoke test alone is insufficient.

```sh
.venv/bin/python starter.py --validate
```

This runs the first five single-turn questions (one per category) and the first multi-turn task with both `base` and `guided`. Budget **up to 35 requests** before retries. The command saves predictions, scores, and both traces to `validation.json`. Include failed cases.

## Tasks

1. **Single turn** — Parse every tool call in each response. Return a list such as `[{"weather":{"city":"Paris"}}]`, `[]` for no call, or `None` for invalid output.
2. **Multi-turn** — Keep the conversation and filesystem state across turns. Use [environment.py](environment.py) to execute calls and return each result with its matching `tool_call_id`. Record one step per response with `turn`, `calls`, `outputs`, and `text`.
3. **Experiment** — Run each multi-turn task twice. Use the baseline prompt below for `base`. Change one factor for `guided` and explain your hypothesis.

> Use the available tools to carry out each user request in the simulated filesystem. Ask for clarification if needed. Answer briefly (one short sentence) after each turn.

Keep future turns and reference answers hidden from the model.

## Submission and lab evaluation

Submit your runnable harness, setup instructions, **`validation.json`**, and a short note explaining your change and one observed result. Report what happened even if your change did not help.

**The lab runs the full evaluation** with `.venv/bin/python starter.py` using its own API key. Students only need to run the subset above. The full run covers 15 single-turn questions and 10 multi-turn tasks per variant, typically about 250 requests.

Full-run targets are **12/15 single-turn**, **5/10 environment passes**, and **3/10 strict passes**. Strict passes also require a final reply each turn and no calls when clarification is required. Try to gain one strict pass or cut requests by 10% without losing strict passes.
