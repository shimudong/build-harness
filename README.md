# Build an LLM Agent Harness

This is a short, introductory assessment of LLM API use and tool calling. You have **48 hours** to build a Python agent that uses OpenRouter to complete [BFCL v4](https://gorilla.cs.berkeley.edu/leaderboard) tasks in a simulated filesystem. Test whether one change improves accuracy or reduces API requests.

## Quick start

```sh
uv venv --python 3.12
uv pip install --no-deps -r requirements.txt
.venv/bin/python starter.py --smoke
```

The offline test should print `Ready`. Implement `single_turn()` and `multi_turn()` in [starter.py](starter.py), then run `.venv/bin/python starter.py`. Read your key from `OPENROUTER_API_KEY`. Never commit keys or request headers.

## Model and API budget

Use the same [OpenRouter](https://openrouter.ai/) settings for both variants:

- Model: `nvidia/nemotron-3-ultra-550b-a55b:free` (`environment.MODEL`)
- Temperature: `0` · Reasoning: disabled · Tool calling: native
- Limit: 15 model responses per multi-turn task per variant, including final replies

Plan for **about 250 API requests** for all 15 single-turn questions and both multi-turn runs. The maximum is 315 before retries. Allow extra requests for debugging.

**Running low on free requests?** Test offline first. If your quota is too low to finish, save your progress and contact the assessment team. [OpenRouter’s rate limits](https://openrouter.ai/docs/api/reference/limits) apply even if you create additional accounts or API keys.

## Tasks

1. **Single turn** — Parse every tool call for 15 questions. Return a list such as `[{"weather":{"city":"Paris"}}]`, `[]` for no call, or `None` for invalid output.
2. **Multi-turn** — Run 10 tasks. Keep the conversation and filesystem state across turns. Use [environment.py](environment.py) to execute calls and return each result with its matching `tool_call_id`. Record one step per response with `turn`, `calls`, `outputs`, and `text`.
3. **Experiment** — Run the same tasks twice. Use the baseline prompt below for `base`. Change one factor for `guided` and explain your hypothesis.

> Use the available tools to carry out each user request in the simulated filesystem. Ask for clarification if needed. Answer briefly (one short sentence) after each turn.

Keep future turns and reference answers hidden from the model.

## Targets and submission

Aim for **12/15 single-turn**, **5/10 environment passes**, and **3/10 strict passes**. Strict passes also require a final reply each turn and no calls when the task requires clarification. Try to gain one strict pass or cut requests by 10% without losing passes.

Submit code, run instructions, raw responses, both sets of traces, per-task scores, and a one-page analysis. Include failures and explain one example. A well-supported negative result earns credit.
