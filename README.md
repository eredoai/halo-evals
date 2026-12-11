# Halo Evals

| Evaluation | Tasks | Bundle |
| --- | ---: | --- |
| Brightwire Electronics sales | 50 | [evals/sales_electronics](evals/sales_electronics/manifest.json) |
| Lantern Ride customer support | 50 | [evals/taxi_support](evals/taxi_support/manifest.json) |

Both evaluations share the Studio runtime in `runtime/`, the Halo adapter in `halo/`, and one [evaluation config](evaluation.toml). Each bundle contains its own world, scenarios, reference actions, and graders.

## Install once

Run these commands from the repository root. Studio uses Python 3.13 and Halo uses Python 3.12. Halo starts an isolated Studio worker for each attempt.

```sh
uv sync --locked --python 3.13
uv sync --locked --project halo --python 3.12
```

Replay all 100 published cases offline with the shared runtime.

```sh
uv run --no-sync agws validate --bundle evals/sales_electronics
uv run --no-sync agws validate --bundle evals/taxi_support
```

## Run Halo

Set `[evaluation].model` and `base_url` in `evaluation.toml` to your tool-calling model. Set `EVAL_API_KEY` if the endpoint requires a key. Tasks with a written-answer rubric also use the endpoint in `[evaluation.judge]` and its configured key variable, `GENERATION_API_KEY`.

```sh
uv run --no-sync agws evaluate --config evaluation.toml --bundle evals/sales_electronics
uv run --no-sync agws evaluate --config evaluation.toml --bundle evals/taxi_support
```

Each invocation writes scores and trajectories under `outputs/eval/` in its own run directory.

## Try a reference task

The checked-in config selects the local `scripted` model. To try Brightwire with its published reference actions, launch the reference endpoint in one terminal.

```sh
uv run --locked --extra scripted python tools/scripted_model.py evaluation.toml --bundle evals/sales_electronics
```

In a second terminal, run a task with a state-based grader.

```sh
uv run --no-sync agws evaluate --config evaluation.toml --bundle evals/sales_electronics --scenario-id create_record_006-v001
```

For Lantern Ride, restart the reference endpoint with `--bundle evals/taxi_support` and use the same bundle with `--scenario-id apply_policy_017-v001` in the evaluation command. Both reference tasks should score 1.
