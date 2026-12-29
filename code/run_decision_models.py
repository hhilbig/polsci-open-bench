#!/usr/bin/env python3
"""Run decision models on the 46-task release items through OpenRouter's Decisions API.

Decision models take a state (the task instructions and the text) and typed
questions with a fixed option set, and return a choice with a probability for
each option. They generate no text and are billed for input tokens only.

The items are the 4,298 scored in release tasks46_20261119: the API draw
(output/sidecar/task_ext_20261114_api/draw.json) minus the numeric-score task,
which has no F1, and minus the two texts OpenRouter's moderation kept out of the
Anthropic batches. The request adapter is the one used for Jev 1.13 on the
September panel (code/refresh_jev.py): the task prompt is the state's
benchmark_instructions, the text is text_to_code, and each output field is a
choice question whose options are the schema's enum values.

Stages: `pilot` sends the first two items of each task (92 per model) and
measures billed input tokens; `remainder` sends the rest only if the projected
total for all models stays under the approved cap.

A request the provider rejects (HTTP 400/413/422, e.g. a text longer than the
model's context) is recorded, not retried. Scoring rule (decided 2026-12-11):
a model is scored only on tasks where none of its requests was rejected, and
its mean F1 is compared with the other models' mean F1 on the same tasks.
429 and 5xx responses and timeouts are
retried; at about $0.00004 per request a rare double charge is immaterial.

Usage (from the repository root):
  python3 code/run_decision_models.py prepare
  python3 code/run_decision_models.py run pilot
  python3 code/run_decision_models.py collect pilot
  python3 code/run_decision_models.py project
  python3 code/run_decision_models.py run remainder
  python3 code/run_decision_models.py collect remainder
  python3 code/run_decision_models.py score
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_registry import DEFAULT_STATUS_MD, append_event, render_markdown  # noqa: E402
from task_registry import load_task_definitions  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
API = REPO / "output/sidecar/task_ext_20261114_api"
DRAW = API / "draw.json"
EXCLUDED = API / "moderation_excluded.json"
TASK_DIR = REPO / "tasks_ext_v2_20261114"
ROOT = REPO / "output/sidecar/decision_models_20261211"
ENDPOINT = "https://openrouter.ai/api/alpha/decisions"
RUN_ID = "decision-models-tasks46-20261211"
ADAPTER_VERSION = "jev_choice_v2"  # v1 plus question keys limited to [A-Za-z0-9_-]
EXPECTED_ITEMS = 4298
PILOT_PER_TASK = 2
# Approved 2026-12-11: one current decision model per maker, about $7 after the pilot projection ($6.99).
APPROVED_TOTAL_USD = 7.50
PILOT_CAP_USD = 0.30

# OpenRouter id, USD per million input tokens, USD per request, context length.
# Prices and context from GET /api/v1/models?output_modalities=decisions on 2026-12-11.
MODELS: dict[str, dict[str, Any]] = {
    "jev-1.14": dict(id="typesafe/jev-1.14", usd_per_m=0.042, ctx=262144),
    "gpt-6-luna-decisions": dict(id="openai/gpt-6-luna-decisions", usd_per_m=0.10, ctx=1050000),
    "gemini-decision-1": dict(id="google/gemini-decision-1", usd_per_m=0.10, ctx=262144),
    "microsoft-decision-1.1": dict(id="microsoft/microsoft-decision-1.1", usd_per_m=0.042, ctx=32768),
    "liquid-d1.3-ultra": dict(id="liquid/d1.3-ultra", usd_per_m=0.042, ctx=65536),
    "pplx-decider-v1.2": dict(id="perplexity/pplx-decider-v1.2", usd_per_m=0.02, ctx=262144),
    "clef": dict(id="cloudflare/clef", usd_per_m=0.24, ctx=65537),
    "clef-flash": dict(id="cloudflare/clef-flash", usd_per_m=0.038, ctx=24576),
    "bison-1": dict(id="baseten/bison-1", usd_per_m=0.10, ctx=135168),
    "mammoth-1": dict(id="baseten/mammoth-1", usd_per_m=0.10, ctx=16384),
    "solar-decide": dict(id="upstage/solar-decide", usd_per_m=0.05, ctx=524288),
    "drex-v2.0": dict(id="nace-ai/drex-v2.0", usd_per_m=0.06, ctx=131072),
    "heygen-decision-1": dict(id="heygen/heygen-decision-1", usd_per_m=0.14, ctx=262144),
    "kev-4b": dict(id="jaredpalmer/kev-4b", usd_per_m=0.042, ctx=8192),
    # Added 2026-12-11 (Hanno approved): Perplexity's successor to Decider v1.2. OpenRouter
    # lists it only as a free endpoint (released 2026-11-12); the paid "latest" alias still
    # answers with v1.2. usd_per_m is the listed price, 0.
    "pplx-decider-v1.3": dict(id="perplexity/pplx-decider-v1.3:free", usd_per_m=0.0, ctx=262144),
}
REJECT_CODES = {400, 413, 422}
RETRY_CODES = {408, 429, 500, 502, 503, 504, 529}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    tmp.replace(path)


def tasks() -> dict[str, dict[str, Any]]:
    return {t["name"]: t for t in load_task_definitions(tasks_dir=TASK_DIR)}


def fields(task: dict[str, Any]) -> list[str]:
    return task["labels"] if task["label_kind"] == "multi_binary" else [task["label_key"]]


def label_values(schema: dict[str, Any]) -> list[Any]:
    values = schema.get("enum")
    if not isinstance(values, list) or len(values) < 2:
        raise ValueError("choice adapter requires a finite enum with at least two values")
    if len({str(v) for v in values}) != len(values):
        raise ValueError("labels are not unique as strings")
    if len(values) > 255:
        raise ValueError("choice questions support at most 255 options")
    return values


def question_key(field: str) -> str:
    """Gemini accepts question keys of 1-64 characters from [A-Za-z0-9_-]; the
    field names of erlich_ati_topics contain spaces. Other keys are unchanged."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", field)[:64]


def build_payload(task: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    """Adapter of refresh_jev.build_payload, without the model id and with
    question keys from question_key()."""
    properties = task["json_schema"].get("properties") or {}
    if list(properties) != fields(task):
        raise ValueError(f"schema field order differs from scorer for {task['name']}")
    if len({question_key(f) for f in fields(task)}) != len(fields(task)):
        raise ValueError(f"question keys collide for {task['name']}")
    questions = {
        question_key(field): {
            "type": "choice",
            "instructions": (
                f"Using benchmark_instructions, assign the value of output field "
                f"{field!r} to text_to_code. Follow every label definition and "
                "boundary rule in benchmark_instructions exactly."
            ),
            "criteria": {str(v): None for v in label_values(properties[field])},
        }
        for field in fields(task)
    }
    return {
        "state": {
            "benchmark_instructions": Path(task["prompt_path"]).read_text(),
            "text_to_code": item["user_content"],
        },
        "questions": questions,
    }


def release_rows(defs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    excluded = set(read(EXCLUDED)) if EXCLUDED.exists() else set()
    rows, seen = [], {}
    for i, row in enumerate(read(DRAW)["rows"]):
        custom_id = f"x{i:05d}"
        if defs[row["task"]]["label_kind"] == "score" or custom_id in excluded:
            continue
        seen[row["task"]] = seen.get(row["task"], 0) + 1
        rows.append(dict(custom_id=custom_id, task=row["task"], item_id=str(row["open_item_id"]),
                         gold=row["item"]["gt"], pilot=seen[row["task"]] <= PILOT_PER_TASK,
                         payload=build_payload(defs[row["task"]], row["item"])))
    return rows


def prepare() -> None:
    defs = tasks()
    rows = release_rows(defs)
    if len(rows) != EXPECTED_ITEMS:
        raise ValueError(f"expected {EXPECTED_ITEMS} release items, built {len(rows)}")
    out = dict(adapter_version=ADAPTER_VERSION, draw_sha256=sha(read(DRAW)), requests=rows)
    path = ROOT / "requests.json"
    if path.exists() and read(path) != out:
        raise ValueError("prepared requests changed; move the old file aside first")
    save(path, out)
    chars = sum(len(json.dumps(r["payload"], ensure_ascii=False)) for r in rows)
    print(json.dumps(dict(requests=len(rows), pilot=sum(r["pilot"] for r in rows),
                          tasks=len({r["task"] for r in rows}), payload_chars=chars), indent=2))


def stage_rows(stage: str) -> list[dict[str, Any]]:
    prepared = read(ROOT / "requests.json")
    if prepared["draw_sha256"] != sha(read(DRAW)):
        raise ValueError("prepared requests do not match the draw")
    return [r for r in prepared["requests"] if r["pilot"] is (stage == "pilot")]


def load_key() -> str:
    value = os.environ.get("OPENROUTER_API_KEY", "").strip()
    for path in (REPO / ".openrouter_api_key", Path.home() / ".openrouter_api_key"):
        if not value and path.exists():
            value = path.read_text().strip()
    if not value:
        raise RuntimeError("missing OpenRouter key")
    return value


def post(payload: dict[str, Any], key: str) -> tuple[str, dict[str, Any]]:
    """Return (status, body): status is 'completed' or 'rejected'."""
    body = json.dumps(payload, ensure_ascii=False).encode()
    request = urllib.request.Request(ENDPOINT, data=body, method="POST", headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json",
        "HTTP-Referer": "https://hhilbig.github.io/llm-benchmark/",
        "X-OpenRouter-Title": "Political Science LLM Benchmark"})
    last = ""
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return "completed", json.loads(response.read())
        except urllib.error.HTTPError as exc:
            text = exc.read().decode(errors="replace")
            if exc.code in REJECT_CODES:
                return "rejected", {"http_status": exc.code, "error": text[:2000]}
            if exc.code not in RETRY_CODES:
                raise RuntimeError(f"HTTP {exc.code}: {text[:400]}") from exc
            last = f"HTTP {exc.code}: {text[:200]}"
            retry_after = exc.headers.get("retry-after")
            delay = float(retry_after) if retry_after else 2 ** attempt
        except (TimeoutError, urllib.error.URLError, OSError) as exc:  # OSError: e.g. Errno 49 under load
            last = f"transport: {exc}"
            delay = 2 ** attempt
        time.sleep(min(max(delay, 0.5), 60))
    raise RuntimeError(f"gave up after retries: {last}")


def input_tokens(response: dict[str, Any]) -> int:
    usage = response.get("usage") or {}
    return int(usage.get("input_tokens") or usage.get("inputTokens") or usage.get("prompt_tokens") or 0)


def request_cost(model: str, record: dict[str, Any]) -> float:
    if record.get("status") != "completed":
        return 0.0
    response = record.get("response") or {}
    reported = (response.get("usage") or {}).get("cost")
    if reported is not None:
        return float(reported)
    spec = MODELS[model]
    return input_tokens(response) * spec["usd_per_m"] / 1e6 + spec.get("usd_per_request", 0.0)


def spent(model: str | None = None) -> float:
    models = [model] if model else list(MODELS)
    return sum(request_cost(m, read(p)) for m in models
               for p in (ROOT / m).glob("*/responses/*.json"))


def register(stage: str, status: str, note: str, models: list[str], cap: float) -> None:
    append_event(run_id=f"{RUN_ID}-{stage}", event="update", status=status, host="local",
                 runner="run_decision_models.py", model_scope=",".join(models),
                 task_scope=f"46_tasks:release_tasks46_20261119:{stage}",
                 batch_sizes="individual_checkpointed_requests", output=str(ROOT.relative_to(REPO)),
                 log=str((ROOT / f"{stage}.log").relative_to(REPO)), cost_cap_usd=cap, note=note)
    render_markdown(status_path=DEFAULT_STATUS_MD)


def run(stage: str, models: list[str], workers: int) -> None:
    rows = stage_rows(stage)
    if stage == "remainder":
        projection = project(quiet=True)
        if projection["projected_total_usd"] > APPROVED_TOTAL_USD:
            raise ValueError(f"projected ${projection['projected_total_usd']:.2f} exceeds the approved cap")
    cap = PILOT_CAP_USD if stage == "pilot" else APPROVED_TOTAL_USD
    key = load_key()
    lock = threading.Lock()
    totals = {m: spent(m) for m in models}
    caps = {m: cap for m in models}
    if stage == "remainder":
        per_model = project(quiet=True)["per_model"]
        caps = {m: 1.3 * per_model[m]["projected_usd"] + spent(m) for m in models}
    register(stage, "running", f"{len(models)} models x {len(rows)} items; cap ${cap:.2f}", models, cap)
    jobs = []
    for model in models:
        for row in rows:
            target = ROOT / model / stage / "responses" / f"{row['custom_id']}.json"
            if target.exists() and read(target).get("request_sha256") == sha(row):
                continue
            jobs.append((model, row, target))
    print(f"{stage}: {len(jobs)} requests to send", flush=True)
    stopped: set[str] = set()
    done = [0]

    def work(job):
        model, row, target = job
        if model in stopped:
            return
        with lock:
            # A free model (listed price 0) has a per-model cap of 0; only the total cap applies to it.
            over_model = MODELS[model]["usd_per_m"] > 0 and totals[model] >= caps[model]
            if over_model or sum(totals.values()) >= cap:
                stopped.add(model)
                print(f"{model}: cap reached at ${totals[model]:.4f}; stopping", flush=True)
                return
        payload = dict(model=MODELS[model]["id"], **row["payload"])
        try:
            status, response = post(payload, key)
        except RuntimeError as exc:
            print(f"{model} {row['custom_id']}: {exc}", flush=True)
            return
        record = dict(status=status, request_sha256=sha(row), completed_at=now(), response=response)
        save(target, record)
        with lock:
            totals[model] += request_cost(model, record)
            done[0] += 1
            if done[0] % 500 == 0:
                print(f"{stage}: {done[0]}/{len(jobs)} sent; spent ${sum(totals.values()):.4f}", flush=True)

    # Interleave models so each endpoint sees about workers/len(models) requests at a time.
    jobs.sort(key=lambda j: (j[1]["custom_id"], j[0]))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(work, jobs))
    missing = sum(1 for m, r, t in jobs if not t.exists())
    note = f"sent {done[0]}; {missing} unsent; spent ${sum(totals.values()):.4f}"
    print(note, flush=True)
    register(stage, "running" if missing else "responses_complete", note, models, cap)


def decode(model: str, row: dict[str, Any], task: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    response = record.get("response") or {}
    errors: list[str] = []
    predictions: dict[str, Any] = {}
    probabilities: dict[str, Any] = {}
    if record["status"] == "rejected":
        errors.append(f"provider_rejected: HTTP {response.get('http_status')}")
    else:
        answers = response.get("answers")
        if not isinstance(answers, dict):
            errors.append("missing answers")
            answers = {}
        if set(answers) != {question_key(f) for f in fields(task)}:
            errors.append("missing or unexpected answer fields")
        for field in fields(task):
            mapping = {str(v): v for v in label_values(task["json_schema"]["properties"][field])}
            answer = answers.get(question_key(field))
            if not isinstance(answer, dict) or answer.get("type") != "choice":
                errors.append(f"{field}: invalid answer type")
                continue
            if answer.get("choice") not in mapping:
                errors.append(f"{field}: unknown choice")
                continue
            predictions[field] = mapping[answer["choice"]]
            probabilities[field] = answer.get("probabilities")
    out = dict(task=task["name"], model=model, model_id=MODELS[model]["id"], item_id=row["item_id"],
               custom_id=row["custom_id"], parse_error="; ".join(errors), truncated=False,
               stop_reason="typed_complete" if record["status"] == "completed" else None,
               returned_model=response.get("model"), provider=response.get("provider"),
               input_tokens=input_tokens(response), output_tokens=0,
               cost_usd=request_cost(model, record),
               raw_content=json.dumps(predictions, sort_keys=True, ensure_ascii=False),
               probabilities=json.dumps(probabilities, sort_keys=True, ensure_ascii=False))
    out.update({f"gt_{k}": v for k, v in row["gold"].items()})
    out.update({f"pred_{k}": v for k, v in predictions.items()})
    return out


def collect(stage: str, models: list[str]) -> None:
    from api_prediction_validation import prediction_malformed_masks
    defs = tasks()
    rows = stage_rows(stage)
    summary = {}
    for model in models:
        decoded = []
        for row in rows:
            path = ROOT / model / stage / "responses" / f"{row['custom_id']}.json"
            if path.exists():
                decoded.append(decode(model, row, defs[row["task"]], read(path)))
        frame = pd.DataFrame(decoded)
        if not len(frame):
            summary[model] = dict(observed=0)
            continue
        # A task whose every request was rejected leaves no pred_ column; the scorer needs one.
        for name in frame.task.unique():
            for field in fields(defs[name]):
                if f"pred_{field}" not in frame:
                    frame[f"pred_{field}"] = None
        frame["malformed"], _ = prediction_malformed_masks(frame, list(defs.values()))
        frame.to_csv(ROOT / model / stage / "predictions.csv", index=False)
        rejected = frame.parse_error.str.startswith("provider_rejected").sum()
        summary[model] = dict(
            observed=len(frame), expected=len(rows), rejected=int(rejected),
            malformed_other=int(frame.malformed.sum() - rejected),
            input_tokens=int(frame.input_tokens.sum()), cost_usd=round(float(frame.cost_usd.sum()), 6),
            returned_models=sorted({str(m) for m in frame.returned_model.dropna()}),
            tokens_by_task={t: int(g.input_tokens.mean()) for t, g in frame.groupby("task")},
            first_errors=frame.loc[frame.parse_error != "", "parse_error"].head(3).tolist())
    save(ROOT / f"{stage}_report.json", summary)
    for model, s in summary.items():
        print(model, {k: v for k, v in s.items() if k != "tokens_by_task"})
    total = sum(s.get("cost_usd", 0) for s in summary.values())
    register(stage, "completed", f"collected; spent ${total:.4f}", models, APPROVED_TOTAL_USD)


def project(quiet: bool = False) -> dict[str, Any]:
    """Spent so far plus the projected cost of remainder requests not yet answered,
    from the pilot's tokens per task."""
    pilot = read(ROOT / "pilot_report.json")
    rows = stage_rows("remainder")
    per_model, total = {}, spent()
    for model, spec in MODELS.items():
        remaining: dict[str, int] = {}
        for row in rows:
            target = ROOT / model / "remainder" / "responses" / f"{row['custom_id']}.json"
            if not (target.exists() and read(target).get("request_sha256") == sha(row)):
                remaining[row["task"]] = remaining.get(row["task"], 0) + 1
        by_task = pilot.get(model, {}).get("tokens_by_task") or {}
        fallback = max(by_task.values()) if by_task else 2000
        tokens = sum(n * by_task.get(t, fallback) for t, n in remaining.items())
        usd = tokens * spec["usd_per_m"] / 1e6 + spec.get("usd_per_request", 0.0) * sum(remaining.values())
        per_model[model] = dict(projected_tokens=tokens, projected_usd=round(usd, 4))
        total += usd
    out = dict(spent_so_far_usd=round(spent(), 4), projected_total_usd=round(total, 4), per_model=per_model)
    if not quiet:
        print(json.dumps(out, indent=2))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    sub.add_parser("project")
    for name in ("run", "collect"):
        p = sub.add_parser(name)
        p.add_argument("stage", choices=["pilot", "remainder"])
        p.add_argument("--models", default="all")
        p.add_argument("--workers", type=int, default=28)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "project":
        project()
    else:
        models = list(MODELS) if args.models == "all" else args.models.split(",")
        unknown = set(models) - set(MODELS)
        if unknown:
            raise SystemExit(f"unknown models: {sorted(unknown)}")
        run(args.stage, models, args.workers) if args.command == "run" else collect(args.stage, models)


if __name__ == "__main__":
    main()
