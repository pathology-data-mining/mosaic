#!/usr/bin/env python3
"""Frequent, lightweight health probe for the Mosaic Hugging Face Space.

Run from cron every ~10 minutes. It complements the browser e2e check
(scripts/hf_space_e2e_agent.sh, every 3 days), which runs a real analysis but
would otherwise leave an outage unnoticed for days. Standard library only; no
browser, so it is fine on a login node.

Each run checks:

- the Space's runtime stage (HF API): build/runtime errors, paused, stopped,
  or stuck starting;
- ``/healthz``: unreachable, ``unhealthy`` (fatal CUDA error, wedged run),
  or a GPU job running longer than ``--max-job-minutes``;
- that the newest e2e report (``--e2e-dir``) is recent, so a broken schedule
  is noticed too.

A problem must be seen on ``--confirm`` consecutive runs before it alerts
(deploys restart the Space for a few minutes), and alerts once; its recovery
is reported once. A newly deployed commit is reported once. Messages go by
email (``--email``, via the local sendmail) or, without it, to stdout, which
cron mails. State is kept in ``--state-file``.

Example crontab line (every 10 minutes):

    */10 * * * * /path/to/python /path/to/scripts/hf_space_probe.py \
        --email you@mskcc.org --from you@mskcc.org \
        --e2e-dir /path/to/mosaic/hf_e2e_out
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from email.message import EmailMessage
from pathlib import Path

HF_API = "https://huggingface.co/api/spaces"
FATAL_STAGES = {"RUNTIME_ERROR", "BUILD_ERROR", "CONFIG_ERROR", "PAUSED", "STOPPED"}
STARTING_STAGES = {
    "BUILDING",
    "APP_STARTING",
    "RUNNING_BUILDING",
    "RUNNING_APP_STARTING",
}


def _get_json(url, token=None, timeout=20):
    request = urllib.request.Request(url, headers={"User-Agent": "mosaic-probe"})
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status, json.loads(response.read() or b"null")


def check(args, token, now=None):
    """Return (problems, facts): problems maps a key to a message."""
    now = now or time.time()
    problems, facts = {}, {}

    try:
        _, runtime = _get_json(f"{HF_API}/{args.space}/runtime", token)
        stage = runtime.get("stage")
        facts["stage"] = stage
        facts["space_sha"] = runtime.get("sha")
        if stage in FATAL_STAGES:
            detail = runtime.get("errorMessage") or ""
            problems["stage"] = f"Space stage is {stage}. {detail}".strip()
        elif stage in STARTING_STAGES:
            # Normal during a deploy; --confirm runs in a row means stuck.
            problems["starting"] = f"Space has been {stage} for a while"
    except (urllib.error.URLError, OSError, ValueError) as e:
        problems["hf_api"] = f"HF Space API unreachable: {e}"

    try:
        status, health = _get_json(f"{args.url}/healthz", timeout=30)
        facts["commit"] = (health.get("mosaic_commit") or "")[:7]
        if health.get("status") != "ok":
            reason = health.get("reason") or "no reason given"
            problems["unhealthy"] = f"/healthz reports unhealthy: {reason}"
        gpu = health.get("gpu") or {}
        oldest = max(
            (job.get("age_sec", 0) for job in gpu.get("running", [])), default=0
        )
        facts["oldest_job_min"] = round(oldest / 60)
        if oldest > args.max_job_minutes * 60:
            problems["long_job"] = (
                f"A GPU analysis has run for {round(oldest / 60)} min "
                f"(limit {args.max_job_minutes}); {gpu.get('waiting', 0)} waiting"
            )
    except urllib.error.HTTPError as e:
        problems["healthz"] = f"/healthz returned HTTP {e.code}"
    except (urllib.error.URLError, OSError, ValueError) as e:
        problems["healthz"] = f"/healthz unreachable: {e}"

    if args.e2e_dir:
        runs = [p for p in Path(args.e2e_dir).glob("*") if (p / "report.json").exists()]
        if not runs:
            problems["e2e_stale"] = f"No e2e reports in {args.e2e_dir}"
        else:
            newest = max(runs, key=lambda p: (p / "report.json").stat().st_mtime)
            age_days = (now - (newest / "report.json").stat().st_mtime) / 86400
            facts["e2e_age_days"] = round(age_days, 1)
            if age_days > args.e2e_max_age_days:
                problems["e2e_stale"] = (
                    f"Newest e2e report ({newest.name}) is {age_days:.1f} days old; "
                    "the scheduled e2e check may have stopped running"
                )
    return problems, facts


def update_state(state, problems, facts, confirm):
    """Advance the per-problem counters; return the messages to send."""
    messages = []
    seen = state.setdefault("problems", {})
    for key, message in problems.items():
        entry = seen.setdefault(key, {"count": 0, "alerted": False})
        entry["count"] += 1
        entry["message"] = message
        if entry["count"] >= confirm and not entry["alerted"]:
            entry["alerted"] = True
            messages.append(("ALERT", message))
    for key in list(seen):
        if key not in problems:
            if seen[key].get("alerted"):
                messages.append(("RECOVERED", f"Cleared: {seen[key]['message']}"))
            del seen[key]
    commit = facts.get("commit")
    if commit and state.get("commit") and commit != state["commit"]:
        messages.append(("DEPLOYED", f"Now running {commit} (was {state['commit']})"))
    if commit:
        state["commit"] = commit
    return messages


def send(messages, facts, args):
    kinds = sorted({kind for kind, _ in messages})
    subject = f"[mosaic-probe] {'/'.join(kinds)}: {messages[0][1][:90]}"
    body = "\n".join(f"{kind}: {text}" for kind, text in messages)
    body += f"\n\nSpace: {args.url}\nFacts: {json.dumps(facts)}\n"
    if not args.email:
        print(subject)
        print(body)
        return
    mail = EmailMessage()
    mail["Subject"] = subject
    mail["To"] = args.email
    mail["From"] = args.sender or args.email
    mail.set_content(body)
    subprocess.run([args.sendmail, "-t", "-oi"], input=mail.as_bytes(), check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--space", default="raylim/mosaic")
    parser.add_argument("--url", default="https://raylim-mosaic.hf.space")
    parser.add_argument("--email", help="send messages here (else print them)")
    parser.add_argument(
        "--from", dest="sender", help="sender address (default: --email)"
    )
    parser.add_argument("--sendmail", default="/usr/sbin/sendmail")
    parser.add_argument(
        "--confirm", type=int, default=3, help="consecutive runs before alerting"
    )
    parser.add_argument("--max-job-minutes", type=int, default=100)
    parser.add_argument("--e2e-dir", help="hf_e2e_out directory of the e2e check")
    parser.add_argument("--e2e-max-age-days", type=float, default=4)
    parser.add_argument(
        "--state-file",
        default=str(Path.home() / ".cache" / "mosaic-hf-probe" / "state.json"),
    )
    args = parser.parse_args(argv)

    token = os.environ.get("HF_TOKEN")
    if not token:
        token_file = Path.home() / ".cache" / "huggingface" / "token"
        token = token_file.read_text().strip() if token_file.exists() else None

    state_path = Path(args.state_file)
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    problems, facts = check(args, token)
    messages = update_state(state, problems, facts, args.confirm)
    if messages:
        send(messages, facts, args)
    state["last_run"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    state["last_facts"] = facts
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    os.replace(tmp, state_path)


if __name__ == "__main__":
    sys.exit(main())
