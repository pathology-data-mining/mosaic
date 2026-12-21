#!/bin/bash
# Run the Claude health-check agent against the deployed Mosaic HF Space.
#
# Runs scripts/hf_space_e2e.py (which factory-restarts the Space once on HF
# infrastructure failures), then hands report.json to a Claude agent that
# diagnoses failures and files/updates a Jira issue labelled "mosaic-hf-e2e"
# (via the Atlassian MCP server configured in Claude Code). The check runs
# outside the agent because it can take up to an hour, longer than an agent
# Bash call is allowed to run. The agent's instructions are in
# scripts/hf_space_e2e_agent_prompt.md.
#
# The check runs in an Apptainer image (scripts/hf_space_e2e.def: the official
# Playwright image plus the Python package), so it does not depend on the
# node's system libraries; several nodes lack the ones headless Chromium
# needs. The image is built once to $E2E_IMAGE (needs `--fakeroot` builds).
#
# Schedule from cron by submitting it as a SLURM job (scrontab may be
# disabled), e.g. every 3 days at 09:00 local time:
#
#   0 9 */3 * * cd /path/to/mosaic && /usr/bin/sbatch --mail-type=FAIL \
#       --mail-user=you@mskcc.org scripts/hf_space_e2e_agent.sh
#
# cron does not read ~/.bashrc, so the script first sources
# $MOSAIC_E2E_ENV (default ~/.config/mosaic-hf-e2e.env) if it exists. Put
# PATH additions (claude, apptainer) and credentials there.
#
# Required environment:
#   JIRA_PROJECT  Jira project key for failure tickets
#   JIRA_ASSIGNEE Jira username new tickets are assigned to (optional)
#   HF_TOKEN      Token with write access to raylim/mosaic (for the restart);
#                 read from ~/.cache/huggingface/token if unset
#   JIRA_*        Credentials for the mcp-atlassian server, if it reads them
#                 from the environment
#   CLAUDE_CODE_OAUTH_TOKEN  Long-lived token from `claude setup-token`
#                 (recommended): the saved login can expire between runs
#                 ("OAuth session expired", 2026-12-16), and the agent
#                 then never runs
#   E2E_IMAGE     Apptainer image to run the check in (optional; default
#                 ~/.cache/mosaic-hf-e2e/mosaic-hf-e2e-playwright-1.58.0.sif)
#
# Exits non-zero when the Space check fails, so `--mail-type=FAIL` emails you.

#SBATCH --job-name=mosaic-hf-e2e
#SBATCH --partition=hpc
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=logs/hf_e2e_%j.out

set -euo pipefail

# Under sbatch the script runs from a spool copy, so prefer the submit dir.
REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_DIR"

ENV_FILE="${MOSAIC_E2E_ENV:-$HOME/.config/mosaic-hf-e2e.env}"
# shellcheck source=/dev/null
[[ -f "$ENV_FILE" ]] && source "$ENV_FILE"

: "${JIRA_PROJECT:?Set JIRA_PROJECT to the Jira project key}"
if [[ -z "${HF_TOKEN:-}" && -f "$HOME/.cache/huggingface/token" ]]; then
    HF_TOKEN="$(<"$HOME/.cache/huggingface/token")"
fi
: "${HF_TOKEN:?Set HF_TOKEN (needs write access to raylim/mosaic)}"

RUN_DIR="$REPO_DIR/hf_e2e_out/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$RUN_DIR"
export RUN_DIR JIRA_PROJECT HF_TOKEN JIRA_ASSIGNEE="${JIRA_ASSIGNEE:-}"  # HF_TOKEN is withheld from the agent below

# Keep the comparison refs fresh for diagnosis; never touches the work tree.
git fetch --quiet origin main 2>/dev/null || true
git fetch --quiet hf main 2>/dev/null || true

# Bump the file name when scripts/hf_space_e2e.def changes so a fresh image is built.
E2E_IMAGE="${E2E_IMAGE:-$HOME/.cache/mosaic-hf-e2e/mosaic-hf-e2e-playwright-1.58.0.sif}"
if [[ ! -f "$E2E_IMAGE" ]]; then
    echo "Building $E2E_IMAGE from scripts/hf_space_e2e.def"
    mkdir -p "$(dirname "$E2E_IMAGE")"
    APPTAINER_CACHEDIR="$(mktemp -d)"
    export APPTAINER_CACHEDIR
    # Build to a temp name so a concurrent or interrupted build never leaves a
    # partial image in place.
    apptainer build --fakeroot "$E2E_IMAGE.$$.tmp" scripts/hf_space_e2e.def
    mv "$E2E_IMAGE.$$.tmp" "$E2E_IMAGE"
    rm -rf "$APPTAINER_CACHEDIR"
fi

echo "Mosaic HF Space e2e — run dir: $RUN_DIR"
E2E_STATUS=0
# E2E_EXTRA_ARGS: extra hf_space_e2e.py flags, e.g. to test the failure path.
# shellcheck disable=SC2086
apptainer exec --bind "$REPO_DIR" --pwd "$REPO_DIR" "$E2E_IMAGE" \
    python3 scripts/hf_space_e2e.py --out-dir "$RUN_DIR" --restart-on-infra-error \
    ${E2E_EXTRA_ARGS:-} 2>&1 | tee "$RUN_DIR/e2e.log" || E2E_STATUS=$?
if [[ ! -f "$RUN_DIR/report.json" ]]; then
    echo "hf_space_e2e.py produced no report.json (exit $E2E_STATUS)" >&2
    exit 1
fi

ALLOWED_TOOLS=(
    "Read" "Grep" "Glob"
    "Bash(curl -s https://huggingface.co/api/spaces/:*)"
    "Bash(git log:*)" "Bash(git show:*)"
    "Bash(ls:*)" "Bash(jq:*)"
    "mcp__atlassian__jira_search"
    "mcp__atlassian__jira_get_issue"
    "mcp__atlassian__jira_create_issue"
    "mcp__atlassian__jira_add_comment"
)

# mcp-atlassian starts through uvx; give it longer than the default to connect
# (it timed out on 2026-12-19 and the failure went unreported).
export MCP_TIMEOUT="${MCP_TIMEOUT:-120000}"
if [[ -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" ]]; then
    echo "CLAUDE_CODE_OAUTH_TOKEN is unset; using the saved Claude login" >&2
fi

env -u HF_TOKEN claude -p "$(<scripts/hf_space_e2e_agent_prompt.md)" \
    --model "${CLAUDE_MODEL:-claude-sonnet-5}" \
    --allowedTools "${ALLOWED_TOOLS[@]}" \
    --output-format text | tee "$RUN_DIR/agent.log"

exit "$E2E_STATUS"
