# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not shutil.which("bash") or not shutil.which("jq"), reason="Requires Bash and jq"
)

# Run the real workflow script. Only the GitHub CLI is simulated; auto-merge persists between events.
_FAKE_GH = r"""
gh() {
  case "$*" in
    'api --paginate --slurp repos/org/repo/pulls/42/reviews?per_page=100') echo '[[]]' ;;
    "api --method POST repos/org/repo/pulls/42/reviews -f event=APPROVE -f commit_id=$HEAD_SHA") : ;;
    'api --paginate --slurp repos/org/repo/pulls/42/commits?per_page=100') echo "$COMMITS" ;;
    'api repos/org/repo/pulls/42') echo "$PULL" ;;
    "pr merge 42 --repo org/repo --auto --squash --match-head-commit $HEAD_SHA") printf %s 'github-actions[bot]' > enabled_by ;;
    'pr merge 42 --repo org/repo --disable-auto') rm enabled_by ;;
    *) echo "Unexpected gh command: $*" >&2; exit 1 ;;
  esac
}
"""


def _run_event(
    tmp_path: Path, head: str, author: str, *, current_head: str | None = None, verified: bool = True
) -> None:
    workflow = Path(__file__).parents[1] / ".github/workflows/automerge.yml"
    script = yaml.safe_load(workflow.read_text())["jobs"]["automerge"]["steps"][0]["run"]
    owner = tmp_path / "enabled_by"
    pull = {
        "state": "open",
        "head": {"sha": current_head or head},
        "auto_merge": {"enabled_by": {"login": owner.read_text()}} if owner.exists() else None,
    }
    commits = [{"sha": "first", "author": {"login": "dependabot[bot]"}, "commit": {"verification": {"verified": True}}}]
    if head != "first":
        commits.append({"sha": head, "author": {"login": author}, "commit": {"verification": {"verified": verified}}})
    subprocess.run(
        ["bash", "-eo", "pipefail", "-c", _FAKE_GH + script],
        cwd=tmp_path,
        env={
            "PATH": os.environ["PATH"],
            "GITHUB_REPOSITORY": "org/repo",
            "PR": "42",
            "HEAD_SHA": head,
            "COMMITS": json.dumps([commits]),
            "PULL": json.dumps(pull),
        },
        check=True,
    )


@pytest.mark.parametrize(("author", "verified"), [("maintainer", True), ("dependabot[bot]", False)])
def test_unverified_followup_revokes_workflow_auto_merge(tmp_path: Path, author: str, verified: bool) -> None:
    _run_event(tmp_path, "first", "dependabot[bot]")
    owner = tmp_path / "enabled_by"
    assert owner.read_text() == "github-actions[bot]"

    _run_event(tmp_path, "second", author, verified=verified)
    assert not owner.exists()


@pytest.mark.parametrize(("current_head", "owner"), [("newer", "github-actions[bot]"), ("second", "maintainer")])
def test_stale_event_or_manual_auto_merge_is_left_alone(tmp_path: Path, current_head: str, owner: str) -> None:
    (tmp_path / "enabled_by").write_text(owner)
    _run_event(tmp_path, "second", "maintainer", current_head=current_head)
    assert (tmp_path / "enabled_by").read_text() == owner


def test_unverified_head_without_auto_merge_is_a_noop(tmp_path: Path) -> None:
    _run_event(tmp_path, "second", "maintainer")
    assert not (tmp_path / "enabled_by").exists()
