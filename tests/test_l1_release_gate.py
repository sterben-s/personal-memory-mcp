"""L1 发布门槛只用虚构仓验证用户可观察的检索契约。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_l1_release.py"


def run_gate(root: Path, *args: str) -> tuple[int, dict]:
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "PATH", "TEMP", "TMP") if k in os.environ}
    env.update(HOME=str(root), USERPROFILE=str(root), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    result = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(SCRIPT), *args],
        cwd=root, env=env, capture_output=True, encoding="utf-8", timeout=120,
    )
    assert result.stdout, result.stderr
    return result.returncode, json.loads(result.stdout)


@pytest.fixture(scope="module")
def lexical_report(tmp_path_factory) -> dict:
    code, report = run_gate(tmp_path_factory.mktemp("l1"))
    assert code == 0, report
    return report


@pytest.mark.parametrize("route", ["ordinary_search", "forward_retrieval", "project_opening"])
def test_old_value_question_and_opening_deliver_same_pending_change(lexical_report, route):
    checks = lexical_report["checks"]
    result = checks[route]
    assert result["passed"] is True
    assert result.get("first_id") == checks["ordinary_search"]["expected_id"]
    assert result["text"] == "茶叶包装防潮现在统一改用铝罐。"
    assert result["source_kind"] == "explicit_note"
    if route == "forward_retrieval":
        assert result["matched_by"] == ["next_step"]


def test_superseded_topic_resolves_only_to_short_current_text(lexical_report):
    check = lexical_report["checks"]["supersedes_short_correction"]
    assert check["passed"] is True
    assert check.get("texts") == ["改用陶罐。"] * 3
    assert check["other_project_ids"] == []


def test_short_topic_requires_project_to_promote_pending_choice(lexical_report):
    check = lexical_report["checks"]["short_topic_project_scope"]
    assert check["passed"] is True
    assert check.get("scoped") == ["日报改用电子版。"] * 3
    assert check["unscoped"] == "日报用纸质版。"


def test_temporary_and_unresolved_changes_do_not_replace_formal_value(lexical_report):
    check = lexical_report["checks"]["temporary_and_unresolved_ignored"]
    assert check["passed"] is True
    assert check.get("texts") == ["茶叶包装防潮用纸袋。"] * 3
    assert check["unresolved_beyond_snippet"] is True


def test_budget_that_fits_old_value_cannot_leak_it_when_new_value_is_too_long(lexical_report):
    check = lexical_report["checks"]["budget_rejects_old_value"]
    assert check["passed"] is True
    assert check.get("old_fits") is True
    assert check["full_first_id"] == check["new_id"]
    assert check["units"] <= check["limit"] < check["full_units"]
    assert check["budget_truncated"] is True and check["returned_ids"] == []


def test_harvest_named_writers_remain_explicit_while_passive_files_stay_out(lexical_report):
    check = lexical_report["checks"]["source_agent_isolation"]
    assert check["passed"] is True
    assert {"harvest", "harvest-client", "harvest client"} <= set(check["agents"])
    assert check["passive_promoted_ids"] == []


def test_without_cache_does_not_claim_semantic_comparison_passed(lexical_report):
    assert lexical_report["passed"] is True
    assert lexical_report["lexical_passed"] is True
    assert lexical_report["semantic"]["status"] == "not_run"
    assert lexical_report["semantic"]["passed"] is False


def test_requested_empty_cache_cannot_pass_semantic_gate(tmp_path):
    cache = tmp_path / "empty-cache"
    cache.mkdir()
    code, report = run_gate(tmp_path, "--cache-dir", str(cache))
    assert code == 1
    assert report["lexical_passed"] is True
    assert report["semantic"]["status"] in {"failed", "not_run"}
    assert report["semantic"]["passed"] is False
    assert report["passed"] is False
