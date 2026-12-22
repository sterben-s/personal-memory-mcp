"""用隔离的虚构导出验证名单预检和会话身份差异。"""

import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from personal_memory import config, models
from personal_memory.harvest import wechat
from personal_memory.harvest.base import HarvestCursor
from personal_memory.storage.markdown_io import serialize_document


WORK = "虚构甲组"
PERSONAL = "虚构乙组"
PROJECT = "虚构星系项目"
MESSAGE = {"msg_id": "fixture-message", "content": "虚构正文，提到虚构星系项目和虚构轨道项目"}


def _sid(identity):
    return "wechat-" + sha256(identity.encode("utf-8")).hexdigest()[:24]


def _json(path, identity, name, rows=None):
    path.write_text(json.dumps({"chat_info": {"talker_id": identity, "nick_name": name},
                                "messages": [MESSAGE] if rows is None else rows}), encoding="utf-8")
    return path


@pytest.mark.parametrize(("values", "known", "code"), [
    ({"work_contacts": [" Fictional-A ", "fictional-a"], "personal_contacts": ["FICTIONAL-A"]},
     None, "duplicate_across_lists"),
    ({"contact_projects": {f" {PERSONAL} ": PROJECT}}, None, "personal_bound_to_project"),
    ({"contact_projects": {"fixture-unlisted": PROJECT}}, None, "contact_project_not_whitelisted"),
    ({"contact_projects": {WORK: "wechat-work"}}, None, "contact_project_reserved"),
    ({"contact_projects": {WORK: "wechat-personal"}}, None, "contact_project_reserved"),
    ({"contact_projects": {WORK: " "}}, None, "contact_project_reserved"),
    ({"work_project": "fixture-container", "contact_projects": {WORK: "fixture-container"}},
     None, "contact_project_reserved"),
    ({"contact_projects": {WORK: PROJECT}}, set(), "contact_project_unknown"),
    ({"contact_projects": {WORK: PROJECT}}, {PROJECT}, None),
    ({"contact_projects": {WORK: PROJECT}}, None, None),
])
def test_config_validation_is_redacted(values, known, code):
    assert hasattr(config, "validate_wechat_config")
    wcfg = config.WeChatHarvestConfig(**({"work_contacts": [WORK], "personal_contacts": [PERSONAL]} | values))

    issues = config.validate_wechat_config(wcfg, known_projects=known)

    assert [item["code"] for item in issues] == ([code] if code else [])
    for issue in issues:
        assert set(issue) == {"code", "severity", "message"}
        assert issue["severity"] == "error"
        text = json.dumps(issue, ensure_ascii=False)
        assert all(value.casefold() not in text.casefold() for value in (WORK, PERSONAL, PROJECT, "fictional-a"))


def test_scan_reuses_import_identity_and_counts_files_without_writes(tmp_path):
    assert hasattr(wechat, "scan_export_identities")
    wcfg = config.WeChatHarvestConfig(enabled=True, export_dir=tmp_path, work_contacts=[WORK],
                                      personal_contacts=[PERSONAL])
    work = _json(tmp_path / "work.json", "fixture-work", WORK, [MESSAGE, MESSAGE])
    sync_dir = tmp_path / "moect-mcp-sync"
    sync_dir.mkdir()
    _json(sync_dir / "session-fixture.json", "fixture-personal", PERSONAL, [])
    hidden = sync_dir / ".sync_state.json"
    hidden.write_text("{}", encoding="utf-8")
    (tmp_path / "supplement.csv").write_text(f"talker_id,room_name,text\nfixture-work,{WORK},虚构正文\n",
                                             encoding="utf-8")
    unknown = tmp_path / "unlisted.jsonl"
    unknown.write_text(json.dumps({"chat_info": {"talker_id": "fixture-unlisted", "name": "fixture_account"}}),
                       encoding="utf-8")
    before = {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in tmp_path.rglob("*") if path.is_file()}

    result = wechat.scan_export_identities(wcfg)

    sid = wechat.WeChatSource(wcfg).read_increment(work, HarvestCursor()).session_id
    assert sid == _sid("fixture-work")
    assert result == {"sessions": {
        sid: {"session_id": sid, "scope": "work_aggregate", "project": "wechat-work", "conversation_name": WORK,
              "source_count": 2, "conflict": False, "conflict_reason": "", "unmatched": False},
        _sid("fixture-personal"): {"session_id": _sid("fixture-personal"), "scope": "personal",
                                   "project": "wechat-personal", "conversation_name": PERSONAL, "source_count": 1,
                                   "conflict": False, "conflict_reason": "", "unmatched": False},
        _sid("fixture-unlisted"): {"session_id": _sid("fixture-unlisted"), "scope": "unknown", "project": "",
                                   "conversation_name": "", "source_count": 1, "conflict": False,
                                   "conflict_reason": "", "unmatched": True},
    }, "conflicts": [], "unmatched_count": 1, "scanned_files": 4}
    assert before == {path: (path.stat().st_mtime_ns, path.read_bytes())
                      for path in tmp_path.rglob("*") if path.is_file()}


@pytest.mark.parametrize(("names", "ids", "work", "personal", "bindings"), [
    ([WORK, WORK], ["fixture-a", "fixture-a"], [WORK], [WORK], {}),
    ([WORK, WORK], ["fixture-a", "fixture-b"], [WORK], [], {}),
    ([WORK, "虚构旧名称"], ["fixture-a", "fixture-a"], [WORK], [], {}),
    ([WORK, PERSONAL], ["fixture-a", "fixture-a"], [WORK], [PERSONAL], {}),
    ([PERSONAL, PERSONAL], ["fixture-a", "fixture-a"], [], [PERSONAL], {PERSONAL: PROJECT}),
    ([WORK, WORK], ["fixture-a", "fixture-a"], [WORK, "fixture-a"], [],
     {WORK: PROJECT, "fixture-a": "虚构轨道项目"}),
])
def test_scan_quarantines_ambiguous_identity(tmp_path, names, ids, work, personal, bindings):
    assert hasattr(wechat, "scan_export_identities")
    for index, (identity, name) in enumerate(zip(ids, names, strict=True)):
        _json(tmp_path / f"export-{index}.json", identity, name)
    wcfg = config.WeChatHarvestConfig(export_dir=tmp_path, work_contacts=work, personal_contacts=personal,
                                      contact_projects=bindings)

    result = wechat.scan_export_identities(wcfg)

    assert set(result["sessions"]) == {_sid(identity) for identity in ids}
    assert len(result["conflicts"]) == len(result["sessions"])
    for row in result["sessions"].values():
        assert (row["scope"], row["project"], row["conflict"], row["unmatched"]) == ("unknown", "", True, False)
        assert row["conflict_reason"]


def test_scan_quarantines_conflicting_header_and_message_id(tmp_path):
    assert hasattr(wechat, "scan_export_identities")
    _json(tmp_path / "mismatch.json", "fixture-header", WORK,
          [MESSAGE, MESSAGE | {"talker_id": "fixture-message-chat", "room_name": PERSONAL}])
    wcfg = config.WeChatHarvestConfig(export_dir=tmp_path, work_contacts=[WORK], personal_contacts=[PERSONAL])

    result = wechat.scan_export_identities(wcfg)

    assert set(result["sessions"]) == {_sid("fixture-header"), _sid("fixture-message-chat")}
    assert all(row["conflict"] and row["scope"] == "unknown" for row in result["sessions"].values())


def test_scan_ignores_directory_as_authority_and_keeps_multi_project_group_aggregated(tmp_path):
    assert hasattr(wechat, "scan_export_identities")
    folder = tmp_path / WORK
    folder.mkdir()
    (folder / "c1.js").write_text('window.__wxChunk = [{"session":"fixture-folder","text":"虚构甲组"}];',
                                   encoding="utf-8")
    (folder / "transcript.txt").write_text(f"[2026-01-01 02:00:00] {WORK}: {MESSAGE['content']}\n", encoding="utf-8")
    aggregate = tmp_path / "group"
    aggregate.mkdir()
    (aggregate / "index.html").write_text(f"<title>{WORK}</title>", encoding="utf-8")
    (aggregate / "c2.js").write_text("window.__wxChunk = " + json.dumps([
        {"session": "fixture-work", "text": MESSAGE["content"], "project": PROJECT},
        {"session": "fixture-work", "text": "虚构的另一项目", "project": "虚构轨道项目"},
    ]), encoding="utf-8")
    _json(tmp_path / "direct.json", "fixture-direct", "虚构定向组")
    wcfg = config.WeChatHarvestConfig(export_dir=tmp_path, work_contacts=[WORK, "fixture-direct"],
                                      contact_projects={"fixture-direct": PROJECT})

    result = wechat.scan_export_identities(wcfg)

    assert result["scanned_files"] == 4
    for identity in ("fixture-folder", WORK):
        row = result["sessions"][_sid(identity)]
        assert (row["scope"], row["project"], row["conversation_name"], row["unmatched"]) == ("unknown", "", "", True)
    row = result["sessions"][_sid("fixture-work")]
    assert (row["scope"], row["project"], row["conflict"]) == ("work_aggregate", "wechat-work", False)
    row = result["sessions"][_sid("fixture-direct")]
    assert (row["scope"], row["project"]) == ("work_direct", PROJECT)


def test_scan_quarantines_direct_and_aggregate_routes_for_the_same_session(tmp_path):
    (tmp_path / "alias.json").write_text(json.dumps({
        "chat_info": {"talker_id": "fixture-work", "nick_name": WORK, "remark": "虚构定向别名"},
        "messages": [MESSAGE],
    }), encoding="utf-8")
    _json(tmp_path / "name-only-export.json", "fixture-work", WORK)
    wcfg = config.WeChatHarvestConfig(export_dir=tmp_path, work_contacts=[WORK, "虚构定向别名"],
                                      contact_projects={"虚构定向别名": PROJECT})

    row = wechat.scan_export_identities(wcfg)["sessions"][_sid("fixture-work")]

    assert (row["conflict"], row["scope"], row["project"]) == (True, "unknown", "")


def test_scan_quarantines_path_derived_id_colliding_with_declared_identity(tmp_path):
    folder = tmp_path / WORK
    folder.mkdir()
    (folder / "transcript.txt").write_text("[2026-01-01 02:00:00] 虚构发言人: 虚构正文\n", encoding="utf-8")
    _json(tmp_path / "declared.json", WORK, "虚构声明名")
    wcfg = config.WeChatHarvestConfig(export_dir=tmp_path, work_contacts=[WORK])

    result = wechat.scan_export_identities(wcfg)

    row = result["sessions"][_sid(WORK)]
    assert row["source_count"] == 2
    assert (row["conflict"], row["scope"], row["project"]) == (True, "unknown", "")


def _manifest_export(root, folder_name, identity, name, *, chunk_session=""):
    folder = root / folder_name
    folder.mkdir(parents=True)
    manifest = {"application": "Moect", "session": identity, "name": name, "chunks": ["c000001.js"]}
    (folder / "index.html").write_text("<title>聊天记录</title><script>\nconst manifest="
                                       + json.dumps(manifest) + ";\n</script>", encoding="utf-8")
    (folder / "c000001.js").write_text("window.__wxChunk=" + json.dumps([
        {"session": chunk_session, "text": "虚构正文", "create_time": 1797748205},
    ]), encoding="utf-8")
    return folder


def test_moect_manifest_bridges_only_official_and_historical_ids(tmp_path):
    folder = _manifest_export(tmp_path, "0001 虚构旧目录名", "fixture-manifest", WORK)
    (folder / "c000002.js").write_text('window.__wxChunk=[{"text":"虚构分片"}];', encoding="utf-8")
    wcfg = config.WeChatHarvestConfig(export_dir=tmp_path, work_contacts=[WORK])

    result = wechat.scan_export_identities(wcfg)

    canonical = _sid("fixture-manifest")
    legacy = {_sid(WORK), _sid("虚构旧目录名")}
    assert set(result["sessions"]) == {canonical, *legacy}
    assert result["scanned_files"] == 2 and not result["conflicts"]
    for row in result["sessions"].values():
        assert (row["scope"], row["project"], row["conversation_name"], row["source_count"]) == (
            "work_aggregate", "wechat-work", WORK, 2,
        )
    assert all(result["sessions"][sid]["canonical_session_id"] == canonical for sid in legacy)
    directory_only = config.WeChatHarvestConfig(export_dir=tmp_path, work_contacts=["虚构旧目录名"])
    assert all(row["scope"] == "unknown" for row in wechat.scan_export_identities(directory_only)["sessions"].values())


@pytest.mark.parametrize("shared_name", [False, True])
def test_moect_manifest_quarantines_colliding_legacy_ids(tmp_path, shared_name):
    second = WORK if shared_name else PERSONAL
    _manifest_export(tmp_path, "page-a/0001 虚构旧目录名", "fixture-alpha", WORK)
    _manifest_export(tmp_path, "page-b/0002 虚构旧目录名", "fixture-beta", second)
    wcfg = config.WeChatHarvestConfig(export_dir=tmp_path, work_contacts=[WORK, second])

    result = wechat.scan_export_identities(wcfg)

    collided = {_sid("虚构旧目录名"), *({_sid(WORK)} if shared_name else set())}
    assert collided <= set(result["conflicts"])
    for sid in collided:
        row = result["sessions"][sid]
        assert (row["scope"], row["project"], row["conflict"], row["source_count"]) == ("unknown", "", True, 2)
        assert "canonical_session_id" not in row
    if not shared_name:
        assert all(result["sessions"][_sid(stable)]["scope"] == "work_aggregate"
                   for stable in ("fixture-alpha", "fixture-beta"))


def test_moect_manifest_conflicting_chunk_cannot_approve_legacy_identity(tmp_path):
    _manifest_export(tmp_path, "0001 虚构旧目录名", "fixture-manifest", WORK, chunk_session="fixture-other")
    wcfg = config.WeChatHarvestConfig(export_dir=tmp_path, work_contacts=[WORK])

    result = wechat.scan_export_identities(wcfg)

    assert result["sessions"][_sid("fixture-manifest")]["conflict"]
    assert result["sessions"][_sid("fixture-other")]["conflict"]
    assert _sid(WORK) not in result["sessions"]
    assert _sid("虚构旧目录名") not in result["sessions"]


@pytest.mark.parametrize("stable_id", ["", "fixture-stable"])
def test_shared_remark_cannot_hide_renamed_conversation(tmp_path, stable_id):
    for index, name in enumerate(("虚构旧名", "虚构新名")):
        (tmp_path / f"copy-{index}.json").write_text(json.dumps({
            "chat_info": {"talker_id": stable_id, "remark": WORK, "nick_name": name}, "messages": [MESSAGE],
        }), encoding="utf-8")
    wcfg = config.WeChatHarvestConfig(export_dir=tmp_path, work_contacts=[WORK])

    row = wechat.scan_export_identities(wcfg)["sessions"][_sid(stable_id or WORK)]

    assert (row["conflict"], row["scope"], row["project"]) == (True, "unknown", "")


def test_name_only_independent_exports_are_not_treated_as_one_conversation(tmp_path):
    _json(tmp_path / "fixture-one.json", "", WORK)
    _json(tmp_path / "fixture-two.json", "", WORK)
    wcfg = config.WeChatHarvestConfig(export_dir=tmp_path, work_contacts=[WORK])

    row = wechat.scan_export_identities(wcfg)["sessions"][_sid(WORK)]

    assert (row["source_count"], row["conflict"], row["scope"], row["project"]) == (2, True, "unknown", "")


def test_custom_work_container_cannot_grant_work_aggregate(tmp_path):
    _json(tmp_path / "work.json", "fixture-work", WORK)
    wcfg = config.WeChatHarvestConfig(export_dir=tmp_path, work_contacts=[WORK], work_project="fictional-container")

    row = wechat.scan_export_identities(wcfg)["sessions"][_sid("fixture-work")]

    assert (row["scope"], row["project"]) == ("unknown", "")


@pytest.mark.parametrize("second_project", [PROJECT, "虚构轨道项目"])
def test_normalized_binding_keys_must_agree(second_project):
    wcfg = config.WeChatHarvestConfig(work_contacts=["FictionalTeam"], contact_projects={
        " FictionalTeam ": PROJECT, "fictionalteam": second_project,
    })

    issues = config.validate_wechat_config(wcfg, known_projects={PROJECT, second_project})

    assert [(issue["code"], issue["severity"]) for issue in issues] == (
        [] if second_project == PROJECT else [("conflicting_contact_project", "error")]
    )


@pytest.mark.parametrize(("work", "personal", "binding", "code"), [
    (["FictionalTeam"], [], '" FictionalTeam " = "虚构星系项目"\nfictionalteam = "虚构轨道项目"',
     "conflicting_contact_project"),
    ([WORK], [WORK], "", "duplicate_across_lists"),
    ([WORK], [PERSONAL], f'"{PERSONAL}" = "{PROJECT}"', "personal_bound_to_project"),
    ([WORK], [], f'"{WORK}" = "{PROJECT}"', "contact_project_unknown"),
    ([WORK], [], f'"{WORK}" = "{PROJECT}"', ""),
])
def test_sync_checks_config_before_starting_or_writing(tmp_path, work, personal, binding, code):
    exports = tmp_path / "exports"
    exports.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    if not code or code == "personal_bound_to_project":
        (repo / "projects").mkdir()
        doc = models.MemoryDocument(id="proj_fixture", bucket="projects", rel_path="projects/demo.md",
                                    title=PROJECT, body="虚构项目卡", project=PROJECT)
        (repo / doc.rel_path).write_text(serialize_document(doc), encoding="utf-8")
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(f"[harvest.wechat]\nenabled = true\nexport_dir = {json.dumps(exports.as_posix())}\n"
                        f"work_contacts = {json.dumps(work, ensure_ascii=False)}\n"
                        f"personal_contacts = {json.dumps(personal, ensure_ascii=False)}\n"
                        f"[harvest.wechat.contact_projects]\n{binding}\n", encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts" / "sync_moect_mcp.py"
    before = sorted(repo.rglob("*"))

    result = subprocess.run([sys.executable, "-B", str(script), "--json", "--config", str(cfg_path),
                             "--repo", str(repo), "--moect-mcp", str(tmp_path / "absent-fixture.exe")],
                            capture_output=True, timeout=15, env=os.environ | {"PYTHONUTF8": "1"})

    summary = json.loads(result.stdout)
    assert result.returncode == 1 and summary["status"] == "error"
    if code:
        assert code in summary["error"]
    else:
        assert "找不到 Moect MCP" in summary["error"]
    assert all(value not in summary["error"] for value in (WORK, PERSONAL, PROJECT, str(exports)))
    assert not list(exports.iterdir())
    assert sorted(repo.rglob("*")) == before
