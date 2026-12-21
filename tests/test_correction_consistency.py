"""更正后的现行事实与证据边界。只用虚构临时仓，不启动网络服务。"""

import pytest

from personal_memory.mcp_server import tools
from personal_memory.mcp_server.activation import activate_memories
from personal_memory.storage.repo import write_episodic_note_with_bytes
from personal_memory.ui.server import RequestError, correct_doc, search_docs


@pytest.mark.parametrize("target", ["episodic", "project"])
@pytest.mark.parametrize("via_ui", [False, True])
def test_correct_current_fact_without_carrying_old_labels(memory_cfg, target, via_ui):
    cfg = memory_cfg
    old = tools.memory_write(cfg, target, "小周偏爱陶艺", "小周原来报陶艺班。", project="社团",
                             tags=["陶艺", "小周"], valid_until="2099-01-01")
    if via_ui:
        ref = correct_doc(cfg, old["id"], {"content": "小林偏爱摄影。"}, background=None)["doc_id"]
    else:
        ref = tools.memory_correct(cfg, old["id"], "supersede", new_content="小林偏爱摄影。")["replacement_id"]
    card = tools.memory_read(cfg, ref)
    assert "小林偏爱摄影" in card["title"]
    assert not {"陶艺", "小周"}.intersection(card["tags"])
    assert (card["project"], card["valid_until"]) == ("社团", "2099-01-01")
    hit, = tools.memory_search(cfg, "摄影")["hits"]
    preview, = activate_memories(cfg, "小林偏爱摄影", "摄影", project="社团")["hits"]
    assert hit["id"] == preview["id"] == ref
    opening = tools.memory_bootstrap(cfg, project="社团")
    for text in ("小周", "陶艺"):
        assert text not in str((opening, hit, preview))
    if target == "project":
        assert ref == old["id"] and "小周原来报陶艺班" in card["content"].split("## 更正前记录")[1]
    else:
        assert not tools.memory_search(cfg, "陶艺")["hits"]
        assert ref != old["id"] and tools.memory_read(cfg, old["id"])["status"] == "superseded"


@pytest.mark.parametrize("target", ["episodic", "project"])
def test_explicit_title_survives_both_entry_points(memory_cfg, target):
    cfg = memory_cfg
    old = tools.memory_write(cfg, target, "茶点", "饼干", project="茶社")
    new = tools.memory_correct(cfg, old["id"], "supersede", "午后茶点", "红茶配松饼。")
    assert tools.memory_read(cfg, new["replacement_id"])["title"] == "午后茶点"
    data = {"content": "改为薄荷茶。", "title": "  夏季饮品  "}
    ui = correct_doc(cfg, new["replacement_id"], data, background=None)
    assert tools.memory_read(cfg, ui["doc_id"])["title"] == "夏季饮品"
    with pytest.raises(RequestError):
        correct_doc(cfg, ui["doc_id"], {**data, "title": "sk-" + "a" * 24}, background=None)


def test_project_list_separates_current_summary_from_history(memory_cfg):
    cfg = memory_cfg
    old = tools.memory_write(cfg, "project", "旧日活动", "小周选陶艺。", project="社团")
    tools.memory_correct(cfg, old["id"], "supersede", new_content="小林选摄影。")
    item, = search_docs(cfg, "", category="projects")["items"]
    assert "摄影" in item["snippet"] and "陶艺" not in item["snippet"]
    for item in (search_docs(cfg, "陶艺")["items"][0], tools.memory_search(cfg, "陶艺")["hits"][0]):
        assert "更正前" in item["snippet"]


def test_generated_title_is_single_line_bounded_and_redacted(memory_cfg):
    cfg = memory_cfg
    old = tools.memory_write(cfg, "episodic", "旧题", "旧内容")
    content = "## 小林偏爱摄影 " + "sk-" + "a" * 24 + "。下一句" + "长" * 400
    result = tools.memory_correct(cfg, old["id"], "supersede", "   ", content)
    card = tools.memory_read(cfg, result["replacement_id"])
    assert card["title"].startswith("小林偏爱摄影") and len(card["title"]) <= 80
    assert "下一句" not in card["title"] and "a" * 16 not in str(card)


@pytest.mark.parametrize("kind", ["summary", "temporary", "user_quote", "inference"])
def test_read_reports_declared_evidence_and_traces_manual_correction(memory_cfg, kind):
    cfg = memory_cfg
    doc, _, _ = write_episodic_note_with_bytes(cfg.memory_repo, "采风", "用户：去看山。", source_agent="dream",
                                 extra_meta={"source_ids": ["inb_20261201_12345678"], "evidence_kind": kind})
    fixed = tools.memory_correct(cfg, doc.id, "supersede", new_content="去看海。")
    current = tools.memory_read(cfg, fixed["replacement_id"])
    assert current["supersedes"] == [doc.id] and current["evidence_kind"] == "manual_correction"
    assert current["source_ids"] == [] and "inb_20261201_12345678" not in str(current)
    old = tools.memory_read(cfg, current["supersedes"][0])
    assert old["source_ids"] == ["inb_20261201_12345678"] and old["evidence_kind"] == kind
    assert old["source_status"] == "declared_unverified"


def test_legacy_and_invalid_evidence_do_not_infer_user_quote(memory_cfg):
    cfg = memory_cfg
    secret = "sk-" + "b" * 28
    for fields, expected in [({}, []), ({"source_id": "old_1"}, ["old_1"]),
                             ({"source_ids": [secret, "../fake", {}, 2], "evidence_kind": [secret]}, [])]:
        doc, _, _ = write_episodic_note_with_bytes(cfg.memory_repo, "出处", "用户：虚构示例。", extra_meta=fields)
        page = tools.memory_read(cfg, doc.id)
        assert page["source_ids"] == expected and page["evidence_kind"] == "unknown"
        assert page["source_status"] == ("declared_unverified" if expected else "unverifiable")
        assert secret not in str(page)


def test_provenance_fits_read_page_without_truncating_an_id(memory_cfg):
    sources = ["inb_" + "a" * 85 + str(i) for i in range(200)]
    doc, _, _ = write_episodic_note_with_bytes(memory_cfg.memory_repo, "采风", "山" * 6500, extra_meta={"source_ids": sources})
    page = tools.memory_read(memory_cfg, doc.id)
    assert page["source_ids"] and page["source_ids"] == sources[:len(page["source_ids"])]
    assert page["source_ids_truncated"] and tools._estimate_tokens(page) <= 6400
    assert page["next_offset"] and len(page["content"]) <= 6000

@pytest.mark.parametrize("target", ["episodic", "project"])
@pytest.mark.parametrize("via_ui", [False, True])
def test_correction_refreshes_enabled_opening_only(memory_cfg, monkeypatch, target, via_ui):
    from personal_memory.config import PublishConfig
    from personal_memory.storage import publish

    cfg = memory_cfg
    output = cfg.memory_repo.parent / "fake-opening.md"
    cfg.publish = PublishConfig(False, None, output, None)
    old = tools.memory_write(cfg, target, "小周偏爱陶艺", "小周偏爱陶艺。", project="社团")

    def snapshot(local):
        assert local.publish.enabled and local.publish.claude_rule_file == output
        output.write_text(publish.render_memory_snapshot(local), encoding="utf-8")
        return {"status": "ok", "updated": ["fiction"], "errors": []}

    monkeypatch.setattr(publish, "publish_memory_snapshot", snapshot)

    def correct(ref, content):
        if via_ui:
            result = correct_doc(cfg, ref, {"content": content}, background=None)
            return result["doc_id"], result
        result = tools.memory_correct(cfg, ref, "supersede", new_content=content)
        return result["replacement_id"], result

    ref, _ = correct(old["id"], "小周偏爱茶艺。")
    assert not output.exists()
    cfg.publish.enabled = True
    snapshot(cfg)
    assert "小周" in output.read_text(encoding="utf-8")
    _, result = correct(ref, "小林偏爱摄影。")
    opening = output.read_text(encoding="utf-8")
    assert "小林" in opening and "小周" not in opening
    assert result["publish_status"] == "published"


@pytest.mark.parametrize("via_ui", [False, True])
@pytest.mark.parametrize("outcome", ["partial", "exception", "skipped"])
def test_correction_reports_snapshot_problem_without_undo(memory_cfg, monkeypatch, via_ui, outcome):
    from personal_memory.config import PublishConfig
    from personal_memory.storage import publish

    cfg = memory_cfg
    old = tools.memory_write(cfg, "episodic", "路口", "向南")
    cfg.publish = PublishConfig(True, None, cfg.memory_repo.parent / "fake-opening.md", None)

    def fail(local):
        if outcome == "exception":
            raise OSError("虚构私有路径")
        if outcome == "partial":
            return {"status": "ok", "updated": ["fiction"], "errors": ["虚构私有路径"]}
        return {"status": "ok", "skipped": ["fiction"]}

    monkeypatch.setattr(publish, "publish_memory_snapshot", fail)
    if via_ui:
        result = correct_doc(cfg, old["id"], {"content": "向北"}, background=None)
        ref = result["doc_id"]
    else:
        result = tools.memory_correct(cfg, old["id"], "supersede", new_content="向北")
        ref = result["replacement_id"]
    assert tools.memory_read(cfg, ref)["content"] == "向北"
    assert result["publish_status"] == ("skipped" if outcome == "skipped" else "failed")
    assert "开场快照" in result["message"] and "虚构私有路径" not in str(result)

