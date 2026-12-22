"""使用虚构导出文件验证微信收割契约。"""

import json
import os
import subprocess
from dataclasses import fields
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from personal_memory.harvest.base import HarvestCursor, chunk_turns, iter_harvest_user_turns, run_harvest
from personal_memory.harvest.wechat import WeChatSource
from personal_memory.mcp_server.tools import memory_search


@pytest.fixture
def source_class():
    return WeChatSource


def _config(root, **changes):
    values = {
        "enabled": True,
        "export_dir": root,
        "self_names": [],
        "work_contacts": ["张经理", "产品项目群"],
        "personal_contacts": ["老王", "文件传输助手"],
        "work_project": "wechat-work",
        "personal_project": "wechat-personal",
        "contact_projects": {},
    }
    return SimpleNamespace(**(values | changes))


def _write(path: Path, data: str | list | dict, encoding="utf-8") -> Path:
    if not isinstance(data, str):
        data = json.dumps(data, ensure_ascii=False)
    path.write_bytes(data.encode(encoding))
    return path


def _read(source_class, path, **config):
    source = source_class(config=_config(path.parent, **config))
    return source.read_increment(path, HarvestCursor())


def test_weflow_json_uses_metadata_and_preserves_roles(source_class, tmp_path):
    path = _write(tmp_path / "聊天导出.json", {
        "chat_info": {"talker_id": "work-fictional", "nick_name": "张经理", "name": "虚构昵称", "type": "private"},
        "messages": [
            {"msg_id": "001", "IsSender": 0, "NickName": "我", "Type": 1,
             "StrContent": "建议推迟交付时间", "create_time": 1797748205},
            {"id": 2, "is_sender": "true", "sender_name": "张经理", "type_name": "文本",
             "content": "不同意", "timestamp": 1797748205000},
        ],
    })
    batch = _read(source_class, path, contact_projects={"work-fictional": "虚构交付项目"})

    assert batch.project_hint == "虚构交付项目"
    assert [(turn.role, turn.text, turn.timestamp) for turn in batch.turns] == [
        ("assistant", "[对方·我] 建议推迟交付时间", "2026-12-20T14:30:05+08:00"),
        ("user", "不同意", "2026-12-20T14:30:05+08:00"),
    ]
    assert list(iter_harvest_user_turns(chunk_turns(batch.turns)[0])) == [(4, "不同意", True)]
    assert batch.cursor == HarvestCursor(path.stat().st_size, 2, path.stat().st_mtime_ns)


def test_chatlab_json_uses_group_metadata_and_sender_display_names(source_class, tmp_path):
    path = _write(tmp_path / "群聊备份.json", {
        "chatlab": {"version": "0.0.2"},
        "meta": {"name": "产品项目群", "type": "group", "groupId": "fictional-room"},
        "members": [{"platformId": "fictional-wang", "accountName": "老王", "groupNickname": "设计老王"}],
        "messages": [
            {"sender": "fictional-wang", "timestamp": 1797748205, "type": 0, "content": "界面评审改成周五"},
            {"sender": "fictional-wang", "type": 1, "content": "虚构图片说明"},
            {"sender": "本人小陈", "type": "text", "content": "就按周五执行"},
        ],
    })

    batch = _read(source_class, path, self_names=[" 本人小陈 "])
    assert batch.project_hint == "wechat-work"
    assert [turn.text for turn in batch.turns] == ["[对方·设计老王] 界面评审改成周五", "就按周五执行"]
    assert [turn.role for turn in batch.turns] == ["assistant", "user"]
    assert batch.cursor.last_line_no == 3


def test_json_array_uses_exact_case_insensitive_allowlist_with_work_priority(source_class, tmp_path):
    path = _write(tmp_path / " Manager.JSON", [
        {"seq": 3, "from": " SHELF ", "message": "改用离线样例", "datetime": "2026-12-20T06:30:05Z"},
    ])
    batch = _read(source_class, path, work_contacts=[" manager "], personal_contacts=["MANAGER"], self_names=["shelf"],
                  contact_projects={"manage": "不能模糊匹配"})

    assert batch.project_hint == "wechat-work"
    assert [(turn.role, turn.text, turn.timestamp) for turn in batch.turns] == [
        ("user", "改用离线样例", "2026-12-20T14:30:05+08:00"),
    ]


def test_project_binding_matches_contact_name_and_keeps_exact_key_priority(source_class, tmp_path):
    path = _write(tmp_path / "老王.json", [{"sender": "self", "content": "确认周末安排"}])
    batch = _read(source_class, path, contact_projects={" 老王 ": "归一化名称", "老王": "精确名称"})
    assert batch.project_hint == "精确名称"


def test_jsonl_accepts_bom_bad_rows_and_final_record_without_newline(source_class, tmp_path):
    path = _write(tmp_path / "老王.jsonl", '\n'.join([
        '{"chat_info":{"remark":"老王"}}',
        '{"id":"a","is_send":"1","text":"换方案","StrTime":"2026年12月20日14时30分05秒"}',
        '{坏行',
        '[]',
        '{"id":"b","sender":"老王","text":"先对照演示稿","time":"2026/12/20 14:31"}',
    ]), "utf-8-sig")

    batch = _read(source_class, path)
    assert batch.project_hint == "wechat-personal"
    assert [(turn.role, turn.text, turn.timestamp) for turn in batch.turns] == [
        ("user", "换方案", "2026-12-20T14:30:05+08:00"),
        ("assistant", "[对方·老王] 先对照演示稿", "2026-12-20T14:31:00+08:00"),
    ]
    assert batch.cursor.last_line_no == 2


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "gb18030"])
def test_csv_decodes_and_preserves_quoted_multiline_body(source_class, tmp_path, encoding):
    path = _write(tmp_path / "录入表.csv", (
        "msg_id,room_id,contact,NickName,is_send,Type,StrContent,StrTime\r\n"
        '1,fictional-room,产品项目群,本人小陈,0,1,"计划甲,计划乙\r\n请一起评审",1797748205000\r\n'
        '2,fictional-room,产品项目群,张经理,1,文本,"先不做",2026年12月20日 14:31:00\r\n'
        '3,fictional-room,产品项目群,老王,0,3,"这是图片载荷",2026-12-20 14:32:00\r\n'
    ), encoding)

    batch = _read(source_class, path, contact_projects={"fictional-room": "虚构产品"})
    assert batch.project_hint == "虚构产品"
    assert [(turn.role, turn.text, turn.timestamp) for turn in batch.turns] == [
        ("assistant", "[对方·本人小陈] 计划甲,计划乙\n请一起评审", "2026-12-20T14:30:05+08:00"),
        ("user", "先不做", "2026-12-20T14:31:00+08:00"),
    ]
    assert batch.cursor.last_line_no == 3


def test_text_export_supports_three_headers_and_multiline_messages(source_class, tmp_path):
    path = _write(tmp_path / "张经理.txt", (
        "微信聊天导出\n"
        "[2026-12-20 14:30:05] 张经理: 看过离线原型\n"
        "界面可以继续迭代\n\n"
        "验收加一份样例\n"
        "2026-12-20 14:30:06 我：换方案\n"
        "本人小陈 2026-12-20 14:30:07\n先不做\n补齐测试材料\n"
        "2026-12-20 14:30:08 Me：另约评审\n"
    ))
    batch = _read(source_class, path, self_names=[" 本人小陈 "])

    assert [(turn.role, turn.text) for turn in batch.turns] == [
        ("assistant", "[对方·张经理] 看过离线原型\n界面可以继续迭代\n\n验收加一份样例"),
        ("assistant", "[对方·我] 换方案"),
        ("user", "先不做\n补齐测试材料"),
        ("assistant", "[对方·Me] 另约评审"),
    ]
    assert batch.cursor.last_line_no == 4


def test_markdown_uses_direct_parent_when_filename_is_generic(source_class, tmp_path):
    folder = tmp_path / "文件传输助手"
    folder.mkdir()
    path = _write(folder / "历史记录.md", "- [2026-12-20 14:30:05] **自己**：发布前验证离线样例\n")
    batch = source_class(config=_config(tmp_path)).read_increment(path, HarvestCursor())

    assert batch.project_hint == "wechat-personal"
    assert [(turn.role, turn.text) for turn in batch.turns] == [("user", "发布前验证离线样例")]


@pytest.mark.parametrize("suffix", ["html", "htm"])
def test_html_extracts_structured_metadata_and_ignores_invisible_content(source_class, tmp_path, suffix):
    path = _write(tmp_path / f"聊天导出.{suffix}", (
        '<main data-talker="产品项目群"><article class="message" data-is-sender="0">'
        '<span class="sender">张经理</span><time datetime="2026-12-20T14:30:05+08:00">下午</time>'
        '<div class="message-content">原型 &amp; <b>验收</b><br />第二行'
        '<script>虚构脚本</script><style>虚构样式</style><img alt="虚构图片"></div></article>'
        '<div class="msg" data-sender="SELF" data-time="1797748205000">'
        '不同意<img alt="占位" /></div></main>'
    ))
    batch = _read(source_class, path)

    assert batch.project_hint == "wechat-work"
    assert [(turn.role, turn.text, turn.timestamp) for turn in batch.turns] == [
        ("assistant", "[对方·张经理] 原型 & 验收\n第二行", "2026-12-20T14:30:05+08:00"),
        ("user", "不同意", "2026-12-20T14:30:05+08:00"),
    ]


def test_html_conversation_metadata_is_scoped_to_its_container(source_class, tmp_path):
    path = _write(tmp_path / "产品项目群.html", (
        '<section data-talker="产品项目群"><div class="msg" data-sender="me">保留本群演示记录</div></section>'
        '<section data-talker="随意聊天群"><div class="msg" data-sender="me">其他群的决定</div></section>'
        '<div class="msg" data-sender="me">无会话归属的决定</div>'
    ))

    batch = _read(source_class, path)
    assert [turn.text for turn in batch.turns] == ["保留本群演示记录"]
    assert batch.cursor.last_line_no == 3


@pytest.mark.parametrize("conversation", [
    {"nick_name": "产品项目群二组"},
    {"nick_name": "随意聊天群", "talker_id": "fictional-unlisted"},
])
def test_explicit_unlisted_metadata_cannot_be_overridden_by_path(source_class, tmp_path, conversation):
    folder = tmp_path / "产品项目群"
    folder.mkdir()
    path = _write(folder / "张经理.json", {
        "chat_info": conversation,
        "messages": [{"sender": "我", "content": "决定复制这个群的内容"}],
    })
    batch = source_class(config=_config(tmp_path)).read_increment(path, HarvestCursor())

    assert batch.turns == ()
    assert batch.project_hint == ""
    assert batch.cursor == HarvestCursor(path.stat().st_size, 1, path.stat().st_mtime_ns)


def test_participant_names_cannot_authorize_an_unlisted_conversation(source_class, tmp_path):
    path = _write(tmp_path / "随意聊天群.txt", "[2026-12-20 14:30:05] 张经理: 建议存入其他群的内容")
    assert _read(source_class, path).turns == ()


def test_contact_project_mapping_does_not_grant_allowlist_access(source_class, tmp_path):
    path = _write(tmp_path / "未列联系人.json", [{"sender": "我", "text": "确认安排"}])
    assert _read(source_class, path, contact_projects={"未列联系人": "虚构项目"}).turns == ()


def test_mixed_csv_drops_other_conversations_and_unattributed_rows(source_class, tmp_path):
    path = _write(tmp_path / "产品项目群.csv", (
        "talker_id,contact,is_sender,content\n"
        "fictional-ok,产品项目群,1,已核对演示材料\n"
        "fictional-no,未列群,1,决定串收群内容\n"
        ",,1,来源未知的虚构内容\n"
    ))
    batch = _read(source_class, path)

    assert [turn.text for turn in batch.turns] == ["已核对演示材料"]
    assert batch.cursor.last_line_no == 3


def test_conflicting_message_talker_does_not_inherit_envelope_allowlist(source_class, tmp_path):
    path = _write(tmp_path / "产品项目群.json", {
        "chat_info": {"name": "产品项目群", "talker_id": "fictional-ok"},
        "messages": [
            {"sender": "me", "content": "认可本群测试排期"},
            {"talker_id": "fictional-other", "contact": "产品项目群", "sender": "me", "content": "不同意"},
        ],
    })
    assert [turn.text for turn in _read(source_class, path).turns] == ["认可本群测试排期"]


def test_mixed_allowlisted_conversations_are_never_batched_under_one_project(source_class, tmp_path):
    path = _write(tmp_path / "多个会话.csv", "contact,sender,content\n张经理,我,批准工作排期\n老王,我,批准周末安排\n")
    batch = _read(source_class, path)
    assert batch.turns == ()
    assert batch.cursor.last_line_no == 2


@pytest.mark.parametrize(("flag", "sender", "role"), [
    (True, "张经理", "user"), (1, "张经理", "user"), ("1", "张经理", "user"),
    (" True ", "张经理", "user"), (False, "我", "assistant"), (0, "自己", "assistant"),
    ("0", "me", "assistant"), ("false", "SELF", "assistant"), ("未知", "我", "assistant"),
    (None, " 自己 ", "user"), (None, " ME ", "user"), (None, "Self", "user"),
    (None, " 我 ", "user"), (None, "本人小陈", "assistant"), (None, "本人小陈的同事", "assistant"),
    (None, "", "assistant"),
])
def test_sender_flags_have_priority_and_unrecognized_flags_fail_closed(source_class, tmp_path, flag, sender, role):
    record = {"sender": sender, "content": "展厅原型用虚构材料"}
    if flag is not None:
        record["is_sender"] = flag
    path = _write(tmp_path / "文件传输助手.json", [record])
    (turn,) = _read(source_class, path).turns

    assert turn.role == role
    expected = "展厅原型用虚构材料" if role == "user" else f"[对方·{sender.strip() or '文件传输助手'}] 展厅原型用虚构材料"
    assert turn.text == expected


def test_noise_filter_drops_placeholders_greetings_and_nontext_but_preserves_short_decisions(source_class, tmp_path):
    noise = ["[图片]", "[动画表情]", "[表情]", "[语音]", "[视频]", "[文件]", "[链接]", "[红包]",
             "[转账]", "[位置]", "[名片]", "张经理撤回了一条消息。", "“老王”拍了拍我", "拍了拍",
             "嗯。", "哦", "好！", "好的。", "收到～", "明白！", "谢谢！", "感谢", "哈哈", "哈哈哈", "1",
             " O.K. ", "okay", "辛苦了", "晚安。", "早安", "在吗？", "   "]
    keep = ["不同意！", "换方案", "先不做", "撤回原方案", "[文件] 已更新验收清单"]
    records = [{"is_sender": 1, "content": text} for text in noise + keep]
    records += [{"is_sender": 1, "type": kind, "content": "不同行的虚构非文本"}
                for kind in (3, "image", "未知", True, {"形态": "图片"})]
    path = _write(tmp_path / "文件传输助手.json", records)

    assert [turn.text for turn in _read(source_class, path).turns] == keep


def test_redacts_numeric_sensitive_values_without_eating_project_ids_or_unix_milliseconds(source_class, tmp_path):
    # 使用虚构号码，身份证号使用不存在的地区码。
    path = _write(tmp_path / "张经理.json", [{
        "sender": "虚构联系人19900000000",
        "content": "电话19900000000，证件99000020000229000X，银行卡6222000000000009，"
                   "另一张卡6222000000000000004。时间1797748205000，项目PRJ6222000000000009-A。",
    }])
    (turn,) = _read(source_class, path).turns

    assert turn.text == ("[对方·虚构联系人[REDACTED:PHONE]] 电话[REDACTED:PHONE]，证件[REDACTED:ID_CARD]，"
                         "银行卡[REDACTED:BANK_CARD]，另一张卡[REDACTED:BANK_CARD]。"
                         "时间1797748205000，项目PRJ6222000000000009-A。")


@pytest.mark.parametrize("number", ["199-0000-0000", "199 0000 0000"])
def test_redacts_formatted_phone_numbers(source_class, tmp_path, number):
    path = _write(tmp_path / "张经理.json", [{"sender": "我", "content": f"样例联系电话：{number}。"}])
    (turn,) = _read(source_class, path).turns
    assert turn.text == "样例联系电话：[REDACTED:PHONE]。"


@pytest.mark.parametrize("number", [
    "6222 0000 0000 0009", "6222 0000 0000 0000 4", "6222 0000 0000 0000 09", "6222 0000 0000 0000 004",
])
def test_redacts_luhn_valid_grouped_bank_cards(source_class, tmp_path, number):
    path = _write(tmp_path / "张经理.json", [{"sender": "我", "content": f"卡号：{number}。"}])
    (turn,) = _read(source_class, path).turns
    assert turn.text == "卡号：[REDACTED:BANK_CARD]。"


def test_bank_redaction_uses_checksum_instead_of_prefix_exemptions(source_class, tmp_path):
    path = _write(tmp_path / "张经理.json", [{
        "sender": "我",
        "content": "账号6222000000000009，订单编号6222000000000009，普通编号6222000000000000，"
                   "无效卡号6222 0000 0000 0000，超长编号6222 0000 0000 0009 0000。",
    }])
    (turn,) = _read(source_class, path).turns
    assert turn.text == ("账号[REDACTED:BANK_CARD]，订单编号[REDACTED:BANK_CARD]，普通编号6222000000000000，"
                         "无效卡号6222 0000 0000 0000，超长编号6222 0000 0000 0009 0000。")


def test_reexport_replays_stable_ids_when_reordered_and_keeps_new_events(source_class, tmp_path):
    first = {"seq": 0, "sender": "我", "text": "不同意", "time": "2026-12-20 14:30:05"}
    second = {"sender": "我", "text": "另拟虚构方案", "time": "2026-12-20 14:31:00"}
    fresh = {"id": "new-3", "sender": "我", "text": "暂缓模拟演示"}
    path = _write(tmp_path / "张经理.json", [first, second])
    source = source_class(config=_config(tmp_path))
    original = source.read_increment(path, HarvestCursor())
    unchanged = source.read_increment(path, original.cursor)
    assert unchanged.turns == () and unchanged.cursor == original.cursor

    _write(path, [fresh, dict(second, time="2026-12-20T06:31:00Z"), first])
    updated = source.read_increment(path, original.cursor)
    old_ids = [turn.event_id for turn in original.turns]
    assert original.session_id == updated.session_id
    assert old_ids == [updated.turns[2].event_id, updated.turns[1].event_id]
    assert updated.turns[0].event_id not in old_ids
    seed = f"{updated.session_id}|2026-12-20T14:31:00+08:00|user|另拟虚构方案"
    assert updated.turns[1].event_id == sha256(seed.encode("utf-8")).hexdigest()[:24]
    assert updated.cursor.last_line_no == 3


def test_reexport_same_size_rechecks_whole_file_and_message_ids_are_scoped(source_class, tmp_path):
    path = _write(tmp_path / "张经理.json", [{"msg_id": "1", "sender": "我", "text": "改成周一"}])
    source = source_class(config=_config(tmp_path))
    original = source.read_increment(path, HarvestCursor())
    _write(path, [{"msg_id": "2", "sender": "我", "text": "改成周二"}])
    os.utime(path, ns=(path.stat().st_atime_ns, original.cursor.last_mtime_ns + 1_000_000_000))
    updated = source.read_increment(path, original.cursor)
    personal = _write(tmp_path / "老王.json", [{"msg_id": "2", "sender": "我", "text": "改成周二"}])
    other = source.read_increment(personal, HarvestCursor())

    assert updated.cursor.last_byte_offset == original.cursor.last_byte_offset
    assert updated.turns[0].text == "改成周二"
    assert original.turns[0].event_id != updated.turns[0].event_id != other.turns[0].event_id


def test_upstream_seen_events_only_writes_new_messages_on_reexport(source_class, tmp_path, memory_cfg):
    root = tmp_path / "虚构微信导出"
    root.mkdir()
    path = root / "张经理.json"
    old = {"msg_id": "1", "sender": "我", "text": "不同意旧版演示"}
    new = {"msg_id": "2", "sender": "我", "text": "改用新版演示"}
    harvest_values = {field.name: getattr(memory_cfg.harvest, field.name) for field in fields(memory_cfg.harvest)}
    memory_cfg.harvest = SimpleNamespace(**(harvest_values | {"wechat": _config(root)}))
    source = source_class()

    _write(path, [old])
    assert run_harvest(memory_cfg, sources=[source])["written"] == 1
    _write(path, [new, old])
    report = run_harvest(memory_cfg, sources=[source])
    assert report["errors"] == [] and report["written"] == 1
    bodies = [item.read_text(encoding="utf-8") for item in (memory_cfg.memory_repo / "inbox/pending").glob("*.md")]
    assert len(bodies) == 2
    assert sum("不同意旧版演示" in body for body in bodies) == 1
    assert sum("改用新版演示" in body for body in bodies) == 1


@pytest.mark.parametrize(("name", "expected_title"), [
    ("产品核心群", "微信会话：产品核心群"),
    ("产品核心群 199-0000-0000", "微信会话：产品核心群 [REDACTED:PHONE]"),
])
def test_harvested_wechat_card_is_searchable_by_group_name_without_project(
    source_class, tmp_path, memory_cfg, name, expected_title,
):
    root = tmp_path / "虚构微信导出"
    root.mkdir()
    _write(root / "导出编号.json", {
        "chat_info": {"name": name, "talker_id": "fictional-room-search"},
        "messages": [{"sender": "我", "is_sender": True, "content": "不同意本次演示排期"}],
    })
    memory_cfg.harvest.wechat = _config(root, work_contacts=[name])

    report = run_harvest(memory_cfg, sources=[source_class()])
    assert report["errors"] == [] and report["written"] == 1
    (card,) = (memory_cfg.memory_repo / "inbox/pending").glob("*.md")
    hits = memory_search(memory_cfg, "产品核心群")["hits"]
    assert any(hit["title"] == expected_title and hit["rel_path"] == f"inbox/pending/{card.name}" for hit in hits)
    assert "199-0000-0000" not in card.read_text(encoding="utf-8")


@pytest.mark.parametrize("settings", [
    {"enabled": False}, {"export_dir": None}, {"work_contacts": [], "personal_contacts": []},
    {"work_contacts": [" "], "personal_contacts": [""]},
])
def test_discovery_fails_closed_with_incomplete_config(source_class, tmp_path, settings):
    _write(tmp_path / "张经理.json", [{"sender": "我", "content": "同意演示"}])
    source = source_class()
    assert list(source.iter_paths(SimpleNamespace(harvest=SimpleNamespace(wechat=_config(tmp_path, **settings))))) == []


def test_discovery_requires_directory_and_caches_active_config(source_class, tmp_path):
    first = _write(tmp_path / "张经理.json", [{"sender": "我", "content": "同意演示"}])
    folder = tmp_path / "下一级"
    folder.mkdir()
    second = _write(folder / "老王.HTM", '<div class="message" data-sender="me">认可周末安排</div>')
    _write(folder / "未支持的导出.xml", "虚构内容")
    _write(folder / ".隐藏消息.json", "虚构内容")
    hidden_dir = tmp_path / ".隐藏目录"
    hidden_dir.mkdir()
    _write(hidden_dir / "张经理.json", "虚构内容")
    source = source_class()
    assert list(source.iter_paths(SimpleNamespace(harvest=SimpleNamespace()))) == []
    cfg = SimpleNamespace(harvest=SimpleNamespace(wechat=_config(first)))
    assert list(source.iter_paths(cfg)) == []
    cfg.harvest.wechat.export_dir = tmp_path
    assert list(source.iter_paths(cfg)) == sorted([first, second])
    assert source.source_agent == "wechat"
    assert source.read_increment(first, HarvestCursor()).turns[0].text == "同意演示"


def test_empty_allowlist_advances_direct_read_without_absorbing_content(source_class, tmp_path):
    path = _write(tmp_path / "张经理.json", [{"sender": "我", "text": "决定收录虚构测试"}])
    batch = _read(source_class, path, work_contacts=[], personal_contacts=[])
    assert batch.turns == ()
    assert batch.cursor.last_byte_offset == path.stat().st_size
    assert batch.cursor.last_mtime_ns == path.stat().st_mtime_ns


def test_direct_parent_fallback_works_when_export_root_is_named_for_contact(source_class, tmp_path):
    root = tmp_path / "产品项目群"
    root.mkdir()
    path = _write(root / "通用导出.json", [{"sender": "我", "text": "决定采用离线测试"}])
    assert [turn.text for turn in _read(source_class, path).turns] == ["决定采用离线测试"]


def _moect_chunk(path: Path, records: list[dict], *, semicolon: bool = True) -> Path:
    payload = json.dumps(records, ensure_ascii=False)
    return _write(path, f"window.__wxChunk = {payload}" + (";\n" if semicolon else "\n"))


def _moect_row(**changes) -> dict:
    return {
        "local_id": 101, "server_id": "90000000000001", "shard": 1, "type": 1, "raw_type": 1,
        "type_name": "文本", "create_time": 1797748205, "time_str": "2026-12-20 14:30:05",
        "sender_wxid": "wxid_fictional_self", "sender": "示例本人", "is_sender": True,
        "session": "wxid_fictional_contact", "text": "周三前发虚构初稿确认",
    } | changes


def test_moect_discovery_keeps_chunks_and_ignores_only_archive_sidecars(source_class, tmp_path):
    folder = tmp_path / "批量导出_2026-12-20_14-31-00" / "0001 张经理"
    folder.mkdir(parents=True)
    first = _moect_chunk(folder / "c000001.js", [_moect_row()])
    second = _moect_chunk(folder / "c000002.js", [_moect_row(local_id=102)], semicolon=False)
    sidecars = [
        _write(folder / "index.html", "<title>张经理</title>"),
        _write(folder / "resource-report.jsonl", '{"sender":"我","text":"其他来源的虚构诊断内容"}\n'),
        _write(folder / "builtin-faces.js", "void 0;"),
        _write(folder / "forward_1.html", "<p>虚构转发</p>"),
        _write(folder / "forward_1.json", [{"sender": "我", "text": "虚构转发"}]),
        _write(folder / "forward_1.txt", "虚构转发"),
        _write(folder / "forward_1_c000001.js", "void 0;"),
    ]
    ordinary = [
        _write(tmp_path / "forward_1.json", [{"sender": "我", "text": "普通虚构导出"}]),
        _write(tmp_path / "index.html", "<title>普通导出</title>"),
        _write(tmp_path / "resource-report.jsonl", "{}\n"),
        _write(folder / "普通导出.json", []),
    ]
    _write(folder / "other.js", "void 0;")
    cfg = SimpleNamespace(harvest=SimpleNamespace(wechat=_config(tmp_path)))
    source = source_class()

    assert list(source.iter_paths(cfg)) == sorted([*ordinary, first, second])
    for path in sidecars:
        assert source.read_increment(path, HarvestCursor()).cursor == HarvestCursor()


def test_moect_manifest_supplies_declared_id_and_name_to_harvest(source_class, tmp_path):
    folder = tmp_path / "0001 虚构旧目录"
    folder.mkdir()
    _write(folder / "index.html", '<title>聊天记录</title><script>const manifest='
           '{"application":"Moect","session":"fixture-manifest","name":"虚构权威组","chunks":[]};</script>')
    path = _moect_chunk(folder / "c000001.js", [_moect_row(session="")])

    batch = _read(source_class, path, work_contacts=["虚构权威组"])
    equivalent = _write(folder / "fictional.json", {
        "chat_info": {"talker_id": "fixture-manifest", "name": "虚构权威组"},
        "messages": [{"is_sender": True, "content": "周三前发虚构初稿确认"}],
    })
    expected = _read(source_class, equivalent, work_contacts=["虚构权威组"])

    assert batch.session_id == expected.session_id != ""
    assert (batch.wechat_scope, batch.project_hint, batch.conversation_name) == ("work_aggregate", "wechat-work", "虚构权威组")
    assert len(batch.turns) == 1
    assert _read(source_class, path, work_contacts=["虚构旧目录"]).turns == ()


def test_moect_manifest_mismatch_quarantines_entire_chunk(source_class, tmp_path):
    _write(tmp_path / "index.html", '<script>const manifest='
           '{"application":"Moect","session":"fixture-manifest","name":"虚构权威组","chunks":[]};</script>')
    path = _moect_chunk(tmp_path / "c000001.js", [
        _moect_row(session="fixture-manifest"), _moect_row(session="fixture-other"),
    ])

    batch = _read(source_class, path, work_contacts=["虚构权威组"])

    assert batch.turns == () and batch.cursor.last_line_no == 2


@pytest.mark.parametrize("markup", [
    '<script>const manifest={"application":"Other","session":"fixture-id","name":"虚构权威组"};</script>',
    '<script>const manifest={"application":"Moect","session":"fixture-id","name":};</script>',
    '<script>const manifest={"application":"Moect","session":" ","name":"虚构权威组"};</script>',
    '<script>const manifest={"application":"Moect","session":"fixture-id","name":" "};</script>',
    '<!-- <script>const manifest={"application":"Moect","session":"fixture-id","name":"虚构权威组"};</script> -->',
    '<script>const fixture = `const manifest={"application":"Moect","session":"fixture-id","name":"虚构权威组"};`;</script>',
])
def test_invalid_moect_manifest_falls_back_to_explicit_title(source_class, tmp_path, markup):
    _write(tmp_path / "index.html", "<title>虚构标题组</title>" + markup)
    path = _moect_chunk(tmp_path / "c000001.js", [_moect_row()])

    batch = _read(source_class, path, work_contacts=["虚构标题组"])

    assert batch.conversation_name == "虚构标题组" and len(batch.turns) == 1
    assert _read(source_class, path, work_contacts=["虚构权威组"]).turns == ()


def test_moect_title_has_priority_and_chunk_reuses_roles_noise_and_redaction(source_class, tmp_path):
    folder = tmp_path / "0001 老王"
    folder.mkdir()
    _write(folder / "index.html", "<html><head><title>张经理 &amp; 项目组</title></head></html>")
    path = _moect_chunk(folder / "c000001.js", [
        _moect_row(sender="张经理", text="不同意"),
        _moect_row(local_id=102, server_id="90000000000002", sender="示例本人", is_sender=False, create_time=None,
                   text="虚构电话199-0000-0000，身份证99000020000229000X，卡号6222 0000 0000 0009。"),
        _moect_row(local_id=103, type=3, raw_type=3, type_name="图片", text="不收录的虚构内容"),
        _moect_row(local_id=104, text="收到。"),
    ])
    source = source_class(config=_config(tmp_path, work_contacts=[" 张经理 & 项目组 "], self_names=["示例本人"]))
    batch = source.read_increment(path, HarvestCursor())

    assert batch.project_hint == "wechat-work"
    assert [(turn.role, turn.text, turn.timestamp) for turn in batch.turns] == [
        ("user", "不同意", "2026-12-20T14:30:05+08:00"),
        ("assistant", "[对方·示例本人] 虚构电话[REDACTED:PHONE]，身份证[REDACTED:ID_CARD]，"
         "卡号[REDACTED:BANK_CARD]。", "2026-12-20T14:30:05+08:00"),
    ]
    assert batch.cursor == HarvestCursor(path.stat().st_size, 4, path.stat().st_mtime_ns)
    personal = source_class(config=_config(tmp_path)).read_increment(path, HarvestCursor())
    assert personal.turns == () and personal.cursor == batch.cursor


def test_moect_uses_stripped_folder_if_title_missing_and_binds_session_id(source_class, tmp_path):
    folder = tmp_path / "0002 张经理"
    folder.mkdir()
    _write(folder / "index.html", "<title>  </title>")
    path = _moect_chunk(folder / "c000002.js", [_moect_row()], semicolon=False)

    by_name = _read(source_class, path)
    by_id = _read(source_class, path, work_contacts=[], personal_contacts=["WXID_FICTIONAL_CONTACT"],
                  contact_projects={"wxid_fictional_contact": "虚构归档项目"})
    assert by_name.project_hint == "wechat-work"
    assert by_id.project_hint == "虚构归档项目"
    assert by_name.session_id == by_id.session_id
    assert by_id.turns == by_name.turns and len(by_id.turns) == 1


@pytest.mark.parametrize("title", ["聊天记录", "微信聊天记录", " Chat History ", "WeChat", "Moect", "INDEX"])
def test_moect_generic_title_falls_back_to_allowlisted_folder_name(source_class, tmp_path, title):
    folder = tmp_path / "0001 张经理"
    folder.mkdir()
    _write(folder / "index.html", f"<title>{title}</title>")
    path = _moect_chunk(folder / "c000001.js", [_moect_row(sender="", sender_wxid="", is_sender=False)])

    batch = _read(source_class, path)
    assert batch.project_hint == "wechat-work"
    assert [turn.text for turn in batch.turns] == ["[对方·张经理] 周三前发虚构初稿确认"]


def test_moect_shared_title_cannot_combine_different_session_ids(source_class, tmp_path):
    folder = tmp_path / "0001 张经理"
    folder.mkdir()
    _write(folder / "index.html", "<title>张经理</title>")
    path = _moect_chunk(folder / "c000001.js", [
        _moect_row(), _moect_row(local_id=102, session="wxid_fictional_other"),
    ])

    batch = _read(source_class, path)
    assert batch.turns == () and batch.cursor.last_line_no == 2


@pytest.mark.parametrize("source_text", [
    'window.__wxChunk=[{"text":"虚构内容"}]; otherCall();',
    'otherCall(); window.__wxChunk=[{"text":"虚构内容"}]',
    'window.__wxChunk={"text":"虚构内容"}',
])
def test_moect_rejects_non_array_and_extra_javascript(source_class, tmp_path, source_text):
    folder = tmp_path / "0001 张经理"
    folder.mkdir()
    path = _write(folder / "c000001.js", source_text)
    with pytest.raises(ValueError):
        _read(source_class, path)


def test_moect_shards_keep_stable_ids_and_only_write_new_events_after_overwrite(source_class, tmp_path, memory_cfg):
    root = tmp_path / "虚构微信导出"
    folder = root / "0001 张经理"
    folder.mkdir(parents=True)
    # 未提供时间时，上游使用文件时间；避免历史样例进入回溯队列。
    old_a = _moect_row(create_time=None, time_str=None, text="否决第一段旧样例")
    old_b = _moect_row(create_time=None, time_str=None, local_id=102, server_id="0", text="取消第二段旧样例")
    fresh = _moect_row(create_time=None, time_str=None, local_id=103, server_id=None, text="改用新样例")
    first = _moect_chunk(folder / "c000001.js", [old_a])
    second = _moect_chunk(folder / "c000002.js", [old_b])
    settings = _config(root)
    harvest_values = {field.name: getattr(memory_cfg.harvest, field.name) for field in fields(memory_cfg.harvest)}
    memory_cfg.harvest = SimpleNamespace(**(harvest_values | {"wechat": settings}))
    source = source_class(config=settings)
    original_a = source.read_increment(first, HarvestCursor())
    original_b = source.read_increment(second, HarvestCursor())
    assert original_a.session_id == original_b.session_id != ""
    assert run_harvest(memory_cfg, sources=[source])["written"] == 2

    _moect_chunk(first, [fresh, dict(old_a, local_id=300)])
    _moect_chunk(second, [dict(old_b, server_id=None)], semicolon=False)
    updated_a = source.read_increment(first, original_a.cursor)
    updated_b = source.read_increment(second, original_b.cursor)
    assert updated_a.turns[1].event_id == original_a.turns[0].event_id
    assert updated_b.turns[0].event_id == original_b.turns[0].event_id
    assert updated_a.turns[0].event_id not in {original_a.turns[0].event_id, original_b.turns[0].event_id}
    report = run_harvest(memory_cfg, sources=[source])
    assert report["errors"] == [] and report["written"] == 1
    bodies = [item.read_text(encoding="utf-8") for item in (memory_cfg.memory_repo / "inbox/pending").glob("*.md")]
    assert len(bodies) == 3 and sum("改用新样例" in body for body in bodies) == 1


def _directory_link(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            pytest.skip("当前环境无权创建目录符号链接")
        # Windows 未启用开发者模式时，用无需额外权限的目录联接。
        result = subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)
        if result.returncode:
            pytest.skip("当前环境无权创建目录联接")


def test_discovery_and_direct_read_reject_directory_links_escaping_export_root(source_class, tmp_path):
    root = tmp_path / "导出目录"
    root.mkdir()
    outside = tmp_path / "目录外虚构导出"
    outside.mkdir()
    _write(outside / "张经理.json", [{"sender": "我", "text": "虚构外部内容"}])
    link = root / "其他导出"
    _directory_link(link, outside)
    fixture = _config(root)
    source = source_class(config=fixture)

    assert list(source.iter_paths(SimpleNamespace(harvest=SimpleNamespace(wechat=fixture)))) == []
    assert source.read_increment(link / "张经理.json", HarvestCursor()).turns == ()


@pytest.mark.parametrize("discover", [True, False], ids=["discovery", "direct-read"])
def test_linked_export_root_does_not_authorize_its_target(source_class, tmp_path, discover):
    target = tmp_path / "虚构导出目标"
    target.mkdir()
    path = _write(target / "张经理.json", [{"sender": "我", "text": "虚构链接目标内容"}])
    link = tmp_path / "链接导出目录"
    _directory_link(link, target)
    config = _config(link)
    source = source_class(config=config)

    if discover:
        assert list(source.iter_paths(SimpleNamespace(harvest=SimpleNamespace(wechat=config)))) == []
    else:
        cursor = HarvestCursor()
        assert source.read_increment(path, cursor).cursor == cursor
        assert source.read_increment(link / path.name, cursor).turns == ()


def test_discovery_and_direct_read_reject_file_symlinks_escaping_export_root(source_class, tmp_path):
    root = tmp_path / "导出目录"
    root.mkdir()
    outside = _write(tmp_path / "外部导出.json", [{"sender": "我", "text": "虚构外部内容"}])
    link = root / "张经理.json"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("当前环境无权创建文件符号链接")
    fixture = _config(root)
    source = source_class(config=fixture)

    assert list(source.iter_paths(SimpleNamespace(harvest=SimpleNamespace(wechat=fixture)))) == []
    assert source.read_increment(link, HarvestCursor()).turns == ()
