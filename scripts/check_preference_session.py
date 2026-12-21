"""回放 L2.3 多轮条件偏好会话。只读虚构 fixture，不连接真实记忆库。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from personal_memory.cognition import CognitivePipeline
from personal_memory.preferences import PreviewError, PreferenceSession, extract_history, interpret_tasks


def _load(folder: Path) -> dict[str, object]:
    data = {}
    for key in ("turns", "rules", "tasks", "queries"):
        path = folder / f"{key}.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, list):
            raise PreviewError(f"{key}.json 不是数组")
        data[key] = {row["name"]: row[key] for row in value}
    if set(data["turns"]) != set(data["rules"]) | set(data["tasks"]) | set(data["queries"]):
        raise PreviewError("场景文件名称不一致")
    if not (set(data["turns"]) == set(data["rules"]) == set(data["tasks"]) == set(data["queries"])):
        raise PreviewError("场景缺失或名称不一致")
    return data


def replay(folder: Path) -> list[dict]:
    data = _load(folder)
    output: list[dict] = []
    for name in data["turns"]:
        history = extract_history(data["turns"][name], data["rules"][name])
        pipeline = CognitivePipeline(PreferenceSession(history))
        tasks = data["tasks"][name]
        queries = {row["id"]: row for row in data["queries"][name]}
        ids = {task["id"] for task in tasks}
        if (not tasks or len(ids) != len(tasks) or ids != queries.keys()
                or len(queries) != len(data["queries"][name])):
            raise PreviewError("轮次缺失、重复或与问题不匹配")
        for task in tasks:
            if set(task) - {"id", "text", "task_id", "carry_current", "end_task"}:
                raise PreviewError("未知的回放字段")
            # 轮次号用来匹配当轮语义，任务号决定临时要求的有效范围。
            turn_id = task["id"]
            task_id = task.get("task_id", turn_id)
            request, = interpret_tasks(history, [{"id": task_id, "text": task["text"]}],
                                       [{**queries[turn_id], "id": task_id}])
            result = pipeline.run(
                request.text, preference_request=request, task_id=task_id,
                carry_current=task.get("carry_current", False), end_task=task.get("end_task", False),
            )
            l2 = next(layer for layer in result.layers if layer.layer == "L2")
            output.append({
                "scenario": name, "id": turn_id, **dict(l2.details), "reason": l2.summary,
                "answer_input": result.answer_input, "executable": result.executable,
            })
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="含 turns/rules/tasks/queries 的虚构目录")
    args = parser.parse_args()
    try:
        result = replay(args.folder)
    except (OSError, ValueError, KeyError, PreviewError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
