"""重放虚构偏好实验。仅接受隔离输入和模型结果，既不读标准答案也不连接真实服务。"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from personal_memory.preferences import (
    ANSWER_PROMPT, HISTORY_PROMPT, TASK_PROMPT, PreviewError, answer_input, build_history,
    build_tasks, extract_history, interpret_tasks, preview_batch,
)


def _load(folder: Path, keys: tuple[str, ...]) -> dict:
    batches = {}
    for key in keys:
        path = folder / f"{key}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(data, list) or not data or
                any(not isinstance(row, dict) or set(row) != {"name", key}
                    or not isinstance(row["name"], str) or not row["name"] for row in data)):
            raise PreviewError("缺少有效的场景输入")
        batches[key] = {row["name"]: row[key] for row in data}
        if len(batches[key]) != len(data) or batches[key].keys() != batches["turns"].keys():
            raise PreviewError("场景缺失或重名")
    return batches


def replay(folder: Path, *, responses: bool = False) -> list[dict]:
    """每个场景隔离历史。先得到所有预测，评分由独立步骤进行。"""
    batches = _load(folder, ("turns", "rules", "tasks", "queries"))
    predictions = []
    seen = set()
    for name, turns in batches["turns"].items():
        history = extract_history(turns, batches["rules"][name])
        tasks = batches["tasks"][name]
        results = preview_batch(history, tasks, batches["queries"][name])
        if not tasks:
            raise PreviewError("场景缺少任务")
        queries = {q["id"]: q for q in batches["queries"][name]}
        for task, result in zip(tasks, results, strict=True):
            if task["id"] in seen:
                raise PreviewError("跨场景任务号重名")
            seen.add(task["id"])
            if not responses:
                output = asdict(result)
            elif result.outcome == "INVALID":
                output = {"task": task["text"], "action": "INVALID", "reason": result.reason,
                          "choices": [], "observed": {}}
            else:
                request, = interpret_tasks(history, [task], [queries[task["id"]]])
                output = answer_input(history, request)
            predictions.append({"id": task["id"], **output})
    return predictions


def prepare(folder: Path, stage: str) -> dict:
    """分阶段生成模型可见的输入。更晚阶段的结果不必存在，也不会进入提示。"""
    if stage == "answers":
        return {"prompt": ANSWER_PROMPT, "input": replay(folder, responses=True)}
    if stage not in ("history", "tasks"):
        raise PreviewError("未知的实验阶段")
    keys = ("turns",) if stage == "history" else ("turns", "rules", "tasks")
    data = _load(folder, keys)
    inputs = []
    for name, turns in data["turns"].items():
        if stage == "history":
            view = build_history(turns)
        else:
            history = extract_history(turns, data["rules"][name])
            view = build_tasks(history, data["tasks"][name])
        inputs.append({"name": name, **view})
    return {"prompt": HISTORY_PROMPT if stage == "history" else TASK_PROMPT, "input": inputs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="虚构输入目录，含 turns/rules/tasks/queries 四个 JSON")
    parser.add_argument("--prepare", choices=("history", "tasks", "answers"),
                        help="仅生成指定阶段的提示与输入，无外部调用")
    args = parser.parse_args()
    try:
        predictions = prepare(args.folder, args.prepare) if args.prepare else replay(args.folder)
    except PreviewError as error:
        parser.error(str(error))
    except (OSError, ValueError, RecursionError):
        parser.error("无法读取输入，请检查实验文件与 JSON 格式")
    print(json.dumps(predictions, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
