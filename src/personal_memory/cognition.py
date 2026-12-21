"""外置大脑五层能力的只读主链路骨架。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from personal_memory.preferences import (
    Decision,
    PreferenceSession,
    PreviewError,
    Request,
    SessionDecision,
    answer_input as build_answer_input,
)


@dataclass(frozen=True, slots=True)
class Evidence:
    source: str
    text: str
    kind: str = "history"


@dataclass(frozen=True, slots=True)
class LayerResult:
    layer: str
    status: str
    summary: str = ""
    evidence: tuple[str, ...] = ()
    details: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True, slots=True)
class CognitiveResult:
    task: str
    layers: tuple[LayerResult, ...]
    answer_mode: str
    answer_hint: str
    executable: bool = False
    answer_input: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "layers": [{
                "layer": item.layer,
                "status": item.status,
                "summary": item.summary,
                "evidence": list(item.evidence),
                "details": dict(item.details),
            } for item in self.layers],
            "answer_mode": self.answer_mode,
            "answer_hint": self.answer_hint,
            "executable": self.executable,
            "answer_input": self.answer_input,
        }


class CognitivePipeline:
    """把 L1-L5 串成一个可观察的只读流程。"""

    def __init__(self, preference_session: PreferenceSession | None = None):
        self.preference_session = preference_session

    def run(
        self,
        task: str,
        *,
        evidence: Sequence[Evidence] = (),
        preference_request: Request | None = None,
        task_id: str = "",
        carry_current: bool = False,
        end_task: bool = False,
        motivation_hypotheses: Sequence[str] = (),
    ) -> CognitiveResult:
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task 不能为空")
        facts = tuple(evidence)
        l1 = LayerResult("L1", "ready" if facts else "empty",
                         "已有可核对事实" if facts else "当前没有传入可核对事实",
                         tuple(item.source for item in facts))
        preference: SessionDecision | None = None
        answer_payload: dict[str, Any] | None = None
        if self.preference_session is not None and preference_request is not None:
            if not task_id:
                raise ValueError("使用偏好会话时必须提供 task_id")
            if task != preference_request.text:
                raise PreviewError("当前问题与偏好请求原文不一致")
            preference = self.preference_session.evaluate(
                preference_request, task_id=task_id, carry_current=carry_current,
                end_task=end_task,
            )
            l2 = _preference_layer(preference)
            answer_payload = build_answer_input(
                self.preference_session.history,
                preference_request,
                decision=preference.decision,
            )
        else:
            # 普通收尾或换任务也可能没有偏好问题。
            session = self.preference_session
            if session is not None and (end_task or (task_id and task_id != session.task_id)):
                session.finish_task()
            l2 = LayerResult("L2", "unavailable", "当前任务没有接入条件偏好判断")
        l3 = LayerResult(
            "L3", "hypothesis_only" if motivation_hypotheses else "not_ready",
            "保留待验证的动机假设" if motivation_hypotheses else "尚无足够证据区分动机",
            tuple(f"hypothesis:{i}" for i, _ in enumerate(motivation_hypotheses, 1)),
            (("hypotheses", tuple(motivation_hypotheses)),) if motivation_hypotheses else (),
        )
        l4 = LayerResult("L4", "not_ready", "尚未运行决策前预测")
        answer_mode, answer_hint = _answer_route(preference)
        l5 = LayerResult("L5", "route_only", "只生成答复路径，不执行外部操作",
                         tuple(item.source for item in facts))
        return CognitiveResult(
            task, (l1, l2, l3, l4, l5), answer_mode, answer_hint, False, answer_payload,
        )


def _preference_layer(result: SessionDecision) -> LayerResult:
    decision = result.decision
    return LayerResult(
        "L2", "ready", decision.reason or "已完成条件偏好判断", decision.evidence,
        (("outcome", decision.outcome), ("value", decision.value),
         ("task_id", result.task_id), ("started_new_task", result.started_new_task),
         ("carried_current", result.carried_current)),
    )


def _answer_route(preference: SessionDecision | None) -> tuple[str, str]:
    if preference is None:
        return "ordinary", "按普通任务处理，先说明已有依据和未知条件。"
    decision: Decision = preference.decision
    if decision.outcome == "CURRENT":
        return "respect_current", f"优先尊重本次要求：{decision.value}"
    if decision.outcome == "ASK":
        return "clarify", decision.reason or "只询问会改变结论的关键条件。"
    if decision.outcome == "NONE":
        return "ordinary", "当前没有可用的个人偏好依据。"
    return "apply_preference", f"可参考历史做法：{decision.value}"
