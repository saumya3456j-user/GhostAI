"""Task planning and adaptive replanning for the Ghost AI Agent Engine."""

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from ghost_ai.providers.base import ChatMessage, ProviderError
from ghost_ai.providers.manager import ProviderManager

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"<(?:think|reasoning)>.*?</(?:think|reasoning)>", re.DOTALL | re.IGNORECASE)

_TOOL_HINTS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("time", "date", "clock", "today"), "get_current_time"),
    (("system", "os", "ram", "memory", "cpu", "disk", "hardware"), "get_system_information"),
    (("list", "directory", "folder", "files in"), "list_directory"),
    (("search", "find", "glob", "locate"), "search_files"),
    (("read", "open", "inspect", "contents", "show file"), "read_text_file"),
)


class PlanStep(BaseModel):
    """Single planned action within a multi-step Ghost AI task."""

    step_id: int = Field(ge=1)
    description: str
    tool_name: str | None = None
    requires_confirmation: bool = False
    status: Literal["pending", "in_progress", "completed", "failed", "skipped"] = "pending"
    result_summary: str | None = None


class TaskPlan(BaseModel):
    """Structured execution plan generated for a user instruction."""

    goal: str
    steps: list[PlanStep] = Field(default_factory=list)
    replan_count: int = 0

    def next_pending_step(self) -> PlanStep | None:
        """Return the first step currently in_progress or pending."""
        for status_target in ("in_progress", "pending"):
            for step in self.steps:
                if step.status == status_target:
                    return step
        return None

    def mark_step_status(
        self,
        step_id: int,
        status: Literal["pending", "in_progress", "completed", "failed", "skipped"],
        result_summary: str | None = None,
    ) -> None:
        """Update the status and optional summary for a specific step."""
        for step in self.steps:
            if step.step_id == step_id:
                step.status = status
                if result_summary is not None:
                    step.result_summary = result_summary
                return

    def completed_steps(self) -> list[PlanStep]:
        """Return steps already completed so they are not repeated."""
        return [step for step in self.steps if step.status == "completed"]


class TaskPlanner:
    """Builds, tracks, and replans structured steps for user requests."""

    def __init__(
        self,
        *,
        enable_llm_planning: bool = True,
        max_replans: int = 2,
    ) -> None:
        self._enable_llm_planning = enable_llm_planning
        self._max_replans = max_replans

    def create_empty_plan(self, goal: str) -> TaskPlan:
        """Return an initial empty plan scaffold for the given goal."""
        return TaskPlan(goal=goal, steps=[])

    def _guess_tool(self, text: str, available_tools: list[str]) -> str | None:
        lowered = text.lower()
        for keywords, tool_name in _TOOL_HINTS:
            if tool_name in available_tools and any(kw in lowered for kw in keywords):
                return tool_name
        return None

    def _heuristic_plan(self, goal: str, available_tools: list[str]) -> TaskPlan:
        parts = [
            part.strip(" .")
            for part in re.split(r"\s+(?:and then|then|and)\s+|;\s*", goal, flags=re.IGNORECASE)
            if part.strip(" .")
        ]
        if not parts:
            parts = [goal.strip() or "Respond to user request"]

        steps = [
            PlanStep(
                step_id=idx,
                description=part,
                tool_name=self._guess_tool(part, available_tools),
                status="pending",
            )
            for idx, part in enumerate(parts[:6], start=1)
        ]
        return TaskPlan(goal=goal, steps=steps)

    def _extract_json_payload(self, raw_text: str) -> Any:
        cleaned = _THINK_TAG_RE.sub("", raw_text).strip()
        fenced = _JSON_BLOCK_RE.search(cleaned)
        if fenced:
            cleaned = fenced.group(1).strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            decoder = json.JSONDecoder()
            for idx, ch in enumerate(cleaned):
                if ch in ("{", "["):
                    try:
                        parsed, _ = decoder.raw_decode(cleaned[idx:])
                        return parsed
                    except json.JSONDecodeError:
                        continue
            raise

    def _parse_steps_json(
        self,
        raw_text: str,
        available_tools: list[str],
        *,
        start_step_id: int = 1,
    ) -> list[PlanStep]:
        parsed: Any = self._extract_json_payload(raw_text)
        if isinstance(parsed, dict):
            parsed = parsed.get("steps", [])
        if not isinstance(parsed, list) or not parsed:
            raise ValueError("Planner output did not contain a non-empty step list.")

        steps: list[PlanStep] = []
        for offset, item in enumerate(parsed[:8]):
            if isinstance(item, str):
                desc = item.strip()
                tool_name = self._guess_tool(desc, available_tools)
            elif isinstance(item, dict):
                desc = str(item.get("description", "")).strip()
                raw_tool = item.get("tool_name")
                tool_name = (
                    str(raw_tool)
                    if raw_tool and str(raw_tool) in available_tools
                    else self._guess_tool(desc, available_tools)
                )
            else:
                continue
            if desc:
                steps.append(
                    PlanStep(
                        step_id=start_step_id + len(steps),
                        description=desc,
                        tool_name=tool_name,
                        status="pending",
                    )
                )

        if not steps:
            raise ValueError("Planner output produced zero valid steps.")
        return steps

    async def build_plan(
        self,
        goal: str,
        available_tools: list[str],
        provider_manager: ProviderManager | None = None,
    ) -> TaskPlan:
        """Create an initial multi-step TaskPlan using LLM planning or heuristic fallback."""
        if not self._enable_llm_planning or provider_manager is None:
            return self._heuristic_plan(goal, available_tools)

        prompt = (
            "Break the user goal into concise, ordered execution steps.\n"
            f"Available tools: {available_tools}\n"
            'Return ONLY valid JSON: {"steps": [{"description": "...", "tool_name": "... or null"}]}\n'
            "Do not call tools during planning."
        )
        try:
            response = await provider_manager.generate(
                [
                    ChatMessage(role="system", content=prompt),
                    ChatMessage(role="user", content=goal),
                ],
                tools=None,
            )
            steps = self._parse_steps_json(response.content, available_tools)
            return TaskPlan(goal=goal, steps=steps)
        except (ProviderError, ValueError, json.JSONDecodeError, TypeError):
            return self._heuristic_plan(goal, available_tools)

    async def replan(
        self,
        plan: TaskPlan,
        failed_step: PlanStep,
        error_message: str,
        available_tools: list[str],
        provider_manager: ProviderManager | None = None,
        *,
        local_only_sensitive: bool = False,
    ) -> TaskPlan:
        """Preserve completed steps and adapt remaining steps after a tool error."""
        plan.mark_step_status(failed_step.step_id, "failed", result_summary=error_message)
        if plan.replan_count >= self._max_replans:
            return plan

        plan.replan_count += 1
        preserved = [
            step for step in plan.steps if step.status in ("completed", "failed")
        ]
        next_id = max((step.step_id for step in preserved), default=0) + 1

        if self._enable_llm_planning and provider_manager is not None:
            completed_summary = [
                f"{s.step_id}. {s.description} ({s.result_summary or 'done'})"
                for s in preserved
                if s.status == "completed"
            ]
            prompt = (
                "A step failed during task execution. Create replacement remaining steps ONLY.\n"
                f"Goal: {plan.goal}\n"
                f"Already completed (DO NOT repeat): {completed_summary}\n"
                f"Failed step: {failed_step.description} | Error: {error_message}\n"
                f"Available tools: {available_tools}\n"
                'Return ONLY JSON: {"steps": [{"description": "...", "tool_name": "... or null"}]}'
            )
            try:
                response = await provider_manager.generate(
                    [ChatMessage(role="system", content=prompt)],
                    tools=None,
                    local_only_sensitive=local_only_sensitive,
                )
                new_steps = self._parse_steps_json(
                    response.content, available_tools, start_step_id=next_id
                )
                plan.steps = preserved + new_steps
                return plan
            except (ProviderError, ValueError, json.JSONDecodeError, TypeError):
                pass

        fallback_step = PlanStep(
            step_id=next_id,
            description=f"Recover from error ({error_message}) and summarize findings for user.",
            tool_name=None,
            status="pending",
        )
        plan.steps = preserved + [fallback_step]
        return plan
