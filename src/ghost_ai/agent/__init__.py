"""Agent Engine for task planning, safe tool calling, and background execution."""

from ghost_ai.agent.builtin_tools import create_default_tool_registry
from ghost_ai.agent.confirmation import ConfirmationManager, ConfirmationToken
from ghost_ai.agent.engine import AgentEngine
from ghost_ai.agent.planner import PlanStep, TaskPlan, TaskPlanner
from ghost_ai.agent.tools import RegisteredTool, ToolRegistry, ToolResult

__all__ = [
    "AgentEngine",
    "ConfirmationManager",
    "ConfirmationToken",
    "PlanStep",
    "RegisteredTool",
    "TaskPlan",
    "TaskPlanner",
    "ToolRegistry",
    "ToolResult",
    "create_default_tool_registry",
]
