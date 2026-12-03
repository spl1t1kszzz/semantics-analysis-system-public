"""
Внешний конвейер: термины, референция, конфликт нескольких предикатов на одной паре, граф.

Роли внутри извлечения одной связи живут отдельно, в
semantics_analysis.relation_extraction.agents: общий агент, агент типа,
спор, проверка, подтверждение с цитатой и фильтр формулировок.
"""

from semantics_analysis.multi_agent.base import AgentRole, SharedState
from semantics_analysis.multi_agent.conflict_resolution import (
    detect_relation_conflicts,
    RelationConflictResolver,
)

# Ленивый импорт: оркестратор тянет rich, pipelines и др. — не грузим при импорте пакета.
def __getattr__(name: str):
    if name == "MultiAgentOrchestrator":
        from semantics_analysis.multi_agent.orchestrator import MultiAgentOrchestrator
        return MultiAgentOrchestrator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AgentRole",
    "SharedState",
    "detect_relation_conflicts",
    "RelationConflictResolver",
    "MultiAgentOrchestrator",
]
