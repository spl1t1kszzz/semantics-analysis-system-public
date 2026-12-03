"""Агенты извлечения связей. Каждый файл — одна роль.

Порядок на одной паре терминов:

1. GeneralRelationAgent — общий промпт, имена предикатов.
2. TypeRelationAgent — да/нет по каждому типу. Только если общий агент
   назвал слабый предикат (авторство, «решается в», использование)
   или не назвал ничего.
3. DebateAgent — один вопрос, только если шаги 1 и 2 разошлись.
4. VerificationAgent — проверка кандидата.
5. ConfirmAgent — если проверка сказала нет, переспрос с цитатой.
6. WordingAgent — два локальных шаблона, без модели.

Дальше, уже снаружи, RelationConflictResolver выбирает один предикат,
если на ту же пару терминов легло несколько.
"""

from semantics_analysis.relation_extraction.agents.confirm import ConfirmAgent
from semantics_analysis.relation_extraction.agents.debate import DebateAgent
from semantics_analysis.relation_extraction.agents.general import GeneralRelationAgent
from semantics_analysis.relation_extraction.agents.team import RelationTeam
from semantics_analysis.relation_extraction.agents.type_agent import TypeRelationAgent
from semantics_analysis.relation_extraction.agents.verifier import VerificationAgent
from semantics_analysis.relation_extraction.agents.wording import WordingAgent

__all__ = [
    "ConfirmAgent",
    "DebateAgent",
    "GeneralRelationAgent",
    "RelationTeam",
    "TypeRelationAgent",
    "VerificationAgent",
    "WordingAgent",
]
