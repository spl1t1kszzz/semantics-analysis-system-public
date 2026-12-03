"""Сводит ответы общего агента и агента типа.

Спор запускается только на расхождении и только для предикатов,
где на 500 предложениях точность была ниже 0,75.
"""

from typing import Callable, List, Optional, Tuple

from semantics_analysis.entities import Term
from semantics_analysis.relation_extraction.agents.debate import DebateAgent
from semantics_analysis.relation_extraction.agents.type_agent import TypeRelationAgent

PredicateHit = Tuple[str, bool]

# Авторство, «решается в» и использование. Применение и isUsedInSolving
# сюда не входят: отдельный агент типа на них срезал верные связи.
TYPE_AGENT_PREDICATES = {
    'hasAuthor',
    'isSolvedIn',
    'isUsedIn',
    'isUsedForSolving',
}


class RelationTeam:
    def __init__(self, type_agent: TypeRelationAgent, debate: DebateAgent):
        self.type_agent = type_agent
        self.debate = debate

    def reconcile(
            self,
            results: List[PredicateHit],
            term1: Term,
            term2: Term,
            text: str,
            use_multi_probe: bool,
            status: Optional[Callable[[str], None]] = None,
    ) -> List[PredicateHit]:
        if not use_multi_probe:
            return results

        def note(stage: str) -> None:
            if status is not None:
                status(stage)

        if results:
            firm = [item for item in results if item[0] not in TYPE_AGENT_PREDICATES]
            debatable = [item for item in results if item[0] in TYPE_AGENT_PREDICATES]
            if debatable:
                note("агент типа")
                try:
                    typed = self.type_agent.detect_predicates_multi_probe(term1, term2, text)
                except Exception:
                    typed = None
                if typed is not None:
                    typed_focus = [
                        item for item in typed
                        if item[0] in TYPE_AGENT_PREDICATES
                    ]
                    debatable = self.debate.resolve_type_disagreement(
                        text, term1, term2, debatable, typed_focus,
                    )
            return firm + debatable

        note("multi-probe")
        return self.type_agent.detect_predicates_multi_probe(term1, term2, text)
