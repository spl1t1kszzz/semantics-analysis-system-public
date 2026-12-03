"""Проверка предикатов, предложенных только агентом типа."""

from typing import List, Tuple

from semantics_analysis.entities import Term
from semantics_analysis.ontology_utils import relations_metadata_by_class_pair


class DebateAgent:

    def __init__(self, llm):
        self.llm_agent = llm

    def resolve_type_disagreement(
            self,
            text: str,
            term1: Term,
            term2: Term,
            primary: List[Tuple[str, bool]],
            typed: List[Tuple[str, bool]],
    ) -> List[Tuple[str, bool]]:
        """Сохраняет предикаты общего агента и перепроверяет дополнения агента типа."""
        typed_names = {predicate for predicate, _ in typed}
        primary_names = {predicate for predicate, _ in primary}
        agreed = [
            (predicate, reverse)
            for predicate, reverse in primary
            if predicate in typed_names
        ]
        unchallenged = [
            (predicate, reverse)
            for predicate, reverse in primary
            if predicate not in typed_names
        ]
        disputed = [
            (predicate, reverse)
            for predicate, reverse in typed
            if predicate not in primary_names
        ]
        for predicate, reverse in disputed:
            if self._debate_predicate(text, term1, term2, predicate):
                agreed.append((predicate, reverse))
        return agreed + unchallenged

    def _debate_predicate(self, text: str, term1: Term, term2: Term, predicate: str) -> bool:
        description = predicate
        metadata = relations_metadata_by_class_pair.get((term1.class_, term2.class_), {})
        if predicate in metadata and 'yes' in metadata[predicate]:
            description = metadata[predicate]['yes'].get('description', predicate)
        extra = ''
        if predicate == 'hasAuthor':
            extra = (
                ' Для hasAuthor да, если второй термин — автор, создатель, '
                'поставщик ресурса в приложении или автор канонической книги по методу.'
            )
        prompt = (
            f'Текст: {text}\n'
            f'Термин {term1.class_}: «{term1.value}».\n'
            f'Термин {term2.class_}: «{term2.value}».\n'
            f'Один агент нашёл связь {predicate}: {description}.\n'
            f'Другой агент эту связь не нашёл.\n'
            f'Да — только если связь между этими двумя терминами прямо следует из текста. '
            f'Общая, косвенная или сомнительная связь — нет.{extra} '
            f'Ответь одним словом: да или нет.\n'
            f'Ответ:'
        )
        response = self.llm_agent(
            prompt,
            max_new_tokens=4,
            stop_sequences=['.', '\n'],
        )
        return response.lower().strip().startswith(('да', 'yes'))
