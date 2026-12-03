"""Агент проверки: отдельный вопрос «да/нет» по уже найденной связи."""

import re

from semantics_analysis.entities import Relation
from semantics_analysis.ontology_utils import relations_metadata_by_class_pair

ru_by_en_predicate = {
    'isExampleOf': 'является примером',
    'isPartOf': 'является частью',
    'isModificationOf': 'является модификацией',
    'hasValue': 'имеет значение',
    'hasAuthor': 'создан',
    'isTrainedOn': 'обучен на',
    'isTrainedForSolving': 'используется для решения',
}


class VerificationAgent:
    """Сверяет кандидата с текстом по prompts/verify_relation.txt."""

    def __init__(self, llm):
        self.llm_agent = llm
        with open('prompts/verify_relation.txt', 'r', encoding='utf-8') as f:
            self.verification_prompt_template = f.read().strip()

    def verify_relation(self, text: str, rel: Relation) -> bool:
        predicate = ru_by_en_predicate.get(rel.predicate, rel.predicate)

        relation_str = f'{rel.term1.value} {predicate} {rel.term2.value}'

        # Get relation description from ontology metadata
        relation_description = ''
        class1, class2 = rel.term1.class_, rel.term2.class_
        for key in [(class1, class2), (class2, class1)]:
            if key in relations_metadata_by_class_pair:
                metadata = relations_metadata_by_class_pair[key]
                if rel.predicate in metadata and 'yes' in metadata[rel.predicate]:
                    relation_description = metadata[rel.predicate]['yes'].get('description', '')
                    break
        if not relation_description:
            relation_description = predicate
        relation_description += (
            f' Первый термин — {class1} «{rel.term1.value}», '
            f'второй термин — {class2} «{rel.term2.value}».'
        )

        prompt = self.verification_prompt_template
        prompt = prompt.replace('{input}', relation_str)
        prompt = prompt.replace('{context}', text)
        prompt = prompt.replace('{relation_description}', relation_description)

        response = self.llm_agent(
            prompt,
            max_new_tokens=48,
            stop_sequences=[]
        )
        response_lower = response.lower()
        if re.search(r'ответ\s*:\s*нет', response_lower):
            return False
        if re.search(r'ответ\s*:\s*да', response_lower):
            return True
        return re.search(r'(?<![а-яёa-z])да(?![а-яёa-z])', response_lower) is not None
