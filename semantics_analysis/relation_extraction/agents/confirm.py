"""Агент подтверждения: переспрашивает связь, которую проверка отклонила.

Сверяет приведённую в ответе цитату с предложением.
"""

from semantics_analysis.entities import Relation
from semantics_analysis.ontology_utils import relations_metadata_by_class_pair
from semantics_analysis.relation_extraction.agents.wording import _quote_in_text


class ConfirmAgent:

    def __init__(self, llm):
        self.llm_agent = llm

    def confirm_rejected(self, text: str, rel: Relation) -> bool:
        """Второй агент переспрашивает связь, которую проверка отклонила.

        Перепроверяет только предикаты из списка ниже и сверяет цитату.
        """
        if rel.predicate not in {
            'hasAuthor', 'solves', 'isAppliedTo', 'isUsedForSolving',
            'isUsedIn', 'isUsedInSolving', 'isDateOf', 'isTrainedOn',
            'isTrainedForSolving', 'hasValue',
        }:
            return False

        description = ''
        class1, class2 = rel.term1.class_, rel.term2.class_
        for key in [(class1, class2), (class2, class1)]:
            if key in relations_metadata_by_class_pair:
                metadata = relations_metadata_by_class_pair[key]
                if rel.predicate in metadata and 'yes' in metadata[rel.predicate]:
                    description = metadata[rel.predicate]['yes'].get('description', '')
                    break
        if not description:
            description = rel.predicate

        extra = ''
        if rel.predicate == 'hasAuthor':
            extra = (
                ' Да, если второй термин создал или выпустил первый; для Person — автор '
                'канонической книги/работы по методу; для Organization — создатель '
                'приложения, поставщик данных в нём или организация, представившая метод '
                'в своей статье. Нет, если организация лишь тестировала чужой продукт '
                'или только упомянута рядом.'
            )
        elif rel.predicate == 'isTrainedForSolving':
            extra = (
                ' Да, если в тексте датасет используют/собирают/берут как бенчмарк для '
                'указанной задачи (в т.ч. «использовать набор данных, чтобы …»).'
            )
        elif rel.predicate == 'isTrainedOn':
            extra = ' Да, если модель обучают/тренируют на этом датасете.'

        prompt = (
            f'Текст: {text}\n'
            f'Первый термин ({class1}): «{rel.term1.value}».\n'
            f'Второй термин ({class2}): «{rel.term2.value}».\n'
            f'Смысл связи: {description}. '
            f'Первый термин стоит в роли {class1}, второй — в роли {class2}.{extra}\n'
            f'Если связь прямо есть в тексте, ответь: да | цитата\n'
            f'Цитата — дословный фрагмент этого текста, не длиннее 12 слов.\n'
            f'Если связи нет, ответь: нет\n'
            f'Ответ:'
        )
        response = self.llm_agent(
            prompt,
            max_new_tokens=48,
            stop_sequences=['\n'],
        )
        lowered = response.lower().strip()
        if not lowered.startswith(('да', 'yes')):
            return False
        _, _, quote = response.partition('|')
        quote = quote.strip(' «»"\'')
        if rel.predicate == 'hasValue' and rel.term2.value.lower() not in quote.lower():
            return False
        return _quote_in_text(quote, text)
