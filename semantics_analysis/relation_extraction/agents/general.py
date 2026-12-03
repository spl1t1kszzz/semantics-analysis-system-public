"""Общий агент: один промпт на пару терминов, в ответе имена предикатов.

Промпты: prompts/relation_extraction.txt и prompts/directed_relation_extraction.txt.
"""

from typing import List, Optional, Tuple

import nltk.tokenize

from semantics_analysis.entities import Term
from semantics_analysis.ontology_utils import predicates_by_class_pair, relations_metadata_by_class_pair
from semantics_analysis.utils import log


class GeneralRelationAgent:

    def __init__(self, llm, show_explanation: bool = False, log_prompts: bool = False, log_llm_responses: bool = False):
        self.llm_agent = llm
        self.show_explanation = show_explanation
        self.log_prompts = log_prompts
        self.log_llm_responses = log_llm_responses
        with open('prompts/relation_extraction.txt', 'r', encoding='utf-8') as f:
            self.prompt_template = f.read().strip()
        with open('prompts/directed_relation_extraction.txt', 'r', encoding='utf-8') as f:
            self.same_class_prompt_template = f.read().strip()

    def detect_predicates(self, term1: Term, term2: Term, text: str) -> List[Tuple[str, bool]]:
        """Return all matching predicates from the LLM response (not just the first one).

        This enables the multi-agent conflict resolver to detect and resolve
        cases where multiple relations are plausible for a single term pair.
        """
        predicates = predicates_by_class_pair[(term1.class_, term2.class_)]

        if not predicates:
            return []

        prompt = self.create_llm_prompt(term1, term2, text)

        if self.log_prompts:
            log(f'[INPUT PROMPT]: {prompt}\n')

        # Don't use stop tokens so the model can list multiple predicates
        max_new_tokens = 512 if self.show_explanation else 256

        response = self.llm_agent(
            prompt,
            max_new_tokens=max_new_tokens,
            stop_sequences=[]
        )

        if self.log_llm_responses:
            log(f'[LLM RESPONSE]: {response}\n')

        # Check only if the response starts with a refusal, not if "нет" appears
        # somewhere in the middle (e.g. "нет, не isPartOf, но isModificationOf")
        response_stripped = response.strip().lower()
        if response_stripped.startswith(('нет', 'none', 'no ', 'not ')):
            return []

        # Check for "Ответ: нет" pattern
        if 'ответ: нет' in response_stripped or 'ответ:нет' in response_stripped:
            return []

        results = []
        response_lower = response.lower()
        term1_value = term1.value.lower()
        term2_value = term2.value.lower()

        for predicate in predicates:
            if predicate not in response:
                continue
            if term1.class_ != term2.class_:
                results.append((predicate, False))
                continue
            if term1_value not in response_lower or term2_value not in response_lower:
                continue
            predicate_pos = response_lower.index(predicate.lower())
            term1_pos = response_lower.index(term1_value)
            results.append((predicate, term1_pos > predicate_pos))

        return results

    def detect_predicate(self, term1: Term, term2: Term, text: str) -> Tuple[Optional[str], bool]:
        predicates = predicates_by_class_pair[(term1.class_, term2.class_)]

        if not predicates:
            return None, False

        prompt = self.create_llm_prompt(term1, term2, text)

        if self.log_prompts:
            log(f'[INPUT PROMPT]: {prompt}\n')

        stop_tokens = ['.']

        if term1.class_ == term2.class_ and not self.show_explanation:
            stop_tokens.append(',')

        max_new_tokens = 512 if self.show_explanation else 256

        response = self.llm_agent(
            prompt,
            max_new_tokens=max_new_tokens,
            stop_sequences=stop_tokens
        )

        if self.log_llm_responses:
            log(f'[LLM RESPONSE]: {response}\n')

        no_answers = ['none', 'нет', 'Нет', ' no ', 'not', ' не ']

        if response.startswith('none'):
            return None, False

        for no in no_answers:
            if no in response:
                return None, False

        for predicate in predicates:
            if predicate in response:

                if term1.class_ != term2.class_:
                    return predicate, False
                else:
                    response = response.lower()

                    term1_value = term1.value.lower()
                    term2_value = term2.value.lower()

                    if term1_value not in response or term2_value not in response:
                        return None, False

                    predicate_pos = response.index(predicate.lower())

                    term1_pos = response.index(term1_value)

                    if term1_pos > predicate_pos:
                        return predicate, True
                    else:
                        return predicate, False

        return None, False

    def create_llm_prompt(self, term1: Term, term2: Term, text: str) -> str:
        class1, class2 = term1.class_, term2.class_

        sentences = nltk.tokenize.sent_tokenize(text)

        start_pos = min(term1.mentions[0].start_pos, term2.mentions[0].start_pos)

        end_pos = max(term1.mentions[0].end_pos, term2.mentions[0].end_pos)

        offset = 0

        first_sent_id = None
        last_sent_id = None
        for idx, sent in enumerate(sentences):
            new_offset = offset + len(sent) + 1

            if first_sent_id is None and new_offset > start_pos:
                first_sent_id = idx

            if last_sent_id is None and end_pos < new_offset:
                last_sent_id = idx

        if last_sent_id is None:
            last_sent_id = len(sentences) - 1

        text = ' '.join(sentences[first_sent_id:last_sent_id + 1])

        if class1 == class2:
            return self.create_llm_prompt_same_class(term1, term2, text)

        prompt_metadata = relations_metadata_by_class_pair[(class1, class2)]

        relations_list = ''
        examples_list = ''
        counter = 1

        predicates = []
        questions_list = ''

        for predicate, metadata in prompt_metadata.items():
            predicates.append(predicate)

            description = metadata['yes']['description']
            relations_list += f' - {predicate} : {description}\n'

            for answer in ['yes', 'no']:
                description = metadata[answer]['description']

                examples_list += f'{counter}. В этих примерах {description}:\n'

                for example in metadata[answer]['examples']:
                    example_text = example['text']

                    example_term1 = example[class1]
                    example_term2 = example[class2]

                    description = None if 'description' not in example else example['description']

                    reply = ''
                    if answer == 'no':
                        reply += 'Ответ: нет'
                    else:
                        reply += f'Ответ: да\n{predicate}'

                    if not description and not self.show_explanation:
                        reply += '.'
                    else:
                        reply += '\n'
                        if description:
                            description = description.replace('.', '')
                            reply += f'Объяснение: {description}.'
                        elif self.show_explanation:
                            reply += f'Объяснение: <объяснение>.'

                    examples_list += '```\n'
                    examples_list += (f'Текст: {example_text}\n'
                                      f'Термин {class1}: {example_term1}\n'
                                      f'Термин {class2}: {example_term2}\n'
                                      f'Есть ли подходящее отношение между терминами "{example_term1}" и "{example_term2}" в этом тексте?\n'
                                      f'{reply}\n')
                    examples_list += '```\n'

                    counter += 1

            questions_list += f' - Отношение {predicate}:\n'

            for question in prompt_metadata[predicate]['evaluation-questions']:
                questions_list += f'   - {question}\n'

        input_text = (f'Текст: {text}\n'
                      f'Термин {class1}: {term1.value}\n'
                      f'Термин {class2}: {term2.value}\n'
                      f'Есть ли подходящее отношение между терминами "{term1.value}" и "{term2.value}" в этом тексте?\n'
                      f'Ответ:')

        prompt = self.prompt_template
        if self.show_explanation:
            prompt = prompt.replace('{explanation}', '\nОбъяснение: <объяснение>')
        else:
            prompt = prompt.replace('{explanation}', '')

        prompt = prompt.replace('{class1}', class1)
        prompt = prompt.replace('{class2}', class2)
        prompt = prompt.replace('{relations_list}', relations_list)
        prompt = prompt.replace('{examples_list}', examples_list)
        prompt = prompt.replace('{questions_list}', questions_list)
        prompt = prompt.replace('{relation_names}', str(predicates))
        prompt = prompt.replace('{input}', input_text)

        return prompt.strip()

    def create_llm_prompt_same_class(self, term1: Term, term2: Term, text: str) -> str:
        assert term1.class_ == term2.class_

        class_ = term1.class_

        prompt_metadata = relations_metadata_by_class_pair[(class_, class_)]

        relations_list = ''
        examples_list = ''
        counter = 1

        predicates = []
        questions_list = ''

        for predicate, metadata in prompt_metadata.items():
            predicates.append(predicate)

            description = metadata['yes']['description']
            relations_list += f' - {predicate} : {description}\n'

            for answer in ['yes', 'no']:
                description = metadata[answer]['description']

                examples_list += f'{counter}. В этих примерах {description}:\n'

                for example in metadata[answer]['examples']:
                    example_text = example['text']

                    example_term1 = example[class_ + '_1']
                    example_term2 = example[class_ + '_2']

                    description = None if 'description' not in example else example['description']

                    reply = ''
                    if answer == 'no':
                        reply += 'Ответ: нет'
                    else:
                        reply += f'Ответ: да\n'
                        reply += f'{example_term1} {predicate} {example_term2}'

                    if not description and not self.show_explanation:
                        reply += '.'
                    else:
                        reply += '\n'
                        if description:
                            description = description.replace('.', '')
                            reply += f'Объяснение: {description}.'
                        elif self.show_explanation:
                            reply += f'Объяснение: <объяснение>.'

                    examples_list += '```\n'
                    examples_list += (f'Текст: {example_text}\n'
                                      f'Термины {class_}: {example_term1}, {example_term2}\n'
                                      f'Есть ли подходящее отношение между этими терминами в этом тексте?\n'
                                      f'{reply}\n')
                    examples_list += '```\n'

                    counter += 1

            questions_list += f' - Отношение {predicate}:\n'

            for question in prompt_metadata[predicate]['evaluation-questions']:
                questions_list += f'   - {question}\n'

        input_text = (f'Текст: {text}\n'
                      f'Термины {class_}: {term1.value}, {term2.value}\n'
                      f'Есть ли подходящее отношение между этими терминами в этом тексте?\n'
                      f'Ответ:')

        prompt = self.same_class_prompt_template
        if self.show_explanation:
            prompt = prompt.replace('{explanation}', '\nОбъяснение: <объяснение>')
        else:
            prompt = prompt.replace('{explanation}', '')

        prompt = prompt.replace('{class}', class_)
        prompt = prompt.replace('{relations_list}', relations_list)
        prompt = prompt.replace('{examples_list}', examples_list)
        prompt = prompt.replace('{questions_list}', questions_list)
        prompt = prompt.replace('{relation_names}', str(predicates))
        prompt = prompt.replace('{input}', input_text)

        return prompt.strip()
