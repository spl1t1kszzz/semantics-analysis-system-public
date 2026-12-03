"""Агент типа: по каждому допустимому предикату отдельный ответ да/нет.

Один вызов модели на пару терминов, формат — prompts/relation_extraction_multi_probe.txt.
"""

import re
from typing import List, Tuple

import nltk.tokenize

from semantics_analysis.entities import Term
from semantics_analysis.ontology_utils import predicates_by_class_pair, relations_metadata_by_class_pair
from semantics_analysis.utils import log


class TypeRelationAgent:

    def __init__(self, llm, log_prompts: bool = False, log_llm_responses: bool = False):
        self.llm_agent = llm
        self.log_prompts = log_prompts
        self.log_llm_responses = log_llm_responses
        with open('prompts/relation_extraction_multi_probe.txt', 'r', encoding='utf-8') as f:
            self.multi_probe_prompt_template = f.read().strip()

    def detect_predicates_multi_probe(self, term1: Term, term2: Term, text: str) -> List[Tuple[str, bool]]:
        """Один LLM-вызов с бинарным да/нет по каждому предикату.

        Вместо того, чтобы просить модель выбрать один предикат,
        для каждого возможного предиката задаём вопрос «да/нет».
        Это позволяет обнаружить конфликты (несколько «да»).
        """
        class1, class2 = term1.class_, term2.class_
        predicates = predicates_by_class_pair.get((class1, class2), [])
        if not predicates:
            return []

        metadata = relations_metadata_by_class_pair.get((class1, class2), {})

        # Собираем контекст вокруг терминов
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
            offset = new_offset
        if last_sent_id is None:
            last_sent_id = len(sentences) - 1
        context = ' '.join(sentences[first_sent_id:last_sent_id + 1])

        # Собираем примеры из метаданных
        examples_list = ''
        counter = 1
        for predicate, pred_meta in metadata.items():
            for answer in ['yes', 'no']:
                if answer not in pred_meta:
                    continue
                description = pred_meta[answer]['description']
                examples_list += f'{counter}. В этих примерах {description}:\n'
                for example in pred_meta[answer].get('examples', []):
                    example_text = example.get('text', '')
                    example_t1 = example.get(class1, '')
                    example_t2 = example.get(class2, '')
                    reply = 'да' if answer == 'yes' else 'нет'
                    examples_list += f'```\nТекст: {example_text}\nТермин {class1}: {example_t1}\nТермин {class2}: {example_t2}\n{predicate}: {reply}\n```\n'
                    counter += 1

        relations_list = ''
        questions_list = ''
        probe_lines = []
        answer_lines = []
        for i, predicate in enumerate(predicates, 1):
            pred_meta = metadata.get(predicate, {})
            desc = pred_meta.get('yes', {}).get('description', predicate)
            relations_list += f' - {predicate}: {desc}\n'
            probe_lines.append(f'{i}. {predicate} — {desc}')
            answer_lines.append(f'{i}. {predicate}:')

            questions_list += f' - {predicate}:\n'
            for question in pred_meta.get('evaluation-questions', [])[:3]:
                questions_list += f'     • {question}\n'

        prompt = self.multi_probe_prompt_template
        prompt = prompt.replace('{text}', context)
        prompt = prompt.replace('{class1}', class1)
        prompt = prompt.replace('{class2}', class2)
        prompt = prompt.replace('{term1}', term1.value)
        prompt = prompt.replace('{term2}', term2.value)
        prompt = prompt.replace('{relations_list}', relations_list.strip())
        prompt = prompt.replace('{questions_list}', questions_list.strip() or '—')
        prompt = prompt.replace('{examples_list}', examples_list)
        prompt = prompt.replace('{probe_list}', '\n'.join(probe_lines))
        prompt = prompt.replace('{answer_format}', '\n'.join(answer_lines))

        if self.log_prompts:
            log(f'[MULTI-PROBE PROMPT]: {prompt}\n')

        response = self.llm_agent(
            prompt,
            max_new_tokens=256,
            stop_sequences=[]
        )

        if self.log_llm_responses:
            log(f'[MULTI-PROBE RESPONSE]: {response}\n')

        results = self._parse_multi_probe_response(response, predicates)
        if not results:
            results = self._parse_multi_probe_response_legacy(response, predicates)
        return results

    @staticmethod
    def _parse_multi_probe_response(response: str, predicates: List[str]) -> List[Tuple[str, bool]]:
        """Строки вида «1. solves: да» или «solves: нет»."""
        if not predicates:
            return []
        alt = '|'.join(re.escape(p) for p in predicates)
        pattern = re.compile(
            rf'(?:^\s*\d+\.\s*)?({alt})\s*:\s*(да|нет|yes|no)\b',
            re.IGNORECASE | re.MULTILINE,
        )
        yes_tokens = {'да', 'yes'}
        found: List[Tuple[str, bool]] = []
        seen = set()
        for match in pattern.finditer(response):
            predicate = match.group(1)
            if predicate in seen:
                continue
            seen.add(predicate)
            if match.group(2).lower() in yes_tokens:
                found.append((predicate, False))
        return found

    @staticmethod
    def _parse_multi_probe_response_legacy(response: str, predicates: List[str]) -> List[Tuple[str, bool]]:
        results = []
        response_lower = response.lower()
        for predicate in predicates:
            predicate_lower = predicate.lower()
            if predicate_lower not in response_lower:
                continue
            pos = response_lower.index(predicate_lower) + len(predicate_lower)
            snippet = response_lower[pos:pos + 24]
            if re.search(r'\b(да|yes)\b', snippet):
                results.append((predicate, False))
            elif re.search(r'\b(нет|no)\b', snippet):
                continue
            elif 'да' in snippet or 'yes' in snippet:
                results.append((predicate, False))
        return results
