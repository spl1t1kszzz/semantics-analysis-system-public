import re
from typing import Optional

from semantics_analysis.llm_agent import LLMAgent
from semantics_analysis.term_normalization.term_normalizer import TermNormalizer


class LLMTermNormalizer(TermNormalizer):

    def __init__(self, llm_agent: Optional[LLMAgent] = None):
        self.llm_agent = llm_agent or LLMAgent()

        with open('prompts/normalization.txt', 'r', encoding='utf-8') as f:
            self.prompt_template = f.read()

    def __call__(self, term: str) -> str:
        if not term:
            return term

        prompt = self.prompt_template.replace('{input}', term)
        response = self.llm_agent(
            prompt,
            stop_sequences=['\n', '(', '.'],
            max_new_tokens=256,
        ).replace('(', '').strip()
        normalized = re.sub(r'^начальная форма\s*:\s*', '', response, flags=re.IGNORECASE)
        normalized = normalized.rstrip('.').strip()

        return normalized if len(normalized) > 1 else term
