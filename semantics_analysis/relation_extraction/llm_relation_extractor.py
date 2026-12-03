"""Извлечение связей. Сами роли лежат в agents/, здесь только порядок вызовов.

На каждую пару терминов: общий агент, при необходимости агент типа и спор,
затем проверка, подтверждение с цитатой и фильтр формулировок.
"""

from itertools import combinations
from typing import List, Optional, Iterator, Tuple

from semantics_analysis.entities import Relation, Term, BoundedIterator
from semantics_analysis.llm_agent import LLMAgent
from semantics_analysis.ontology_utils import predicates_by_class_pair
from semantics_analysis.relation_extraction.agents.confirm import ConfirmAgent
from semantics_analysis.relation_extraction.agents.debate import DebateAgent
from semantics_analysis.relation_extraction.agents.general import GeneralRelationAgent
from semantics_analysis.relation_extraction.agents.team import RelationTeam
from semantics_analysis.relation_extraction.agents.type_agent import TypeRelationAgent
from semantics_analysis.relation_extraction.agents.verifier import VerificationAgent
from semantics_analysis.relation_extraction.agents.wording import WordingAgent
from semantics_analysis.relation_extraction.relation_extractor import RelationExtractor


class LLMRelationExtractor(RelationExtractor):

    def __init__(self,
                 model: str = 'gpt-4o-mini',
                 show_explanation: bool = False,
                 log_prompts: bool = False,
                 log_llm_responses: bool = False,
                 max_term_distance: int = 300,
                 considered_class1: Optional[str] = None,
                 considered_class2: Optional[str] = None,
                 use_multi_probe: bool = False,
                 ):

        self.model = model
        self.token_idx = 0
        self.llm_agent = LLMAgent(model=model)
        self.show_explanation = show_explanation
        self.log_prompts = log_prompts
        self.log_llm_responses = log_llm_responses
        self.max_term_distance = max_term_distance
        self.considered_class1 = considered_class1
        self.considered_class2 = considered_class2
        self.use_multi_probe = use_multi_probe

        self.general = GeneralRelationAgent(
            self.llm_agent,
            show_explanation=show_explanation,
            log_prompts=log_prompts,
            log_llm_responses=log_llm_responses,
        )
        self.type_agent = TypeRelationAgent(
            self.llm_agent,
            log_prompts=log_prompts,
            log_llm_responses=log_llm_responses,
        )
        self.debate = DebateAgent(self.llm_agent)
        self.verifier = VerificationAgent(self.llm_agent)
        self.confirm = ConfirmAgent(self.llm_agent)
        self.wording = WordingAgent()
        self.team = RelationTeam(self.type_agent, self.debate)

    def __call__(self, text: str, terms: List[Term]) -> BoundedIterator[Optional[Relation]]:
        total_pairs = len(terms) * (len(terms) - 1) // 2
        return BoundedIterator(total_pairs, self._predict_relations(text, terms))

    def _predict_relations(self, text: str, terms: List[Term]) -> Iterator[Optional[Relation]]:
        total_pairs = len(terms) * (len(terms) - 1) // 2

        for curr, (term1, term2) in enumerate(combinations(terms, 2), 1):
            if getattr(self, "status_callback", None):
                self.status_callback(curr, total_pairs, "извлечение связей")

            class1, class2 = term1.class_, term2.class_

            if self.considered_class1 and self.considered_class1 != class1:
                yield None
                continue

            if self.considered_class2 and self.considered_class2 != class2:
                yield None
                continue

            start_pos = min(term1.mentions[0].start_pos, term2.mentions[0].start_pos)
            end_pos = max(term1.mentions[0].end_pos, term2.mentions[0].end_pos)

            if end_pos - start_pos >= self.max_term_distance:
                yield None
                continue

            if (class1, class2) in predicates_by_class_pair:
                predicates = predicates_by_class_pair[(class1, class2)]
            elif (class2, class1) in predicates_by_class_pair:
                predicates = predicates_by_class_pair[(class2, class1)]
                term1, term2 = term2, term1
            else:
                predicates = []

            if not predicates:
                yield None
                continue

            results = self.general.detect_predicates(term1, term2, text)

            def note(stage: str, pair_number=curr):
                if getattr(self, "status_callback", None):
                    self.status_callback(pair_number, total_pairs, stage)

            results = self.team.reconcile(
                results, term1, term2, text, self.use_multi_probe, note,
            )

            if not results:
                yield None
                continue

            for predicate, should_reverse in results:
                if should_reverse:
                    rel = Relation(term2, predicate, term1)
                else:
                    rel = Relation(term1, predicate, term2)

                accepted = self.verifier.verify_relation(text, rel)
                if not accepted and self.use_multi_probe:
                    accepted = self.confirm.confirm_rejected(text, rel)
                if accepted and self.wording.keep(text, rel):
                    yield rel

    def verify_relation(self, text: str, rel: Relation) -> bool:
        return self.verifier.verify_relation(text, rel)

    def confirm_rejected(self, text: str, rel: Relation) -> bool:
        return self.confirm.confirm_rejected(text, rel)

    def resolve_type_disagreement(
            self, text: str, term1: Term, term2: Term,
            primary: List[Tuple[str, bool]], typed: List[Tuple[str, bool]],
    ) -> List[Tuple[str, bool]]:
        return self.debate.resolve_type_disagreement(text, term1, term2, primary, typed)

    def detect_predicates(self, term1: Term, term2: Term, text: str) -> List[Tuple[str, bool]]:
        return self.general.detect_predicates(term1, term2, text)

    def detect_predicates_multi_probe(self, term1: Term, term2: Term, text: str) -> List[Tuple[str, bool]]:
        return self.type_agent.detect_predicates_multi_probe(term1, term2, text)

    def detect_predicate(self, term1: Term, term2: Term, text: str):
        return self.general.detect_predicate(term1, term2, text)

    def create_llm_prompt(self, term1: Term, term2: Term, text: str) -> str:
        return self.general.create_llm_prompt(term1, term2, text)

    def create_llm_prompt_same_class(self, term1: Term, term2: Term, text: str) -> str:
        return self.general.create_llm_prompt_same_class(term1, term2, text)
