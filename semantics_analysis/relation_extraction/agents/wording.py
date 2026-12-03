"""Агент формулировок: локальные шаблоны, без вызова модели.

Отсекает ложные связи по формулировкам о контейнерах, продуктах и перечнях IDE.
"""

import re

from semantics_analysis.entities import Relation


def _norm_span(value: str) -> str:
    return re.sub(r'\s+', ' ', value).strip().lower().replace('ё', 'е')


def _quote_in_text(quote: str, text: str) -> bool:
    """Ищет цитату целиком или совпадающий фрагмент из 12 символов."""
    quote = _norm_span(quote)
    text = _norm_span(text)
    if len(quote) < 6:
        return False
    if quote in text:
        return True
    if len(quote) < 12:
        return False
    return any(quote[i:i + 12] in text for i in range(0, len(quote) - 11, 3))


def _contained_agent(text: str, head: str, obj: str) -> bool:
    """«Приложение содержит метод, который действует на объект».

    Действует метод, а не контейнер.
    """
    t = _norm_span(text)
    h = _norm_span(head)
    o = _norm_span(obj)
    if len(h) < 2 or len(o) < 2:
        return False
    match = re.search(
        re.escape(h) + r'.{0,16}?содержит\s+[^,]{2,48},\s*котор',
        t,
    )
    if not match:
        return False
    return t.find(o, match.end()) != -1


def _generic_ide_in_list(text: str, head: str, org: str) -> bool:
    """В перечне редакторов фраза «набор IDE от JetBrains» описывает отдельный элемент."""
    organization = _norm_span(org)
    if _norm_span(head) != 'ide' or len(organization) < 2:
        return False
    sentence = _norm_span(text)
    pattern = r'набор\w*\s+ide\s+от\s+' + re.escape(organization)
    return bool(re.search(pattern, sentence) and re.search(r'visual studio|neovim', sentence))


def _product_not_solver(text: str, head: str) -> bool:
    """«Модели используются в продуктах, как Bing, чтобы решить задачу».

    Продукт из перечисления — место, а не тот, кто решает задачу.
    """
    t = _norm_span(text)
    h = _norm_span(head)
    if len(h) < 2:
        return False
    match = re.search(
        r'использу\w*\s+в таких продуктах[^.]{0,60}?,\s*как\s+(.{0,140}?)\s+чтобы\b',
        t,
    )
    return bool(match and h in match.group(1))


def _keep_grounded(text: str, rel: Relation) -> bool:
    if rel.predicate == 'isAppliedTo' and _contained_agent(text, rel.term1.value, rel.term2.value):
        return False
    if rel.predicate == 'isUsedForSolving' and _product_not_solver(text, rel.term1.value):
        return False
    if rel.predicate == 'hasAuthor' and _generic_ide_in_list(
        text, rel.term1.value, rel.term2.value
    ):
        return False
    return True


class WordingAgent:
    """Последний фильтр перед тем, как связь попадает в ответ."""

    def keep(self, text: str, rel: Relation) -> bool:
        return _keep_grounded(text, rel)
