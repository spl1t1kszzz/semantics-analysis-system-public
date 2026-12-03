"""
Построение графа знаний из извлечённых терминов и отношений.

- Дедупликация отношений перед конвертацией в онтологические сущности.
- Опора на результат мультиагентного пайплайна (в т.ч. после разрешения конфликтов).
"""

from semantics_analysis.knowledge_graph.kg_builder import build_knowledge_graph
from semantics_analysis.knowledge_graph.neo_graph_client import NeoGraphClient
from semantics_analysis.knowledge_graph.neo_graph_populator import populate_kg_file

__all__ = ["build_knowledge_graph", "NeoGraphClient", "populate_kg_file"]
