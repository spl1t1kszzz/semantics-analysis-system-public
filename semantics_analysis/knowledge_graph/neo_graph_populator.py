"""
Загрузка JSON графа знаний (objects + relations) в neo_graph.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from semantics_analysis.knowledge_graph.neo_graph_client import NeoGraphClient, index_class_nodes


@dataclass
class NeoGraphPopulateResult:
    ontology_uri: str
    objects_created: int
    relations_created: int
    relations_failed: int
    class_uris: Dict[str, str] = field(default_factory=dict)
    object_uri_by_id: Dict[int, str] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)

    def to_json(self) -> Dict[str, Any]:
        return {
            "ontology_uri": self.ontology_uri,
            "objects_created": self.objects_created,
            "relations_created": self.relations_created,
            "relations_failed": self.relations_failed,
            "class_uris": self.class_uris,
            "object_uri_by_id": self.object_uri_by_id,
            "errors": self.errors,
            "viewer_url": "https://infra.iis.nsk.su/neo_graph/",
        }


def load_kg_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "objects" not in data or "relations" not in data:
        raise ValueError(f"Ожидаются ключи objects и relations в {path}")
    return data


def populate_kg_json(
    kg: Dict[str, Any],
    *,
    client: NeoGraphClient,
    title_ru: str,
    title_en: str,
    comment: str,
    pattern_ontology_uri: Optional[str] = None,
) -> NeoGraphPopulateResult:
    ontology_uri = client.create_ontology(title_ru, title_en, comment)

    if pattern_ontology_uri:
        client.apply_ontology_pattern(ontology_uri, pattern_ontology_uri)

    graph = client.get_graph(ontology_uri)
    class_uris = index_class_nodes(graph)

    objects: List[Dict[str, Any]] = kg.get("objects") or []
    relations: List[Dict[str, Any]] = kg.get("relations") or []

    for obj in objects:
        class_name = obj.get("class") or obj.get("class_")
        if not class_name:
            continue
        if class_name not in class_uris:
            class_uris[class_name] = client.create_class(ontology_uri, class_name)

    object_uri_by_id: Dict[int, str] = {}
    errors: List[str] = []

    for obj in objects:
        obj_id = obj.get("id")
        class_name = obj.get("class") or obj.get("class_")
        value = (obj.get("value") or "").strip()
        if obj_id is None or not class_name or not value:
            continue
        class_uri = class_uris.get(class_name)
        if not class_uri:
            errors.append(f"Нет URI класса {class_name!r} для объекта id={obj_id}")
            continue
        try:
            object_uri_by_id[int(obj_id)] = client.create_object(
                ontology_uri, value, class_uri, comment=comment
            )
        except Exception as exc:  # noqa: BLE001 — собираем ошибки загрузки пакета
            errors.append(f"createObject id={obj_id}: {exc}")

    relations_created = 0
    relations_failed = 0

    for rel in relations:
        o1 = rel.get("object1_id")
        o2 = rel.get("object2_id")
        if o1 is None or o2 is None:
            continue
        src = object_uri_by_id.get(int(o1))
        tgt = object_uri_by_id.get(int(o2))
        if not src or not tgt:
            relations_failed += 1
            errors.append(f"createRelation: нет URI для object1_id={o1} или object2_id={o2}")
            continue
        try:
            client.create_relation(ontology_uri, src, tgt)
            relations_created += 1
        except Exception as exc:  # noqa: BLE001
            relations_failed += 1
            pred = rel.get("name", "?")
            errors.append(f"createRelation {pred} ({o1}→{o2}): {exc}")

    return NeoGraphPopulateResult(
        ontology_uri=ontology_uri,
        objects_created=len(object_uri_by_id),
        relations_created=relations_created,
        relations_failed=relations_failed,
        class_uris=class_uris,
        object_uri_by_id=object_uri_by_id,
        errors=errors,
    )


def populate_kg_file(
    json_path: Path,
    *,
    title_ru: str,
    title_en: str,
    comment: str,
    client: Optional[NeoGraphClient] = None,
    pattern_ontology_uri: Optional[str] = None,
) -> NeoGraphPopulateResult:
    client = client or NeoGraphClient.from_env()
    pattern = pattern_ontology_uri or os.environ.get("NEO_GRAPH_PATTERN_URI", "").strip() or None
    kg = load_kg_json(json_path)
    return populate_kg_json(
        kg,
        client=client,
        title_ru=title_ru,
        title_en=title_en,
        comment=comment,
        pattern_ontology_uri=pattern,
    )
