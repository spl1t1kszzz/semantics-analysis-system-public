"""
Загрузка JSON графа знаний (objects + relations) в neo_graph.
"""

from __future__ import annotations

import base64
import json
import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from uuid import uuid4

import requests

from semantics_analysis.knowledge_graph.neo_graph_client import (
    LABEL_URI,
    VIEWER_URL,
    NeoGraphAPIError,
    NeoGraphClient,
    class_name_from_labels,
    index_class_nodes,
    labels_from_node,
)

DOMAIN_URI = "http://www.w3.org/2000/01/rdf-schema#domain"
RANGE_URI = "http://www.w3.org/2000/01/rdf-schema#range"
UPLOAD_ERRORS = (NeoGraphAPIError, requests.RequestException, KeyError, TypeError, ValueError)


@dataclass(frozen=True)
class RelationType:
    name: str
    domain: str
    range_uri: str


@dataclass
class NeoGraphPopulateResult:
    ontology_uri: str
    objects_created: int
    relations_created: int
    relations_failed: int
    class_uris: Dict[str, str] = field(default_factory=dict)
    object_uri_by_id: Dict[int, str] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)

    @property
    def direct_viewer_url(self) -> str:
        encoded_uri = base64.b64encode(self.ontology_uri.encode("utf-8")).decode("ascii")
        return f"{VIEWER_URL}graph/{encoded_uri}"

    def to_json(self) -> Dict[str, Any]:
        return {
            "ontology_uri": self.ontology_uri,
            "objects_created": self.objects_created,
            "relations_created": self.relations_created,
            "relations_failed": self.relations_failed,
            "class_uris": self.class_uris,
            "object_uri_by_id": self.object_uri_by_id,
            "errors": self.errors,
            "viewer_url": VIEWER_URL,
            "direct_viewer_url": self.direct_viewer_url,
        }


def load_kg_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "objects" not in data or "relations" not in data:
        raise ValueError(f"Ожидаются ключи objects и relations в {path}")
    return data


def _index_relation_types(graph: Dict[str, Any]) -> Dict[RelationType, Dict[str, Any]]:
    domains = {}
    ranges = {}
    for arc in graph.get("arcs", []):
        property_uri = arc["data"].get("uri")
        if property_uri == DOMAIN_URI:
            domains[arc["source"]] = arc["target"]
        elif property_uri == RANGE_URI:
            ranges[arc["source"]] = arc["target"]

    types = {}
    for node in graph.get("arc_names", []):
        uri = node["data"]["uri"]
        labels = labels_from_node(node)
        if uri in domains and uri in ranges and labels:
            name = class_name_from_labels(labels) or labels[0]
            types[RelationType(name, domains[uri], ranges[uri])] = node
    return types


def _edges(graph: Dict[str, Any]) -> set[tuple[str, Optional[str], str]]:
    return {(arc["source"], arc["data"].get("uri"), arc["target"]) for arc in graph.get("arcs", [])}


def _add_relation_value(
    rows: List[Dict[str, Any]], relation_type: RelationType, property_uri: str, target: Dict[str, Any]
) -> None:
    matching = [row for row in rows if row["field"]["data"]["uri"] == property_uri]
    outgoing = [row for row in matching if row["direction"] == 1]
    empty = next((row for row in outgoing if not row.get("value")), None)
    if empty is None:
        # Для связи внутри одного класса сервер может вернуть поле с направлением 0.
        templates = matching if relation_type.domain == relation_type.range_uri else outgoing
        if not templates:
            raise ValueError(f"В карточке объекта нет поля {relation_type.name}")
        empty = {key: templates[0][key] for key in ("field", "range")}
        empty.update(id=uuid4().hex, direction=1)
        rows.append(empty)
    empty["value"] = target


def _upload_relations(
    client: NeoGraphClient, ontology_uri: str, requested: Iterable[tuple[str, RelationType, str]], errors: List[str]
) -> int:
    requested = list(requested)
    if not requested:
        return 0

    graph = client.get_graph(ontology_uri)
    types = _index_relation_types(graph)
    required = dict.fromkeys(kind for _, kind, _ in requested)
    missing_types = [kind for kind in required if kind not in types]
    declaration_errors = {}
    for kind in missing_types:
        try:
            client.create_relation_type(ontology_uri, kind.name, kind.domain, kind.range_uri)
        except UPLOAD_ERRORS as exc:
            declaration_errors[kind] = str(exc)
    if missing_types:
        graph = client.get_graph(ontology_uri)
        types = _index_relation_types(graph)

    property_uris = {}
    for kind in required:
        node = types.get(kind)
        if node is None:
            detail = declaration_errors.get(kind, "тип отсутствует в ответе сервера")
            errors.append(f"{kind.name}: {detail}")
            continue
        property_uri = node["data"]["uri"]
        property_uris[kind] = property_uri
        if isinstance(node["data"].get(LABEL_URI), str):
            try:
                card = client.collect_entity(ontology_uri, property_uri)
                card["params_values"][LABEL_URI] = [f"{kind.name}@ru", f"{kind.name}@en"]
                client.update_entity(ontology_uri, card)
            except UPLOAD_ERRORS as exc:
                errors.append(f"Подпись {kind.name}: {exc}")

    nodes = {node["data"]["uri"]: node for node in graph["nodes"]}
    existing = _edges(graph)
    pending = defaultdict(list)
    for source, kind, target in requested:
        if kind in property_uris and (source, property_uris[kind], target) not in existing:
            pending[source].append((kind, target))

    for source, links in pending.items():
        try:
            entity = client.collect_entity(ontology_uri, source)
            for kind, target in links:
                _add_relation_value(entity["obj_attributes"], kind, property_uris[kind], nodes[target])
            client.update_entity(ontology_uri, entity)
        except UPLOAD_ERRORS as exc:
            errors.append(f"Связи объекта {source}: {exc}")

    expected = {(source, property_uris[kind], target) for source, kind, target in requested if kind in property_uris}
    if not expected:
        return 0
    uploaded = _edges(client.get_graph(ontology_uri))
    return len(expected & uploaded)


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
    errors: List[str] = []

    class_names = dict.fromkeys(obj.get("class") or obj.get("class_") for obj in objects)
    for class_name in class_names:
        if class_name and class_name not in class_uris:
            try:
                class_uris[class_name] = client.create_class(ontology_uri, class_name)
            except UPLOAD_ERRORS as exc:
                errors.append(f"createClass {class_name}: {exc}")

    object_uri_by_id: Dict[int, str] = {}
    object_class_by_id: Dict[int, str] = {}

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
            obj_id = int(obj_id)
            if obj_id in object_uri_by_id:
                continue
            object_uri_by_id[obj_id] = client.create_object(
                ontology_uri, value, class_uri, comment=comment
            )
            object_class_by_id[obj_id] = class_uri
        except UPLOAD_ERRORS as exc:
            errors.append(f"createObject id={obj_id}: {exc}")

    requested = {}
    invalid_relations = 0
    for rel in relations:
        o1, o2 = rel.get("object1_id"), rel.get("object2_id")
        try:
            left, right = int(o1), int(o2)
            kind = RelationType(
                str(rel.get("name") or "relatedTo"), object_class_by_id[left], object_class_by_id[right]
            )
            requested[object_uri_by_id[left], kind, object_uri_by_id[right]] = None
        except (KeyError, TypeError, ValueError):
            invalid_relations += 1
            errors.append(f"Связь {o1} → {o2}: один из объектов не загружен")

    try:
        relations_created = _upload_relations(client, ontology_uri, requested, errors)
    except UPLOAD_ERRORS as exc:
        relations_created = 0
        errors.append(f"Выгрузка связей не подтверждена: {exc}")
    return NeoGraphPopulateResult(
        ontology_uri=ontology_uri,
        objects_created=len(object_uri_by_id),
        relations_created=relations_created,
        relations_failed=invalid_relations + len(requested) - relations_created,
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
