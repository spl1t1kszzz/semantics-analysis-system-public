"""
HTTP-клиент API neo_graph (ИСИ СО РАН): https://infra.iis.nsk.su/neo_graph/
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import requests

DEFAULT_SERVER_HOST = "infra.iis.nsk.su"
DEFAULT_SERVER_URL = f"https://{DEFAULT_SERVER_HOST}/neo_graph_server/api"
VIEWER_URL = f"https://{DEFAULT_SERVER_HOST}/neo_graph/"
LABEL_URI = "http://www.w3.org/2000/01/rdf-schema#label"
CLASS_URI = "http://www.w3.org/2002/07/owl#Class"


def _bilingual_title(text: str) -> List[str]:
    """Подписи neo_graph с суффиксами языка."""
    return [f"{text}@ru", f"{text}@en"]


@dataclass
class NeoGraphClient:
    token: str = field(repr=False)
    server_url: str = DEFAULT_SERVER_URL
    timeout: float = 120.0
    session: requests.Session = field(default_factory=requests.Session)

    @property
    def headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Token {self.token}",
            "Content-Type": "application/json",
        }

    @classmethod
    def from_env(cls, token_var: str = "NEO_GRAPH_TOKEN") -> "NeoGraphClient":
        try:
            from dotenv import load_dotenv

            load_dotenv(override=True)
        except ImportError:
            pass
        token = os.environ.get(token_var, "").strip()
        if not token:
            raise ValueError(
                f"Укажите токен neo_graph в переменной {token_var} или в файле .env."
            )
        base = os.environ.get("NEO_GRAPH_SERVER_URL", DEFAULT_SERVER_URL).strip() or DEFAULT_SERVER_URL
        return cls(token=token, server_url=base.rstrip("/"))

    def _request(self, method: str, path: str, **kwargs: Any) -> requests.Response:
        url = f"{self.server_url}{path}"
        if self.server_url == DEFAULT_SERVER_URL:
            kwargs["proxies"] = {"no_proxy": DEFAULT_SERVER_HOST}
        try:
            return self.session.request(method, url, headers=self.headers, timeout=self.timeout, **kwargs)
        except requests.exceptions.ProxyError as exc:
            # При отказе CONNECT запрос ещё не дошёл до neo_graph.
            if "Tunnel connection failed: 503" not in str(exc):
                raise
        time.sleep(1)
        return self.session.request(method, url, headers=self.headers, timeout=self.timeout, **kwargs)

    def _post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        response = self._request("POST", path, json=payload)
        if response.status_code >= 400:
            detail = response.text[:500]
            raise NeoGraphAPIError(response.status_code, path, detail)
        if not response.content:
            return {}
        return response.json()

    def _get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        response = self._request("GET", path, params=params)
        if response.status_code >= 400:
            raise NeoGraphAPIError(response.status_code, path, response.text[:500])
        return response.json()

    def create_ontology(self, title_ru: str, title_en: str, comment: str) -> str:
        data = self._post(
            "/createOntology",
            {"title": [f"{title_ru}@ru", f"{title_en}@en"], "comment": comment},
        )
        ontology = data.get("data")
        if not ontology or not ontology.get("ontology_uri"):
            raise NeoGraphAPIError(200, "/createOntology", str(data))
        return ontology["ontology_uri"]

    def apply_ontology_pattern(self, ontology_uri: str, origin_ontology_uri: str) -> Dict[str, Any]:
        return self._post(
            "/applyOntologyPattern",
            {"ontology_uri": ontology_uri, "origin_ontology_uri": origin_ontology_uri},
        )

    def get_graph(self, ontology_uri: str) -> Dict[str, Any]:
        return self._get("/getGraph", {"uri": ontology_uri})

    def create_class(
        self,
        ontology_uri: str,
        title: str,
        comment: str = "Не указано",
        parent_uri: Optional[str] = None,
    ) -> str:
        payload: Dict[str, Any] = {
            "ontology_uri": ontology_uri,
            "title": _bilingual_title(title),
            "comment": comment,
        }
        if parent_uri:
            payload["parent_uri"] = parent_uri
        return self._create_node("/createClass", payload)

    def create_object(
        self,
        ontology_uri: str,
        value: str,
        class_uri: str,
        comment: str = "Не указано",
    ) -> str:
        return self._create_node(
            "/createObject",
            {
                "ontology_uri": ontology_uri,
                "title": _bilingual_title(value),
                "comment": comment,
                "class_uri": class_uri,
            },
        )

    def _create_node(self, path: str, payload: Dict[str, Any]) -> str:
        data = self._post(path, payload)
        nodes = data.get("nodes") or []
        if nodes:
            uri = (nodes[0].get("data") or {}).get("uri")
            if uri:
                return uri
        raise NeoGraphAPIError(200, path, str(data))

    def create_relation(self, ontology_uri: str, source_uri: str, target_uri: str) -> Dict[str, Any]:
        return self._post(
            "/createRelation",
            {"ontology_uri": ontology_uri, "source": source_uri, "target": target_uri},
        )

    def collect_entity(self, ontology_uri: str, uri: str) -> Dict[str, Any]:
        return self._get("/collectEntity", {"ontology_uri": ontology_uri, "uri": uri})["data"]

    def update_entity(self, ontology_uri: str, entity: Dict[str, Any]) -> None:
        self._post(
            "/updateEntity",
            {
                "ontology_uri": ontology_uri,
                "uri": entity["uri"],
                "params": entity["params_values"],
                "obj_params": entity["obj_attributes"],
            },
        )

    def create_relation_type(self, ontology_uri: str, label: str, domain: str, range_uri: str) -> None:
        self._post(
            "/addClassObjectAttribute",
            {"ontology_uri": ontology_uri, "uri": domain, "label": label, "range_uri": range_uri},
        )


class NeoGraphAPIError(RuntimeError):
    def __init__(self, status: int, path: str, detail: str):
        super().__init__(f"neo_graph {path}: HTTP {status}: {detail}")
        self.status = status
        self.path = path
        self.detail = detail


def labels_from_node(node: Dict[str, Any]) -> List[str]:
    data = node.get("data") or node
    params = data.get("params_values") or {}
    if LABEL_URI in params:
        raw = params[LABEL_URI]
        return raw if isinstance(raw, list) else [raw]
    if LABEL_URI in data:
        raw = data[LABEL_URI]
        return raw if isinstance(raw, list) else [raw]
    return []


def class_name_from_labels(labels: List[str]) -> Optional[str]:
    for item in labels:
        if item.endswith("@en"):
            return item[: -len("@en")]
    for item in labels:
        if item.endswith("@ru"):
            return item[: -len("@ru")]
    return None


def index_class_nodes(graph: Dict[str, Any]) -> Dict[str, str]:
    """Имя класса (Model, Method, …) → uri узла класса в онтологии."""
    by_name: Dict[str, str] = {}
    for node in graph.get("nodes") or []:
        data = node.get("data") or node
        labels_meta = data.get("labels") or node.get("labels") or []
        if CLASS_URI not in labels_meta and "Class" not in labels_meta:
            continue
        uri = data.get("uri")
        if not uri:
            continue
        name = class_name_from_labels(labels_from_node(node))
        if name:
            by_name[name] = uri
            by_name[name.lower()] = uri
    return by_name
