#!/usr/bin/env python3
"""
Загрузка ont_entities.json в визуализатор ИСИ (neo_graph).

Пример:
  poetry run python scripts/push_kg_to_neo_graph.py results/kg_100sent/ont_entities.json
  poetry run python scripts/push_kg_to_neo_graph.py results/kg_10sent/ont_entities.json \\
    --title-ru "Граф знаний" --title-en "Knowledge graph"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from semantics_analysis.knowledge_graph.neo_graph_client import NeoGraphAPIError
from semantics_analysis.knowledge_graph.neo_graph_populator import populate_kg_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Загрузка ГЗ в https://infra.iis.nsk.su/neo_graph/")
    parser.add_argument("ont_entities", type=Path, help="JSON с objects и relations (ont_entities.json)")
    parser.add_argument("--title-ru", default="Граф знаний КЛ", help="Название онтологии (рус.)")
    parser.add_argument("--title-en", default="CL knowledge graph", help="Название онтологии (англ.)")
    parser.add_argument("--comment", default="Построено мультиагентным конвейером semantics-analysis-system")
    parser.add_argument(
        "--pattern-uri",
        default=None,
        help="URI образцовой онтологии для applyOntologyPattern (иначе NEO_GRAPH_PATTERN_URI из .env)",
    )
    parser.add_argument("--report", type=Path, default=None, help="Сохранить отчёт о загрузке (JSON)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.ont_entities.is_file():
        print(f"Файл не найден: {args.ont_entities}")
        sys.exit(1)

    try:
        result = populate_kg_file(
            args.ont_entities,
            title_ru=args.title_ru.replace("@ru", ""),
            title_en=args.title_en.replace("@en", ""),
            comment=args.comment,
            pattern_ontology_uri=args.pattern_uri,
        )
    except (NeoGraphAPIError, requests.RequestException, ValueError) as exc:
        raise SystemExit(f"Ошибка выгрузки в neo_graph. {exc}") from None

    report_path = args.report or args.ont_entities.parent / "neo_graph_upload.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(result.to_json(), f, ensure_ascii=False, indent=2)

    print(f"Онтология: {result.ontology_uri}")
    print(f"Объектов: {result.objects_created}, связей: {result.relations_created}, ошибок связей: {result.relations_failed}")
    print(f"Смотреть: {result.direct_viewer_url}")
    print(f"Отчёт: {report_path}")
    if result.errors:
        print("Предупреждения:")
        for line in result.errors[:20]:
            print(f"  - {line}")
        if len(result.errors) > 20:
            print(f"  ... ещё {len(result.errors) - 20}")


if __name__ == "__main__":
    main()
