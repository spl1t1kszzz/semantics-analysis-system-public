#!/usr/bin/env python3
"""
Оценка мультиагентного пайплайна и сравнение с результатами 2 семестра.

По умолчанию: один мультиагентный прогон. Опорные цифры берутся из
benchmarks/semester2_multiagent_500sent.json (отчёт за 2 семестр, 500 предложений).
Прогон без мультиагентов не выполняется и в отчёт не подставляется.

Использование (из корня проекта):
  poetry run python scripts/compare_pipeline_multiagent.py [sentences.json] [--limit N]

  --reference PATH  другой JSON с результатами 2 семестра

Результаты: results/compare_semester2_multiagent_{model}_{N}sent.json|.md
"""

import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import List, Optional, Dict, Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from rich.progress import Progress

from semantics_analysis.config import load_config
from semantics_analysis.entities import read_sentences, Sentence
from semantics_analysis.reference_resolution.llm_reference_resolver import LLMReferenceResolver
from semantics_analysis.relation_extraction.llm_relation_extractor import LLMRelationExtractor

from scripts.evaluate_on_dataset_kristina import make_run_progress, run_evaluation

DEFAULT_SEMESTER2 = (
    PROJECT_ROOT / "benchmarks" / "semester2_multiagent_500sent.json"
)


def load_semester2(path: Path) -> Dict[str, Any]:
    """Опорные мультиагентные метрики 2 семестра. Прогон без мультиагентов сюда не входит."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Результаты 2 семестра не найдены: {path}\n"
            "Ожидается benchmarks/semester2_multiagent_500sent.json"
        )
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for key in ("macro", "graph_triples", "num_sentences"):
        if key not in data:
            raise ValueError(f"В {path} нет ключа {key!r}")
    return data


def run_multiagent(
    sentences: List[Sentence],
    relation_extractor,
    reference_resolver,
    progress: Progress,
    limit: Optional[int] = None,
    conflict_resolver=None,
):
    return run_evaluation(
        sentences,
        relation_extractor,
        reference_resolver,
        conflict_resolver=conflict_resolver,
        progress=progress,
        limit=limit,
        collect_triples=True,
    )


def _macro_f1(precision: float, recall: float) -> float:
    if precision + recall <= 0:
        return 0.0
    return round(2 * precision * recall / (precision + recall), 4)


def _make_conflict_resolver(config, multiagent_extractor):
    from semantics_analysis.multi_agent.conflict_resolution import RelationConflictResolver
    from semantics_analysis.llm_agent import LLMAgent

    llm_agent = LLMAgent(model=config.llm)
    cr = RelationConflictResolver(
        llm_agent=llm_agent,
        log_prompts=config.log_prompts,
        log_responses=config.log_llm_responses,
        use_dialogue=config.use_conflict_dialogue,
    )
    if config.use_reverify_after_resolve:
        cr.reverify_callback = multiagent_extractor.verify_relation
    return cr


def parse_args(argv: List[str]):
    reference_path = DEFAULT_SEMESTER2
    limit = None
    sentences_path = PROJECT_ROOT / "tests" / "dataset_kristina_sentences.json"

    args = [a for a in argv if a not in ("--run-both", "--multiagent-only")]
    i = 0
    while i < len(args):
        if args[i] == "--limit" and i + 1 < len(args):
            try:
                limit = int(args[i + 1])
            except ValueError:
                pass
            i += 2
            continue
        if args[i] == "--reference" and i + 1 < len(args):
            reference_path = Path(args[i + 1])
            i += 2
            continue
        if args[i].endswith(".json") and "semester2" not in args[i].lower():
            sentences_path = Path(args[i])
        i += 1

    return reference_path, limit, sentences_path


def write_semester2_report(
    comparison: Dict[str, Any],
    md_path: Path,
    config_llm: str,
    num_sentences: int,
):
    semester2 = comparison["semester2"]
    new = comparison["new"]
    diff = comparison["diff"]
    s_macro = semester2["macro"]
    n_macro = new["macro"]
    lines = [
        "# Сравнение: 2 семестр и новый мультиагентный прогон",
        "",
        f"**2 семестр:** {semester2['label']}, модель `{semester2['model']}`, "
        f"{semester2['num_sentences']} предложений.  ",
        f"**Новый прогон:** `{config_llm}`, {num_sentences} предложений.",
        "",
    ]
    if semester2["num_sentences"] != num_sentences:
        lines.extend([
            f"Выборки разного размера: в отчёте за 2 семестр {semester2['num_sentences']} предложений, "
            f"в новом прогоне {num_sentences}. Дельта ниже — разница сводных метрик, не попарное сравнение одних и тех же предложений.",
            "",
        ])
    lines.extend([
        "## Macro",
        "| Метрика | 2 семестр | Новый прогон | Δ |",
        "|---------|-----------|--------------|---|",
        f"| Precision | {s_macro['precision']:.4f} | {n_macro['precision']:.4f} | {diff['macro_precision']:+.4f} |",
        f"| Recall | {s_macro['recall']:.4f} | {n_macro['recall']:.4f} | {diff['macro_recall']:+.4f} |",
        f"| F1 | {s_macro['f1']:.4f} | {n_macro['f1']:.4f} | {diff['macro_f1']:+.4f} |",
        "",
    ])
    micro = new["micro"]
    lines.extend([
        "## Новый прогон, micro",
        "",
        f"Precision {micro['precision']:.4f}, recall {micro['recall']:.4f}, F1 {micro['f1']:.4f}. "
        f"TP {micro['tp']}, FP {micro['fp']}, FN {micro['fn']}.",
        "В отчёте за 2 семестр micro-счётчики не опубликованы.",
        "",
        "## По типам отношений (новый прогон)",
        "| Relation | Support | Precision | Recall | F1 |",
        "|----------|---------|-----------|--------|-----|",
    ])
    for rel_id, metrics in sorted(new["by_relation"].items(), key=lambda item: -item[1]["support"]):
        lines.append(
            f"| {rel_id} | {metrics['support']} | {metrics['precision']:.2f} | "
            f"{metrics['recall']:.2f} | {metrics['f1']:.2f} |"
        )
    if "graph_triples" in comparison:
        graph = comparison["graph_triples"]
        old_g, new_g, gdiff = graph["semester2"], graph["new"], graph["diff"]
        lines.extend([
            "",
            "## Граф",
            "| Метрика | 2 семестр | Новый прогон | Δ |",
            "|---------|-----------|--------------|---|",
            f"| Precision | {old_g['precision']:.4f} | {new_g['precision']:.4f} | {gdiff['precision']:+.4f} |",
            f"| Recall | {old_g['recall']:.4f} | {new_g['recall']:.4f} | {gdiff['recall']:+.4f} |",
            f"| F1 | {old_g['f1']:.4f} | {new_g['f1']:.4f} | {gdiff['f1']:+.4f} |",
            "",
            f"- 2 семестр: {graph['semester2_predicted']} предсказанных троек, эталон {graph['semester2_gold']}.",
            f"- Новый прогон: {graph['new_predicted']} предсказанных троек, эталон {graph['new_gold']}.",
        ])
    if "pre_conflict" in comparison:
        before = comparison["pre_conflict"]["micro"]
        lines.extend([
            "",
            "## Этапы нового прогона",
            "",
            "| Этап | Precision | Recall | F1 | TP | FP | FN |",
            "|------|-----------|--------|-----|----|----|-----|",
            f"| До разрешения конфликтов | {before['precision']:.4f} | {before['recall']:.4f} | "
            f"{before['f1']:.4f} | {before['tp']} | {before['fp']} | {before['fn']} |",
            f"| После разрешения конфликтов | {micro['precision']:.4f} | {micro['recall']:.4f} | "
            f"{micro['f1']:.4f} | {micro['tp']} | {micro['fp']} | {micro['fn']} |",
        ])
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    reference_path, limit, sentences_path = parse_args(sys.argv[1:])

    if not sentences_path.is_file():
        print(f"Файл не найден: {sentences_path}")
        sys.exit(1)

    semester2 = load_semester2(reference_path)
    reference_size = semester2["num_sentences"]
    if limit is None and isinstance(reference_size, int) and reference_size > 0:
        limit = reference_size

    multiagent_config_path = PROJECT_ROOT / "config.multiagent.yml"
    config = load_config(
        multiagent_config_path if multiagent_config_path.is_file() else PROJECT_ROOT / "config.yml"
    )

    sentences = read_sentences(str(sentences_path))
    print(f"Загружено предложений: {len(sentences)}")
    if limit:
        print(f"Ограничение: первые {limit} предложений")
    sentences_to_check = sentences[:limit] if limit else sentences
    num_sentences = len(sentences_to_check)
    print(f"Сравнение с: {semester2['label']} ({reference_size} предложений)")
    if num_sentences != reference_size:
        print(f"Число предложений различается: {reference_size} в сохранённом прогоне, {num_sentences} в текущем.")
    reference_model = semester2.get("model")
    if reference_model and reference_model != config.llm:
        print(f"Модели прогонов различаются: {reference_model} и {config.llm}.")

    gold_triples = set(
        (r.term1.value, r.predicate, r.term2.value)
        for s in sentences_to_check
        for r in s.relations
    )

    with make_run_progress() as progress:
        ref_resolver = LLMReferenceResolver(progress=progress, model=config.llm)
        multiagent_extractor = LLMRelationExtractor(model=config.llm, use_multi_probe=True)
        conflict_resolver = _make_conflict_resolver(config, multiagent_extractor)
        result_new, triples_new, pre_conflict_result = run_multiagent(
            sentences,
            multiagent_extractor,
            ref_resolver,
            progress=progress,
            limit=limit,
            conflict_resolver=conflict_resolver,
        )

    new_macro_f1 = _macro_f1(result_new["macro"]["precision"], result_new["macro"]["recall"])
    old_macro = semester2["macro"]
    comparison: Dict[str, Any] = {
        "semester2": semester2,
        "new": {
            "micro": result_new["micro"],
            "macro": {
                "precision": result_new["macro"]["precision"],
                "recall": result_new["macro"]["recall"],
                "f1": new_macro_f1,
            },
            "by_relation": result_new["by_relation"],
        },
        "diff": {
            "macro_precision": round(result_new["macro"]["precision"] - old_macro["precision"], 4),
            "macro_recall": round(result_new["macro"]["recall"] - old_macro["recall"], 4),
            "macro_f1": round(new_macro_f1 - old_macro["f1"], 4),
        },
    }
    if triples_new is not None:
        from scripts.calculate_graph_metrics import compute_graph_metrics
        metrics_new = compute_graph_metrics(gold_triples, triples_new)
        old_graph = semester2["graph_triples"]
        comparison["graph_triples"] = {
            "semester2": {
                "precision": old_graph["precision"],
                "recall": old_graph["recall"],
                "f1": old_graph["f1"],
            },
            "new": {
                "precision": metrics_new["precision"],
                "recall": metrics_new["recall"],
                "f1": metrics_new["f1"],
            },
            "diff": {
                "precision": round(metrics_new["precision"] - old_graph["precision"], 4),
                "recall": round(metrics_new["recall"] - old_graph["recall"], 4),
                "f1": round(metrics_new["f1"] - old_graph["f1"], 4),
            },
            "semester2_predicted": old_graph["predicted_count"],
            "semester2_gold": old_graph["gold_count"],
            "new_predicted": len(triples_new),
            "new_gold": len(gold_triples),
        }
    if pre_conflict_result:
        comparison["pre_conflict"] = {
            "micro": pre_conflict_result["micro"],
            "macro": {
                "precision": pre_conflict_result["macro"]["precision"],
                "recall": pre_conflict_result["macro"]["recall"],
                "f1": _macro_f1(
                    pre_conflict_result["macro"]["precision"],
                    pre_conflict_result["macro"]["recall"],
                ),
            },
        }

    class_counts = Counter(term.class_ for s in sentences_to_check for term in s.terms)
    reference_file = reference_path.resolve()
    if reference_file.is_relative_to(PROJECT_ROOT):
        reference_source = reference_file.relative_to(PROJECT_ROOT).as_posix()
    else:
        reference_source = reference_file.name

    comparison["meta"] = {
        "model": config.llm,
        "num_sentences": num_sentences,
        "class_distribution": dict(class_counts.most_common()),
        "total_gold_relations": sum(len(s.relations) for s in sentences_to_check),
        "semester2_reference": reference_source,
        "run_mode": "multiagent_vs_semester2",
    }

    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_name = config.llm.replace(":", "_").replace("/", "_")
    suffix = f"_{model_name}_{num_sentences}sent"
    json_path = out_dir / f"compare_semester2_multiagent{suffix}.json"
    md_path = out_dir / f"compare_semester2_multiagent{suffix}.md"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)
    print(f"Сравнение (JSON): {json_path}")
    write_semester2_report(comparison, md_path, config.llm, num_sentences)
    print(f"Отчёт (Markdown): {md_path}")
    print()
    print(
        f"2 семестр macro F1: {old_macro['f1']:.4f}  →  новый прогон: {new_macro_f1:.4f}  "
        f"(Δ {comparison['diff']['macro_f1']:+.4f})"
    )
    if "graph_triples" in comparison:
        print(f"Graph F1 Δ: {comparison['graph_triples']['diff']['f1']:+.4f}")


if __name__ == "__main__":
    main()
