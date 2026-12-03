"""Построение графа знаний по первым предложениям датасета."""

from scripts.build_kg_from_dataset import main as build_graph


def main(argv: list[str] | None = None) -> None:
    build_graph(argv, require_limit=True)


if __name__ == "__main__":
    main()
