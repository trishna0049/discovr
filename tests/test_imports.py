"""Every package and infrastructure module must import cleanly."""

from __future__ import annotations

import importlib

import pytest

from src.utils.config import AppConfig

MODULES = [
    "src",
    "src.data",
    "src.data.inventory",
    "src.data.text",
    "src.data.prices",
    "src.data.parquet_io",
    "src.data.esci",
    "src.data.splits",
    "src.data.amazon_metadata",
    "src.data.overlap",
    "src.data.profiling",
    "src.data.reporting",
    "src.data.pipeline",
    "src.data.validation",
    "src.query",
    "src.query.tokenize",
    "src.query.language",
    "src.query.normalize",
    "src.query.schema",
    "src.query.matching",
    "src.query.vocabulary",
    "src.query.typo",
    "src.query.brands",
    "src.query.categories",
    "src.query.price",
    "src.query.attributes",
    "src.query.processor",
    "src.query.evaluation_cases",
    "src.query.evaluation",
    "src.query.report",
    "src.retrieval",
    "src.retrieval.tokenization",
    "src.retrieval.corpus",
    "src.retrieval.bm25",
    "src.retrieval.index",
    "src.retrieval.results",
    "src.retrieval.search",
    "src.retrieval.evaluation",
    "src.retrieval.report",
    "src.retrieval.embedding",
    "src.retrieval.semantic_index",
    "src.retrieval.semantic",
    "src.retrieval.fusion",
    "src.retrieval.hybrid_results",
    "src.retrieval.hybrid",
    "src.retrieval.hybrid_evaluation",
    "src.retrieval.hybrid_report",
    "src.personalization",
    "src.personalization.simulation",
    "src.personalization.profiles",
    "src.ranking",
    "src.ranking.candidates",
    "src.ranking.features",
    "src.ranking.model",
    "src.ranking.results",
    "src.ranking.ranker",
    "src.ranking.datasets",
    "src.ranking.evaluation",
    "src.ranking.report",
    "src.evaluation",
    "src.evaluation.inputs",
    "src.evaluation.ab_simulation",
    "src.evaluation.metadata_ablation",
    "src.evaluation.report",
    "src.experiments",
    "src.experiments.tracking",
    "src.api",
    "src.api.schemas",
    "src.api.client",
    "src.api.dependencies",
    "src.api.routes",
    "src.api.main",
    "src.utils",
    "src.utils.config",
    "src.utils.logger",
    "src.utils.seed",
    "src.utils.memory",
]


@pytest.mark.parametrize("module_name", MODULES)
def test_module_imports(module_name: str) -> None:
    assert importlib.import_module(module_name) is not None


def test_package_version_matches_config(config: AppConfig) -> None:
    import src

    assert src.__version__ == config.project.version
