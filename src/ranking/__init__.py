"""Learning-to-rank (Phase 5): XGBoost XGBRanker re-ranking of Phase 4 hybrid candidates.

Main entry points::

    from src.ranking import PersonalizedRanker
    ranker = PersonalizedRanker.load(get_config())
    response = ranker.search("wireless earbuds", locale="us", user_id="sim-us-01234")

XGBoost is imported lazily, so importing this package does not require it.
"""

from src.ranking.candidates import (
    CandidateSet,
    load_or_build_candidates,
    metadata_categories_enabled,
)
from src.ranking.features import (
    BASE_FEATURES,
    FEATURE_SETS,
    USER_FEATURES,
    RankingFeatureBuilder,
    feature_names,
)
from src.ranking.model import (
    RankerModel,
    RankerModelError,
    check_metadata_categories,
    group_sizes,
    train_ranker,
)
from src.ranking.ranker import (
    HYBRID_RRF,
    NON_PERSONALIZED,
    PERSONALIZED,
    PersonalizedRanker,
    rank_candidates,
)
from src.ranking.results import PersonalizedSearchResponse, RankedProduct

__all__ = [
    "BASE_FEATURES",
    "FEATURE_SETS",
    "HYBRID_RRF",
    "NON_PERSONALIZED",
    "PERSONALIZED",
    "USER_FEATURES",
    "CandidateSet",
    "PersonalizedRanker",
    "PersonalizedSearchResponse",
    "RankedProduct",
    "RankerModel",
    "RankerModelError",
    "RankingFeatureBuilder",
    "check_metadata_categories",
    "feature_names",
    "group_sizes",
    "load_or_build_candidates",
    "metadata_categories_enabled",
    "rank_candidates",
    "train_ranker",
]
