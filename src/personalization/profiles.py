"""User and product profiles aggregated from (simulated) interactions.

Profiles are built from the *observable* interaction log only (``interactions.parquet``)
and never from the simulation's latent preferences, so ranking features see what a real
system would see: past behaviour, not intentions.

Missing values are explicit: a user without history has no :class:`UserProfile`
(``None``), and a product nobody interacted with has no popularity (``None``), which
the feature builder turns into ``NaN`` rather than 0 (a new product is *unknown*, not
unpopular).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import pandas as pd

CONVERSION_TYPES = frozenset({"add_to_cart", "purchase"})


@dataclass(frozen=True)
class UserProfile:
    """Aggregated history of one user."""

    user_id: str
    locale: str
    n_interactions: int
    total_weight: float
    conversion_share: float  # share of weight from add-to-cart and purchase
    brand_weights: dict[str, float] = field(default_factory=dict)
    product_weights: dict[str, float] = field(default_factory=dict)
    category_weights: dict[str, float] = field(default_factory=dict)  # leaf category -> weight
    type_counts: dict[str, int] = field(default_factory=dict)

    @property
    def n_brands(self) -> int:
        """Distinct brands interacted with."""
        return len(self.brand_weights)

    @property
    def top_brand(self) -> str | None:
        """Brand with the highest interaction weight (ties: alphabetical)."""
        if not self.brand_weights:
            return None
        return min(self.brand_weights.items(), key=lambda kv: (-kv[1], kv[0]))[0]

    def brand_affinity(self, brand: str | None) -> float | None:
        """Share of the user's interaction weight on ``brand`` (None if no brand)."""
        if brand is None or self.total_weight <= 0:
            return None
        return self.brand_weights.get(brand, 0.0) / self.total_weight

    def category_affinity(self, category: str | None) -> float | None:
        """Share of the user's interaction weight on leaf ``category`` (None if unknown)."""
        if category is None or self.total_weight <= 0:
            return None
        return self.category_weights.get(category, 0.0) / self.total_weight


class InteractionProfiles:
    """Lookup of user, product and brand aggregates for one interaction log."""

    def __init__(self, interactions: pd.DataFrame) -> None:
        self.users: dict[str, UserProfile] = {}
        self.product_weight: dict[tuple[str, str], float] = {}
        self.brand_weight: dict[tuple[str, str], float] = {}
        if interactions.empty:
            return
        frame = interactions[
            ["user_id", "locale", "product_id", "brand_key", "interaction_type", "weight"]
        ].copy()
        # leaf category of the product (us only, mostly missing); optional column
        frame["category"] = interactions["category"] if "category" in interactions.columns else None
        for (loc, pid), w in (
            frame.groupby(["locale", "product_id"], sort=True)["weight"].sum().items()
        ):
            self.product_weight[(loc, pid)] = float(w)
        branded = frame[frame["brand_key"].notna()]
        for (loc, brand), w in (
            branded.groupby(["locale", "brand_key"], sort=True)["weight"].sum().items()
        ):
            self.brand_weight[(loc, brand)] = float(w)
        for user_id, rows in frame.groupby("user_id", sort=True):
            total = float(rows["weight"].sum())
            conv = float(rows.loc[rows["interaction_type"].isin(CONVERSION_TYPES), "weight"].sum())
            brands = rows[rows["brand_key"].notna()].groupby("brand_key")["weight"].sum()
            products = rows.groupby("product_id")["weight"].sum()
            categories = rows[rows["category"].notna()].groupby("category")["weight"].sum()
            self.users[str(user_id)] = UserProfile(
                user_id=str(user_id),
                locale=str(rows["locale"].iloc[0]),
                n_interactions=len(rows),
                total_weight=total,
                conversion_share=conv / total if total > 0 else 0.0,
                brand_weights={str(k): float(v) for k, v in brands.items()},
                product_weights={str(k): float(v) for k, v in products.items()},
                category_weights={str(k): float(v) for k, v in categories.items()},
                type_counts={
                    str(k): int(v) for k, v in rows["interaction_type"].value_counts().items()
                },
            )

    @classmethod
    def empty(cls) -> InteractionProfiles:
        """Profiles with no history at all (every user is cold, every product new)."""
        return cls(
            pd.DataFrame(
                columns=[
                    "user_id",
                    "locale",
                    "product_id",
                    "brand_key",
                    "interaction_type",
                    "weight",
                ]
            )
        )

    def user(self, user_id: str | None) -> UserProfile | None:
        """Profile of ``user_id`` or ``None`` (unknown user or no interactions)."""
        if user_id is None:
            return None
        return self.users.get(user_id)

    def n_interactions(self, user_id: str | None) -> int:
        """Interactions of ``user_id`` (0 for unknown users)."""
        profile = self.user(user_id)
        return profile.n_interactions if profile else 0

    def product_popularity(self, locale: str, product_id: str) -> float | None:
        """log1p of the total interaction weight on the product (None: never seen)."""
        w = self.product_weight.get((locale, product_id))
        return None if w is None else math.log1p(w)

    def brand_popularity(self, locale: str, brand: str | None) -> float | None:
        """log1p of the total interaction weight on the brand (None: no brand / unseen)."""
        if brand is None:
            return None
        w = self.brand_weight.get((locale, brand))
        return None if w is None else math.log1p(w)

    def summary(self) -> Mapping[str, int]:
        """Sizes of the lookup tables."""
        return {
            "users_with_history": len(self.users),
            "products_with_interactions": len(self.product_weight),
            "brands_with_interactions": len(self.brand_weight),
        }
