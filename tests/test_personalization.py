"""Simulated users / interactions, sessions, preference target and user profiles."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.personalization.profiles import InteractionProfiles
from src.personalization.simulation import (
    SYNTHETIC_NOTICE,
    ProductPool,
    assign_sessions,
    generate_interactions,
    history_segment,
    latent_brand_map,
    load_interactions,
    load_latent_preferences,
    preference_gain_map,
    preference_gains,
    read_manifest,
    save_simulation,
)
from src.utils.config import INTERACTION_TYPES, AppConfig, PersonalizationConfig


def toy_pool(locale: str = "us") -> ProductPool:
    rows = [(f"{locale.upper()}{i:02d}", f"brand{i % 5}") for i in range(40)]
    rows += [("NOBRAND", None)]
    return ProductPool.from_products(
        locale, pd.DataFrame(rows, columns=["product_id", "brand_key"])
    )


@pytest.fixture
def pcfg(config: AppConfig) -> PersonalizationConfig:
    return replace(config.personalization, users_per_locale={"us": 50, "es": 20, "jp": 20})


@pytest.fixture
def sim(pcfg: PersonalizationConfig):
    return generate_interactions(pcfg, {"us": toy_pool("us"), "es": toy_pool("es")}, seed=42)


def test_generation_is_reproducible_and_seed_dependent(pcfg) -> None:
    pools = {"us": toy_pool("us")}
    a = generate_interactions(pcfg, pools, seed=42)
    b = generate_interactions(pcfg, pools, seed=42)
    c = generate_interactions(pcfg, pools, seed=7)
    pd.testing.assert_frame_equal(a.interactions, b.interactions)
    pd.testing.assert_frame_equal(a.users, b.users)
    pd.testing.assert_frame_equal(a.latent, b.latent)
    assert not a.interactions.equals(c.interactions)


def test_users_follow_the_segment_mix_and_history_ranges(sim, pcfg) -> None:
    us = sim.users[sim.users["locale"] == "us"]
    assert us["segment"].value_counts().to_dict() == {"established": 30, "cold": 10, "sparse": 10}
    counts = sim.interactions.groupby("user_id").size()
    for user_id, segment, n in zip(us["user_id"], us["segment"], us["n_interactions"], strict=True):
        assert counts.get(user_id, 0) == n
        assert history_segment(n, pcfg) == segment
        if segment == "sparse":
            assert pcfg.sparse_interactions[0] <= n <= pcfg.sparse_interactions[1]
        if segment == "established":
            est = pcfg.established_interactions
            assert est["min"] <= n <= est["max"]
    cold = us.loc[us["segment"] == "cold", "user_id"]
    assert not sim.interactions["user_id"].isin(cold).any()


def test_interactions_are_labelled_synthetic_and_consistent(sim, pcfg) -> None:
    inter = sim.interactions
    assert inter["is_synthetic"].all() and sim.users["is_synthetic"].all()
    assert set(inter["interaction_type"]) <= set(INTERACTION_TYPES)
    expected = inter["interaction_type"].map(pcfg.interaction_weights)
    assert np.allclose(inter["weight"], expected)
    pool = toy_pool("us")
    us = inter[inter["locale"] == "us"]
    assert set(us["product_id"]) <= set(pool.product_ids)
    assert "NOBRAND" not in set(inter["product_id"])  # pool keeps branded products only
    for _, rows in inter.groupby("user_id"):
        assert rows["sequence"].tolist() == list(range(len(rows)))
        assert rows["timestamp"].is_monotonic_increasing
    assert SYNTHETIC_NOTICE in sim.manifest["notice"]


def test_interactions_concentrate_on_latent_brands(sim) -> None:
    latent = latent_brand_map(sim.latent)
    inter = sim.interactions
    share = np.mean(
        [b in latent[u] for u, b in zip(inter["user_id"], inter["brand_key"], strict=True)]
    )
    # strength in [0.5, 0.9] plus chance hits; 1-3 of 5 brands gives chance <= 0.6
    assert share > 0.6
    conv = inter["interaction_type"].isin(["add_to_cart", "purchase"])
    pref = np.array(
        [b in latent[u] for u, b in zip(inter["user_id"], inter["brand_key"], strict=True)]
    )
    assert conv[pref].mean() > conv[~pref].mean()  # deeper funnel for preferred brands


def test_save_and_load_keep_latent_preferences_separate(sim, tmp_path) -> None:
    manifest = save_simulation(sim, tmp_path / "interactions")
    users, inter = load_interactions(tmp_path / "interactions")
    assert "preferred_brands" not in users.columns and "preferred_brands" not in inter.columns
    pd.testing.assert_frame_equal(inter, sim.interactions)
    latent = load_latent_preferences(tmp_path / "interactions")
    assert latent["preferred_brands"].map(list).tolist() == sim.latent["preferred_brands"].tolist()
    assert read_manifest(tmp_path / "interactions")["files"] == manifest["files"]
    with pytest.raises(FileNotFoundError):
        load_interactions(tmp_path / "missing")


def test_session_assignment_is_deterministic_and_order_independent(sim, pcfg) -> None:
    brands = {1: ["brand1", "brand2"], 2: [None, "brand3"], 3: []}
    a = assign_sessions(pcfg, "us", [1, 2, 3], brands, sim.latent, seed=42)
    b = assign_sessions(pcfg, "us", [3, 2, 1], brands, sim.latent, seed=42)
    assert a == b
    assert set(a) == {1, 2, 3}
    us_users = set(sim.latent.loc[sim.latent["locale"] == "us", "user_id"])
    assert set(a.values()) <= us_users


def test_session_assignment_prefers_users_whose_brands_are_retrieved(sim, pcfg) -> None:
    latent = latent_brand_map(sim.latent)
    qids = list(range(300))
    sessions = assign_sessions(pcfg, "us", qids, {q: ["brand1"] for q in qids}, sim.latent, 42)
    matched = np.mean([("brand1" in latent[u]) for u in sessions.values()])
    always = replace(pcfg, session_brand_match_share=1.0)
    forced = assign_sessions(always, "us", qids, {q: ["brand1"] for q in qids}, sim.latent, 42)
    assert all("brand1" in latent[u] for u in forced.values())
    assert matched > 0.6


def test_preference_gains_only_boost_relevant_latent_brand_products() -> None:
    gains = preference_gains(
        np.array([1.0, 0.1, 0.0, 1.0, 1.0]),
        ["a", "a", "a", "b", None],
        [frozenset({"a"})] * 5,
        2.0,
    )
    assert gains.tolist() == [2.0, 0.2, 0.0, 1.0, 1.0]


def test_history_segments(pcfg) -> None:
    assert history_segment(0, pcfg) == "cold"
    assert history_segment(pcfg.sparse_interactions[1], pcfg) == "sparse"
    assert history_segment(pcfg.sparse_interactions[1] + 1, pcfg) == "established"


# --------------------------------------------------------------------------- #
# Profiles
# --------------------------------------------------------------------------- #
def toy_interactions() -> pd.DataFrame:
    rows = [
        ("u1", "us", "P1", "anker", "view", 1.0),
        ("u1", "us", "P1", "anker", "purchase", 5.0),
        ("u1", "us", "P2", "sony", "click", 2.0),
        ("u2", "us", "P3", None, "view", 1.0),
    ]
    return pd.DataFrame(
        rows, columns=["user_id", "locale", "product_id", "brand_key", "interaction_type", "weight"]
    )


def test_user_profiles_aggregate_history() -> None:
    profiles = InteractionProfiles(toy_interactions())
    u1 = profiles.user("u1")
    assert u1 is not None
    assert u1.n_interactions == 3 and u1.total_weight == 8.0
    assert u1.conversion_share == pytest.approx(5 / 8)
    assert u1.top_brand == "anker" and u1.n_brands == 2
    assert u1.brand_affinity("anker") == pytest.approx(6 / 8)
    assert u1.brand_affinity("jbl") == 0.0
    assert u1.brand_affinity(None) is None
    assert profiles.n_interactions("u2") == 1
    assert profiles.user("u2").n_brands == 0  # unbranded interaction only


def test_unknown_users_and_new_products_are_missing_not_zero() -> None:
    profiles = InteractionProfiles(toy_interactions())
    assert profiles.user("nobody") is None and profiles.n_interactions(None) == 0
    assert profiles.product_popularity("us", "P1") == pytest.approx(math.log1p(6.0))
    assert profiles.product_popularity("us", "NEW") is None
    assert profiles.product_popularity("es", "P1") is None  # popularity is per locale
    assert profiles.brand_popularity("us", None) is None
    empty = InteractionProfiles.empty()
    assert empty.users == {} and empty.product_popularity("us", "P1") is None


def test_pool_categories_flow_into_interactions_and_profiles(pcfg) -> None:
    rows = [
        (f"P{i:02d}", f"brand{i % 3}", ["electronics", f"cat{i % 2}"] if i < 10 else None)
        for i in range(20)
    ]
    pool = ProductPool.from_products(
        "us", pd.DataFrame(rows, columns=["product_id", "brand_key", "categories"])
    )
    data = generate_interactions(pcfg, {"us": pool}, seed=1)
    inter = data.interactions
    expected = {pid: (cats[-1] if cats else None) for pid, _, cats in rows}
    got = [c if isinstance(c, str) else None for c in inter["category"]]
    assert [expected[p] for p in inter["product_id"]] == got
    profiles = InteractionProfiles(inter)
    user = next(iter(profiles.users.values()))
    total = sum(user.category_weights.values())
    assert total <= user.total_weight
    assert user.category_affinity(None) is None
    assert user.category_affinity("no-such-category") == 0.0


def test_preference_gain_map_matches_the_previous_inline_formula() -> None:
    esci = {"A": 1.0, "B": 0.1, "C": 0.01, "D": 0.0, "E": 1.0, "F": 0.1, "G": 1.0}
    brands = {"A": "x", "B": "x", "C": "x", "D": "x", "E": "y", "F": None}  # G: no entry
    prefs = frozenset({"x"})
    for user_brands in (prefs, frozenset()):
        old = {p: g * (2.0 if brands.get(p) in user_brands else 1.0) for p, g in esci.items()}
        new = preference_gain_map(esci, brands, user_brands, 2.0)
        assert new == old and list(new) == list(esci)
        assert all(type(v) is float for v in new.values())
    assert preference_gain_map({}, brands, prefs, 2.0) == {}
