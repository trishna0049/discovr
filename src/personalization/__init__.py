"""Personalisation (Phase 5): SIMULATED users / interactions and user profiles.

ESCI has no user histories, so users and interactions are simulated
(:mod:`src.personalization.simulation`) and kept apart from the ESCI data. Profiles
(:mod:`src.personalization.profiles`) aggregate the observable interaction log only.
"""

from src.personalization.profiles import InteractionProfiles, UserProfile
from src.personalization.simulation import (
    SYNTHETIC_NOTICE,
    ProductPool,
    SimulatedData,
    assign_sessions,
    generate_interactions,
    history_segment,
    latent_brand_map,
    load_interactions,
    load_latent_preferences,
    preference_gain_map,
    preference_gains,
    save_simulation,
)

__all__ = [
    "SYNTHETIC_NOTICE",
    "InteractionProfiles",
    "ProductPool",
    "SimulatedData",
    "UserProfile",
    "assign_sessions",
    "generate_interactions",
    "history_segment",
    "latent_brand_map",
    "load_interactions",
    "load_latent_preferences",
    "preference_gain_map",
    "preference_gains",
    "save_simulation",
]
