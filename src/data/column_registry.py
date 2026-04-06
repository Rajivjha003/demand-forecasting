"""Feature column registry and gating.

Acts as a gatekeeper to ensure forbidden columns (like stock_on_hand)
never inadvertently leak into the main demand model training path.
"""

from __future__ import annotations

from src.core.config import FeaturesConfig
from src.core.exceptions import FeatureGatingError


class ColumnRegistry:
    """Manages feature sets and enforces column gating rules."""

    def __init__(self, config: FeaturesConfig) -> None:
        self.config = config
        self._forbidden = set(self.config.forbidden_from_main)
        self._identity = set(self.config.identity_columns)
        self._targets = set(self.config.target_columns)

        # Main model features: everything not explicitly restricted
        # Wait, the config defines them. Let's explicitly define allowed types.
        # But wait, in config, we don't list all 130 main features explicitly.
        # For safety, let's provide methods to filter a provided dataframe's columns.

    def validate_no_forbidden(self, columns: list[str]) -> None:
        """Validate that none of the target columns are in the forbidden list."""
        intersect = self._forbidden.intersection(columns)
        if intersect:
            raise FeatureGatingError(f"Forbidden columns found in input: {intersect}")

    def get_main_model_features(self, df_columns: list[str]) -> list[str]:
        """Return columns safe for the main demand model."""
        safe_cols = []
        for col in df_columns:
            if col in self._identity:
                continue
            if col in self._targets:
                continue
            if col in self._forbidden:
                continue
            if col in self.config.sensing_only:
                continue
            if col in self.config.raw_string_columns:
                continue
            if col in self.config.auxiliary_model_features:
                continue
            safe_cols.append(col)
        return safe_cols

    def get_categorical_features(self, df_columns: list[str]) -> list[str]:
        """Return categorical features available in the DF."""
        cats = set(self.config.categorical_features)
        return [c for c in df_columns if c in cats]

    def get_tft_covariates(self, df_columns: list[str]) -> tuple[list[str], list[str]]:
        """Return (static_covariates, known_covariates) for TFT."""
        stat_cov = [c for c in self.config.static_covariates_tft if c in df_columns]
        known_cov = [c for c in self.config.known_covariates_tft if c in df_columns]
        return stat_cov, known_cov
