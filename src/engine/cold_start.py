"""Cold Start Engine.

Finds similar SKUs using embedding vectors and transfers demand profile.
Since we only have 5 SKUs in the sample dataset, this acts as a stub structure.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from src.core.config import ColdStartConfig
from src.core.logger import get_logger

logger = get_logger("cold_start")


class ColdStartEngine:
    """Embedding-based cold start profile transfer."""

    def __init__(self, config: ColdStartConfig) -> None:
        self.config = config

    def _cosine_similarity(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """Calculate cosine similarity."""
        if np.linalg.norm(v1) == 0 or np.linalg.norm(v2) == 0:
            return 0.0
        return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))

    def find_similar_skus(self, target_sku_emb: list[float], catalog_embs: dict[str, list[float]]) -> list[tuple[str, float]]:
        """Find top-K similar SKUs."""
        v_target = np.array(target_sku_emb)
        sims = []
        for sku, emb in catalog_embs.items():
            sim = self._cosine_similarity(v_target, np.array(emb))
            sims.append((sku, sim))
            
        # Sort desc
        sims.sort(key=lambda x: x[1], reverse=True)
        return sims[:self.config.top_k_similar_skus]

    def process(self, df: pl.DataFrame) -> pl.DataFrame:
        """Identify cold start SKUs and mock transfer process."""
        logger.info("Evaluating cold start conditions...")
        
        # Cold start items are usually those with history < 8 weeks
        agg = df.group_by(["sku_id", "store_id"]).agg([
            pl.count().alias("history_weeks")
        ])
        
        cold = agg.filter(pl.col("history_weeks") < 8)
        if cold.height > 0:
            logger.info("Found {} SKUxStore series in cold start phase.", cold.height)
            # Embedding demand transfer logic goes here...
        else:
            logger.info("No cold start series detected.")
            
        return df
