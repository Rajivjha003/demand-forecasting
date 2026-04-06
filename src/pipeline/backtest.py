"""Backtest Engine."""

from __future__ import annotations

import polars as pl

from src.core.config import MasterConfig
from src.core.exceptions import PipelineStageError
from src.core.logger import get_logger, log_duration
from src.core.types import DemandType, ModelType
from src.data.loader import DataLoader
from src.data.splitter import WalkForwardSplitter
from src.data.validator import DataValidator
from src.engine.classifier import DemandTypeClassifier
from src.models.lgbm_trainer import LightGBMForecaster
from src.models.model_router import ModelRouter
from src.ops.metrics import ForecastMetrics

logger = get_logger("backtest")


class BacktestEngine:
    """Walk-forward backtest orchestrator."""

    def __init__(self, config: MasterConfig, engine: str = "lightgbm") -> None:
        self.config = config
        self.engine = engine

    @log_duration("backtest_run")
    def run(self, force_rebuild_data: bool = False) -> None:
        """Run the temporal backtest pipeline end-to-end to generate accuracy readouts."""
        logger.info("Initializing Walk-Forward Backtesting Engine...")

        # 1. Load Data
        try:
            loader = DataLoader(
                self.config.paths.raw_data, self.config.paths.cleansed_data
            )
            df = loader.load_dataset(force_rebuild=force_rebuild_data)
        except Exception as exc:
            raise PipelineStageError("Failed to load data", stage="data_load") from exc

        # 2. Validate Data
        try:
            validator = DataValidator(self.config)
            validator.validate(df)
        except Exception as exc:
            raise PipelineStageError("Data validation failed", stage="validator") from exc

        # 3. Classify (We classify globally, though ideally it should be fold-specific)
        try:
            classifier = DemandTypeClassifier(self.config.business_rules.demand_type_thresholds)
            class_results = classifier.classify(df)
            df = classifier.add_classification_to_df(df, class_results)
        except Exception as exc:
            raise PipelineStageError("Classification failed", stage="classifier") from exc

        # 4. Split
        try:
            # Doing 3 folds, each 4 weeks long.
            splitter = WalkForwardSplitter(
                val_weeks=4, test_weeks=0
            )
            splits = list(splitter.split(df))
        except Exception as exc:
            raise PipelineStageError("Data splitting failed", stage="splitter") from exc

        # Track results across all folds
        all_fold_reports = []

        # 5. Evaluate each fold
        for i, split in enumerate(splits, 1):
            logger.info(
                "\n--- Starting Fold {}/{} | Train: {}..{} | Val: {}..{} ---",
                i, len(splits), split.train_start, split.train_end, split.val_start, split.val_end
            )
            
            router = ModelRouter(self.config)
            train_segments = router.split_by_routing(split.train_df)
            val_segments = router.split_by_routing(split.val_df)
            
            fold_predictions = []

            for d_type, segment_train_df in train_segments.items():
                if d_type not in val_segments:
                    continue
                    
                segment_val_df = val_segments[d_type]
                
                # Dynamic Factory Routing
                target_engine = getattr(self, "engine", "lightgbm")
                if target_engine.lower() == "tft":
                    from src.models.tft_trainer import TFTForecaster
                    model = TFTForecaster(demand_type=DemandType(d_type))
                else:
                    from src.models.lgbm_trainer import LightGBMForecaster
                    model = LightGBMForecaster(demand_type=DemandType(d_type))
                    
                model.fit(segment_train_df, segment_val_df, self.config)
                
                # Inference
                pred_result = model.predict(segment_val_df, quantiles=["P10", "P50", "P90"])
                
                # Join predictions back to ground truth
                # We retain the identity cols and attach the P10, P50, P90 arrays
                result_df = segment_val_df.select([
                    "sku_id", "store_id", "week_start_date", "corrected_demand_units"
                ]).with_columns([
                    pred_result.predictions["P10"],
                    pred_result.predictions["P50"],
                    pred_result.predictions["P90"]
                ])
                
                fold_predictions.append(result_df)
            
            if not fold_predictions:
                logger.warning("No predictions generated for fold {}.", i)
                continue
                
            # Master evaluate for fold
            fold_master_df = pl.concat(fold_predictions)
            logger.info("Evaluating Fold {} metrics across {} rows", i, fold_master_df.height)
            
            report = ForecastMetrics.evaluate(fold_master_df)
            all_fold_reports.append(report)
            
            logger.info(
                "Fold {} Results -> WAPE: {:.1f}%, Bias: {:.1f}%, MASE: {:.2f}",
                i, report.wape * 100, report.bias * 100, report.mase or 0.0
            )

        if all_fold_reports:
            mean_wape = sum(r.wape for r in all_fold_reports) / len(all_fold_reports)
            mean_bias = sum(r.bias for r in all_fold_reports) / len(all_fold_reports)
            
            logger.info("\n==============================================")
            logger.info("BACKTEST COMPLETE: {} FOLDS", len(all_fold_reports))
            logger.info("MEAN SYSTEM WAPE: {:.1f}%", mean_wape * 100)
            logger.info("MEAN SYSTEM BIAS: {:.1f}%", mean_bias * 100)
            logger.info("==============================================\n")
        else:
            logger.warning("Backtest completed but no predictions were scored.")
