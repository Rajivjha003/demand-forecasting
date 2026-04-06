"""Full Training Pipeline."""

from __future__ import annotations

from pathlib import Path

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

logger = get_logger("train_pipeline")


class TrainingPipeline:
    """Orchestrates the entire training process."""

    def __init__(self, config: MasterConfig, engine: str = "lightgbm") -> None:
        self.config = config
        self.engine = engine

    @log_duration("pipeline_run")
    def run(self, force_rebuild_data: bool = False) -> None:
        """Run the training pipeline end-to-end."""
        logger.info("Starting Training Pipeline...")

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

        # 3. Classify
        try:
            classifier = DemandTypeClassifier(self.config.business_rules.demand_type_thresholds)
            class_results = classifier.classify(df)
            df = classifier.add_classification_to_df(df, class_results)
        except Exception as exc:
            raise PipelineStageError("Classification failed", stage="classifier") from exc

        # 4. Split
        # For simple training, we just take the last split.
        try:
            splitter = WalkForwardSplitter(
                val_weeks=4, test_weeks=0 # No test set for pure training run
            )
            splits = list(splitter.split(df))
            last_split = splits[-1]
            logger.info(
                "Training on {} to {}, validating on {} to {}",
                last_split.train_start, last_split.train_end,
                last_split.val_start, last_split.val_end
            )
        except Exception as exc:
            raise PipelineStageError("Data splitting failed", stage="splitter") from exc

        # 5. Route & Train
        try:
            router = ModelRouter(self.config)
            train_segments = router.split_by_routing(last_split.train_df)
            val_segments = router.split_by_routing(last_split.val_df)
            
            trained_artifacts = {}
            target_engine = getattr(self, "engine", "lightgbm")

            for d_type, segment_train_df in train_segments.items():
                logger.info(f"Training {target_engine} models for segment: {d_type}")
                
                if d_type not in val_segments:
                    logger.warning("No validation data for {}, skipping.", d_type)
                    continue
                    
                segment_val_df = val_segments[d_type]
                
                # Dynamic Factory Routing
                if target_engine.lower() == "tft":
                    from src.models.tft_trainer import TFTForecaster
                    model = TFTForecaster(demand_type=DemandType(d_type))
                else:
                    from src.models.lgbm_trainer import LightGBMForecaster
                    model = LightGBMForecaster(demand_type=DemandType(d_type))
                    
                artifact = model.fit(segment_train_df, segment_val_df, self.config)
                
                trained_artifacts[d_type] = artifact

                # 6. Save
                save_path = self.config.paths.model_artifacts / f"{target_engine.lower()}_{d_type}.pkl"
                model.save(save_path)
                logger.info("Saved {} {} model to {}", target_engine, d_type, save_path)

        except Exception as exc:
            raise PipelineStageError("Model training/saving failed", stage="training") from exc

        logger.info("Training pipeline completed successfully.")
