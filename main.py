"""Main CLI entry point for the Demand Forecasting System."""

import argparse
import sys
from pathlib import Path

from src.core.config import load_config
from src.core.logger import setup_logger
from src.pipeline.backtest import BacktestEngine
from src.pipeline.inference_pipeline import InferencePipeline
from src.pipeline.train_pipeline import TrainingPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Demand Forecasting System")
    parser.add_argument(
        "command",
        choices=["train", "backtest", "inference", "api"],
        help="Pipeline to run",
    )
    parser.add_argument(
        "--config-dir",
        type=str,
        default="config",
        help="Path to configuration directory",
    )
    parser.add_argument(
        "--engine",
        type=str,
        default="lightgbm",
        choices=["lightgbm", "tft"],
        help="Machine Learning model engine to use",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Force rebuild of parsed data, ignoring cached parquets",
    )

    args = parser.parse_args()

    # Load Config (Pydantic will raise ConfigError on failure)
    try:
        config = load_config(args.config_dir)
    except Exception as exc:
        print(f"FATAL ERROR: Configuration loading failed\n{exc}")
        sys.exit(1)

    # Setup Loguru
    setup_logger(
        log_dir=config.logging.log_dir,
        log_level=config.logging.log_level,
        rotation=config.logging.rotation,
        retention=config.logging.retention,
        serialize_json=config.logging.serialize_json,
        console_enabled=config.logging.console_enabled,
    )

    # Dispatch to specific pipeline
    try:
        if args.command == "train":
            pipeline = TrainingPipeline(config, engine=args.engine)
            pipeline.run(force_rebuild_data=args.force_rebuild)
            
        elif args.command == "backtest":
            pipeline = BacktestEngine(config, engine=args.engine)
            pipeline.run()
            
        elif args.command == "inference":
            pipeline = InferencePipeline(config)
            pipeline.run()
            
        elif args.command == "api":
            import uvicorn
            print("Starting World-Class ASGI Application Framework on port 8000...")
            uvicorn.run("src.api.server:app", host="0.0.0.0", port=8000, reload=False)
            
    except Exception as exc:
        # PipelineStageError will have full context bound via logging
        from loguru import logger
        logger.exception("Pipeline failed unrecoverably.")
        sys.exit(1)


if __name__ == "__main__":
    main()
