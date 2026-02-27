#!/usr/bin/env python3
"""
Training script for all predictive maintenance models
"""

import argparse
import logging
from pathlib import Path


import sys
import os

# Add project root to path
# This allows running the script from anywhere (project root or scripts dir)
# and successfully importing modules from the 'models' package.
root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if root_path not in sys.path:
    sys.path.append(root_path)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Train predictive maintenance models")
    parser.add_argument("--model-type", choices=["lstm", "random_forest", "ensemble", "all"], 
                       default="all", help="Type of model to train")
    parser.add_argument("--subset", choices=["FD001", "FD002", "FD003", "FD004", "all"],
                       default="FD001", help="Dataset subset to use")
    parser.add_argument("--data-dir", default="CMAPSSData", help="Data directory path")
    parser.add_argument("--models-dir", default="models", help="Models output directory")
    
    args = parser.parse_args()
    
    # Create directories
    Path(args.models_dir).mkdir(parents=True, exist_ok=True)
    
    # Determine subsets to train on
    if args.subset == "all":
        subsets = ['FD001', 'FD002', 'FD003', 'FD004']
    else:
        subsets = [args.subset]
    
    if args.model_type == "all" or args.model_type == "random_forest":
        logger.info("Training Random Forest models...")
        from models.traditional.random_forest import RULRandomForestTrainer
        trainer = RULRandomForestTrainer()
        results = trainer.train_all_subsets(args.data_dir, subsets=subsets)
        logger.info(f"Random Forest training completed: {results}")
    
    if args.model_type == "all" or args.model_type == "lstm":
        logger.info("Training LSTM models...")
        from models.lstm.lstm_model import RULLSTMTrainer
        trainer = RULLSTMTrainer()
        results = trainer.train_all_subsets(args.data_dir, subsets=subsets)
        logger.info(f"LSTM training completed: {results}")
    
    if args.model_type == "all" or args.model_type == "ensemble":
        logger.info("Training Ensemble models...")
        from models.ensemble.ensemble import EnsembleTrainer
        trainer = EnsembleTrainer()
        results = trainer.train_all_subsets(args.data_dir, subsets=subsets)
        logger.info(f"Ensemble training completed: {results}")
    
    logger.info("All training completed successfully!")

if __name__ == "__main__":
    main()