#!/usr/bin/env python3
"""
Deployment script for predictive maintenance application
"""

import subprocess
import sys
import os
from pathlib import Path
import argparse
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def run_command(command, description):
    """Run a shell command and handle errors"""
    logger.info(f"Running: {description}")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        logger.info(f"✅ {description} completed successfully")
        return result
    except subprocess.CalledProcessError as e:
        logger.error(f"❌ {description} failed: {e}")
        logger.error(f"Error output: {e.stderr}")
        sys.exit(1)

def install_dependencies():
    """Install Python dependencies"""
    run_command("pip install -r requirements.txt", "Installing dependencies")

def setup_environment():
    """Setup environment variables and configuration"""
    env_content = """# Predictive Maintenance Environment Variables
API_HOST=0.0.0.0
API_PORT=8000
DEBUG=true
DATA_DIR=CMAPSSData
MODELS_DIR=models
"""
    
    env_file = Path(".env")
    if not env_file.exists():
        with open(env_file, 'w') as f:
            f.write(env_content)
        logger.info("✅ Created .env file")
    else:
        logger.info("ℹ️ .env file already exists")

def create_directories():
    """Create necessary directories"""
    directories = [
        "models/lstm",
        "models/traditional", 
        "models/ensemble",
        "data/processed",
        "data/features",
        "logs"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    logger.info("✅ Created necessary directories")

def train_models(data_dir="CMAPSSData"):
    """Train all models"""
    logger.info("🚀 Starting model training...")
    
    # Check if data exists
    if not Path(data_dir).exists():
        logger.error(f"❌ Data directory {data_dir} not found")
        return False
    
    # Run training script
    command = f"python scripts/training/train_models.py --data-dir {data_dir}"
    result = run_command(command, "Training models")
    
    return result.returncode == 0

def start_backend():
    """Start FastAPI backend server"""
    logger.info("🚀 Starting FastAPI backend...")
    
    command = "uvicorn backend.api.main:app --host 0.0.0.0 --port 8000 --reload"
    logger.info(f"Backend will be available at: http://localhost:8000")
    logger.info(f"API docs at: http://localhost:8000/docs")
    
    # Run in foreground (blocking)
    subprocess.run(command, shell=True)

def start_frontend():
    """Start Streamlit frontend"""
    logger.info("🚀 Starting Streamlit frontend...")
    
    command = "streamlit run frontend/app.py --server.port 8501 --server.address 0.0.0.0"
    logger.info(f"Frontend will be available at: http://localhost:8501")
    
    # Run in foreground (blocking)
    subprocess.run(command, shell=True)

def run_tests():
    """Run test suite"""
    logger.info("🧪 Running tests...")
    
    # Run pytest if available
    try:
        run_command("python -m pytest tests/ -v", "Running tests")
        return True
    except:
        logger.warning("⚠️ pytest not available, skipping tests")
        return False

def main():
    parser = argparse.ArgumentParser(description="Deploy predictive maintenance application")
    parser.add_argument("--skip-training", action="store_true", help="Skip model training")
    parser.add_argument("--skip-deps", action="store_true", help="Skip dependency installation")
    parser.add_argument("--data-dir", default="CMAPSSData", help="Data directory path")
    parser.add_argument("--mode", choices=["backend", "frontend", "both", "setup"], 
                       default="both", help="Deployment mode")
    
    args = parser.parse_args()
    
    logger.info("🔧 Predictive Maintenance Deployment Script")
    logger.info("=" * 50)
    
    # Setup phase
    if args.mode == "setup" or True:  # Always run setup
        logger.info("📋 Setting up environment...")
        
        if not args.skip_deps:
            install_dependencies()
        
        setup_environment()
        create_directories()
        
        if not args.skip_training:
            if not train_models(args.data_dir):
                logger.error("❌ Model training failed")
                sys.exit(1)
        
        run_tests()
        
        logger.info("✅ Setup completed successfully!")
        
        if args.mode == "setup":
            logger.info("\n🎉 Deployment setup complete!")
            logger.info("To start the application:")
            logger.info("  Backend: python scripts/deployment/deploy.py --mode backend")
            logger.info("  Frontend: python scripts/deployment/deploy.py --mode frontend")
            logger.info("  Both: python scripts/deployment/deploy.py --mode both")
            return
    
    # Start services
    if args.mode == "backend":
        start_backend()
    elif args.mode == "frontend":
        start_frontend()
    elif args.mode == "both":
        logger.info("🚀 Starting both backend and frontend...")
        logger.info("Note: This will start the backend in the foreground.")
        logger.info("For production, use separate processes or docker-compose.")
        
        start_backend()

if __name__ == "__main__":
    main()