#!/bin/bash

# Sign Language Translation Project - Setup Script
# This script sets up the complete project environment

echo "=========================================="
echo "Sign Language Translation Project Setup"
echo "=========================================="
echo ""

# Check Python version
echo "📌 Checking Python version..."
python3 --version

if [ $? -ne 0 ]; then
    echo "❌ Python 3 not found. Please install Python 3.9 or higher."
    exit 1
fi

echo "✅ Python found"
echo ""

# Create project directory structure
echo "📁 Creating project directory structure..."

# Main directories
mkdir -p data/{raw,processed,augmented,splits}
mkdir -p data/raw/videos
mkdir -p data/raw/annotations
mkdir -p models/{checkpoints,pretrained,exports}
mkdir -p src/{preprocessing,models,training,inference,utils}
mkdir -p notebooks
mkdir -p logs/tensorboard
mkdir -p results/{metrics,visualizations,reports}
mkdir -p configs
mkdir -p tests

# Create .gitkeep files to preserve empty directories
touch data/raw/.gitkeep
touch data/processed/.gitkeep
touch data/augmented/.gitkeep
touch models/checkpoints/.gitkeep
touch models/pretrained/.gitkeep
touch logs/.gitkeep
touch results/metrics/.gitkeep
touch results/visualizations/.gitkeep

echo "✅ Directory structure created"
echo ""

# Create virtual environment
echo "🐍 Creating virtual environment..."
python3 -m venv venv

if [ $? -ne 0 ]; then
    echo "❌ Failed to create virtual environment"
    exit 1
fi

echo "✅ Virtual environment created"
echo ""

# Activate virtual environment
echo "🔄 Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "📦 Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo "📥 Installing dependencies (this may take 5-10 minutes)..."
echo ""

# Install PyTorch first (CPU version for Mac)
echo "Installing PyTorch..."
pip install torch torchvision torchaudio

# Install other requirements
echo "Installing other packages..."
pip install -r requirements.txt

if [ $? -ne 0 ]; then
    echo "❌ Failed to install some dependencies"
    echo "⚠️  You may need to install some packages manually"
else
    echo "✅ All dependencies installed successfully"
fi

echo ""
echo "=========================================="
echo "✅ Setup Complete!"
echo "=========================================="
echo ""
echo "📝 Next steps:"
echo "1. Activate virtual environment: source venv/bin/activate"
echo "2. Run verification: python src/utils/verify_setup.py"
echo "3. Start with Feature 2: Dataset download"
echo ""
echo "🚀 Happy coding!"
