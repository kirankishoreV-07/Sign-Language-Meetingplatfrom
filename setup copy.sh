#!/bin/bash

# Setup script for ISL-CSLTR Indian Sign Language Dataset Project
# This script installs required dependencies and prepares the environment

echo "=================================="
echo "ISL-CSLTR Dataset Project Setup"
echo "=================================="

# Check Python version
echo -e "\nChecking Python version..."
python3 --version

# Create virtual environment (optional but recommended)
echo -e "\nDo you want to create a virtual environment? (recommended) [y/n]"
read -r response
if [[ "$response" == "y" ]] || [[ "$response" == "Y" ]]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo "Activating virtual environment..."
    source venv/bin/activate
    echo "✓ Virtual environment created and activated"
else
    echo "Skipping virtual environment creation"
fi

# Install dependencies
echo -e "\nInstalling dependencies from requirements.txt..."
pip install --upgrade pip
pip install -r requirements.txt

echo -e "\n=================================="
echo "Setup Complete!"
echo "=================================="

if [[ "$response" == "y" ]] || [[ "$response" == "Y" ]]; then
    echo -e "\nTo activate the virtual environment in the future, run:"
    echo "  source venv/bin/activate"
fi

echo -e "\nNext steps:"
echo "1. Run: python load_isl_dataset.py"
echo "   This will download and explore the entire dataset structure"
echo ""
echo "2. Once you know the CSV file names, use: python load_specific_csv.py"
echo "   This will load specific CSV files using the pandas adapter"
echo ""
echo "3. Configure your Kaggle API credentials if prompted"
echo "   Visit: https://www.kaggle.com/settings/account"
echo "   Download kaggle.json and place it in ~/.kaggle/"
