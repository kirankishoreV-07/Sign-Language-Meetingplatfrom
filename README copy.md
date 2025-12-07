# ISL-CSLTR Indian Sign Language Dataset Project

This project helps you work with the [ISL-CSLTR Indian Sign Language Dataset](https://www.kaggle.com/datasets/drblack00/isl-csltr-indian-sign-language-dataset) from Kaggle.

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# Make setup script executable
chmod +x setup.sh

# Run setup script
./setup.sh
```

Or manually install:
```bash
pip install -r requirements.txt
```

### 2. Configure Kaggle API (First Time Only)

1. Go to [Kaggle Account Settings](https://www.kaggle.com/settings/account)
2. Click "Create New API Token"
3. Download `kaggle.json`
4. Place it in the correct location:
   ```bash
   mkdir -p ~/.kaggle
   mv ~/Downloads/kaggle.json ~/.kaggle/
   chmod 600 ~/.kaggle/kaggle.json
   ```

### 3. Load the Dataset

#### Option A: Explore Full Dataset Structure
```bash
python load_isl_dataset.py
```

This script will:
- Download the complete dataset
- Explore all files and folders
- Automatically load all CSV files
- Display dataset statistics
- Save a summary to `dataset_summary.txt`

#### Option B: Load Specific CSV Files
```bash
python load_specific_csv.py
```

This script will:
- List all available CSV files
- Load them using the pandas adapter
- Display detailed information about each file

## 📁 Project Structure

```
CV/
├── load_isl_dataset.py      # Full dataset exploration script
├── load_specific_csv.py     # Load specific CSV with pandas adapter
├── requirements.txt         # Python dependencies
├── setup.sh                # Setup script
├── README.md               # This file
└── dataset_summary.txt     # Generated after running load_isl_dataset.py
```

## 🔧 Scripts Explained

### `load_isl_dataset.py`
- **Purpose**: Download and explore the entire dataset
- **Best for**: First-time exploration, understanding dataset structure
- **Output**: Displays all files, loads all CSVs, saves summary

### `load_specific_csv.py`
- **Purpose**: Load specific CSV files using KaggleDatasetAdapter.PANDAS
- **Best for**: When you know which file you need
- **Usage**: Fill in the `file_path` variable with the exact CSV filename

## 📊 Using the Dataset

After running the scripts, you can use the loaded data:

```python
# Example: After running load_specific_csv.py
import pandas as pd

# The script returns a dictionary of dataframes
# Access your data like this:
df = dataframes['your_file.csv']

# Explore the data
print(df.head())
print(df.info())
print(df.describe())

# Work with the data
# ... your analysis here ...
```

## 🔑 Key Features

- ✅ Automatic dataset download from Kaggle
- ✅ Complete dataset structure exploration
- ✅ Automatic CSV file detection and loading
- ✅ Support for video/image files detection
- ✅ Detailed statistics and summaries
- ✅ Easy-to-use pandas adapter integration

## 📝 Notes

- The dataset will be cached locally after the first download
- Subsequent runs will use the cached version (much faster)
- Check `dataset_summary.txt` for a complete file listing
- The scripts handle authentication automatically via kagglehub

## 🐛 Troubleshooting

### "kagglehub not found"
```bash
pip install kagglehub
```

### "Authentication required"
Make sure your `kaggle.json` is in `~/.kaggle/` with proper permissions:
```bash
chmod 600 ~/.kaggle/kaggle.json
```

### "No CSV files found"
The dataset might contain only images/videos. Check `dataset_summary.txt` for the complete file structure.

## 📚 Additional Resources

- [Kaggle Dataset](https://www.kaggle.com/datasets/drblack00/isl-csltr-indian-sign-language-dataset)
- [KaggleHub Documentation](https://github.com/Kaggle/kagglehub)
- [Kaggle API Setup](https://www.kaggle.com/docs/api)

## 🎯 Next Steps

1. Run `load_isl_dataset.py` to understand the dataset structure
2. Identify the CSV files you need
3. Use `load_specific_csv.py` or modify the `file_path` parameter
4. Start building your sign language recognition model!

---

**Dataset**: ISL-CSLTR Indian Sign Language Dataset  
**Source**: Kaggle (drblack00)  
**Purpose**: Continuous Sign Language Translation and Recognition
