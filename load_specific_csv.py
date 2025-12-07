"""
Load specific CSV file from ISL-CSLTR dataset using pandas adapter
This script demonstrates how to load a specific file once you know its name
"""

import kagglehub
from kagglehub import KaggleDatasetAdapter
import pandas as pd

def list_available_files():
    """
    First, download the dataset to see what files are available
    """
    print("Downloading dataset to explore available files...")
    dataset_path = kagglehub.dataset_download("drblack00/isl-csltr-indian-sign-language-dataset")
    
    import os
    print(f"\nDataset location: {dataset_path}")
    print("\nAvailable files:")
    
    csv_files = []
    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            if file.endswith('.csv'):
                relative_path = os.path.relpath(os.path.join(root, file), dataset_path)
                csv_files.append(relative_path)
                print(f"  - {relative_path}")
    
    return csv_files


def load_csv_with_adapter(file_path):
    """
    Load a specific CSV file using the KaggleDatasetAdapter.PANDAS
    
    Args:
        file_path: The relative path to the CSV file within the dataset
                  (e.g., "data.csv" or "train/labels.csv")
    """
    print(f"\nLoading file: {file_path}")
    
    try:
        # Load the dataset using pandas adapter
        df = kagglehub.load_dataset(
            KaggleDatasetAdapter.PANDAS,
            "drblack00/isl-csltr-indian-sign-language-dataset",
            file_path,
        )
        
        print(f"\n✓ Successfully loaded: {file_path}")
        print(f"\nDataset shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        print(f"\nFirst 5 records:")
        print(df.head())
        print(f"\nData types:")
        print(df.dtypes)
        print(f"\nDataset info:")
        print(df.info())
        print(f"\nBasic statistics:")
        print(df.describe())
        
        return df
        
    except Exception as e:
        print(f"\n✗ Error loading file: {str(e)}")
        print("\nTips:")
        print("1. Make sure the file_path matches exactly (case-sensitive)")
        print("2. Use forward slashes (/) for subdirectories")
        print("3. Run list_available_files() first to see all available CSV files")
        return None


def main():
    """
    Main function to guide through loading the dataset
    """
    print("="*70)
    print("ISL-CSLTR Dataset - CSV File Loader with Pandas Adapter")
    print("="*70)
    
    # Step 1: List available files
    print("\nStep 1: Discovering available CSV files...")
    csv_files = list_available_files()
    
    if not csv_files:
        print("\nNo CSV files found in the dataset.")
        print("This dataset might contain only images/videos.")
        return
    
    # Step 2: Load specific file(s)
    print("\n" + "="*70)
    print("Step 2: Loading CSV files")
    print("="*70)
    
    dataframes = {}
    for csv_file in csv_files:
        df = load_csv_with_adapter(csv_file)
        if df is not None:
            dataframes[csv_file] = df
            print("\n" + "-"*70 + "\n")
    
    # Step 3: Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"\nSuccessfully loaded {len(dataframes)} CSV file(s):")
    for filename in dataframes.keys():
        print(f"  - {filename}: {dataframes[filename].shape}")
    
    print("\n\nYou can now use the 'dataframes' dictionary to access the data.")
    print("Example: dataframes['filename.csv']")
    
    return dataframes


if __name__ == "__main__":
    dataframes = main()
    
    # Additional usage example
    if dataframes:
        print("\n" + "="*70)
        print("USAGE EXAMPLE")
        print("="*70)
        print("\n# Access a specific dataframe:")
        print("df = dataframes['<filename>.csv']")
        print("\n# Explore the data:")
        print("print(df.head())")
        print("print(df.columns)")
        print("print(df.shape)")
