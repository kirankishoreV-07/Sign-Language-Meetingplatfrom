"""
ISL-CSLTR Indian Sign Language Dataset Loader
This script loads and explores the Indian Sign Language dataset from Kaggle
"""

import kagglehub
from kagglehub import KaggleDatasetAdapter
import os
import pandas as pd
from pathlib import Path

def explore_dataset_structure(dataset_path):
    """
    Explore the downloaded dataset structure to understand available files
    """
    print("\n" + "="*60)
    print("DATASET STRUCTURE EXPLORATION")
    print("="*60)
    
    if not os.path.exists(dataset_path):
        print(f"Dataset path does not exist: {dataset_path}")
        return None
    
    print(f"\nDataset location: {dataset_path}\n")
    
    # List all files and directories
    all_files = []
    for root, dirs, files in os.walk(dataset_path):
        level = root.replace(dataset_path, '').count(os.sep)
        indent = ' ' * 2 * level
        print(f"{indent}{os.path.basename(root)}/")
        subindent = ' ' * 2 * (level + 1)
        for file in files:
            file_path = os.path.join(root, file)
            file_size = os.path.getsize(file_path)
            size_mb = file_size / (1024 * 1024)
            print(f"{subindent}{file} ({size_mb:.2f} MB)")
            all_files.append({
                'path': file_path,
                'relative_path': os.path.relpath(file_path, dataset_path),
                'name': file,
                'extension': os.path.splitext(file)[1],
                'size_mb': size_mb
            })
    
    return all_files


def load_csv_files(dataset_path, all_files):
    """
    Load all CSV files found in the dataset
    """
    csv_files = [f for f in all_files if f['extension'].lower() == '.csv']
    
    if not csv_files:
        print("\nNo CSV files found in the dataset.")
        return {}
    
    print("\n" + "="*60)
    print("LOADING CSV FILES")
    print("="*60)
    
    dataframes = {}
    for csv_file in csv_files:
        csv_path = csv_file['path']
        csv_name = csv_file['name']
        print(f"\nLoading: {csv_name}")
        try:
            df = pd.read_csv(csv_path)
            dataframes[csv_name] = df
            print(f"  Shape: {df.shape}")
            print(f"  Columns: {list(df.columns)}")
            print(f"\n  First 3 rows:")
            print(df.head(3))
            print(f"\n  Data types:")
            print(df.dtypes)
            print(f"\n  Missing values:")
            print(df.isnull().sum())
        except Exception as e:
            print(f"  Error loading {csv_name}: {str(e)}")
    
    return dataframes


def main():
    """
    Main function to download and explore the ISL-CSLTR dataset
    """
    print("="*60)
    print("ISL-CSLTR INDIAN SIGN LANGUAGE DATASET LOADER")
    print("="*60)
    
    # Download the dataset
    print("\nDownloading dataset from Kaggle...")
    print("Dataset: drblack00/isl-csltr-indian-sign-language-dataset")
    
    try:
        # Download the entire dataset to get its structure
        dataset_path = kagglehub.dataset_download("drblack00/isl-csltr-indian-sign-language-dataset")
        print(f"\nDataset downloaded successfully to: {dataset_path}")
        
        # Explore the dataset structure
        all_files = explore_dataset_structure(dataset_path)
        
        if all_files:
            # Summary of file types
            print("\n" + "="*60)
            print("FILE TYPES SUMMARY")
            print("="*60)
            extensions = {}
            for f in all_files:
                ext = f['extension'] or 'no_extension'
                extensions[ext] = extensions.get(ext, 0) + 1
            
            for ext, count in sorted(extensions.items()):
                print(f"  {ext}: {count} file(s)")
            
            # Load CSV files if any
            dataframes = load_csv_files(dataset_path, all_files)
            
            # Check for video/image files
            media_extensions = ['.mp4', '.avi', '.mov', '.jpg', '.jpeg', '.png', '.gif']
            media_files = [f for f in all_files if f['extension'].lower() in media_extensions]
            
            if media_files:
                print("\n" + "="*60)
                print("MEDIA FILES FOUND")
                print("="*60)
                print(f"Total media files: {len(media_files)}")
                print(f"\nFirst 5 media files:")
                for f in media_files[:5]:
                    print(f"  - {f['relative_path']} ({f['size_mb']:.2f} MB)")
            
            # Save summary to file
            summary_path = "/Users/kirankishore/Downloads/sem6/PROJECTS/CV/dataset_summary.txt"
            with open(summary_path, 'w') as f:
                f.write("ISL-CSLTR Dataset Summary\n")
                f.write("="*60 + "\n\n")
                f.write(f"Dataset path: {dataset_path}\n")
                f.write(f"Total files: {len(all_files)}\n\n")
                f.write("File types:\n")
                for ext, count in sorted(extensions.items()):
                    f.write(f"  {ext}: {count} file(s)\n")
                f.write("\n\nAll files:\n")
                for f in all_files:
                    f.write(f"  {f['relative_path']} ({f['size_mb']:.2f} MB)\n")
            
            print(f"\n\nDataset summary saved to: {summary_path}")
            print(f"\nDataset location saved for future use: {dataset_path}")
            
            return dataset_path, all_files, dataframes
        
    except Exception as e:
        print(f"\nError: {str(e)}")
        print("\nMake sure you have:")
        print("1. Installed kagglehub: pip install kagglehub")
        print("2. Authenticated with Kaggle (kagglehub will prompt you)")
        print("3. Internet connection is available")
        return None, None, None


if __name__ == "__main__":
    dataset_path, all_files, dataframes = main()
    
    print("\n" + "="*60)
    print("NEXT STEPS")
    print("="*60)
    print("\nYou can now:")
    print("1. Access the dataset at the path shown above")
    print("2. Use the dataframes dictionary to work with CSV data")
    print("3. Process video/image files for sign language recognition")
    print("4. Check dataset_summary.txt for complete file listing")
