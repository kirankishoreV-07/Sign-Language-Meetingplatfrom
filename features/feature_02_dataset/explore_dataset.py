"""
Feature 2: ISL-CSLRT Dataset Exploration
Comprehensive analysis of the Indian Sign Language dataset
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from configs.config import config

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class DatasetExplorer:
    """Explore and analyze ISL-CSLRT dataset"""
    
    def __init__(self):
        self.dataset_root = project_root / "ISL_CSLRT_Corpus" / "ISL_CSLRT_Corpus"
        self.frames_dir = self.dataset_root / "Frames_Sentence_Level"
        self.csv_dir = self.dataset_root / "corpus_csv_files"
        
        # Create results directory
        self.results_dir = project_root / "results" / "feature_02_exploration"
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"📊 Dataset Explorer Initialized")
        print(f"Dataset root: {self.dataset_root}")
        print(f"Results will be saved to: {self.results_dir}")
    
    def load_annotations(self):
        """Load CSV annotations"""
        print("\n📑 Loading Annotations...")
        
        # Load ISL Corpus sign glosses
        gloss_file = self.csv_dir / "ISL Corpus sign glosses.csv"
        if gloss_file.exists():
            self.glosses_df = pd.read_csv(gloss_file)
            print(f"✅ Loaded glosses: {len(self.glosses_df)} entries")
            print(f"   Columns: {list(self.glosses_df.columns)}")
        else:
            print(f"⚠️  Glosses file not found: {gloss_file}")
            self.glosses_df = None
        
        # Load corpus details
        details_file = self.csv_dir / "ISL_CSLRT_Corpus details.xlsx"
        if details_file.exists():
            self.corpus_details = pd.read_excel(details_file)
            print(f"✅ Loaded corpus details: {len(self.corpus_details)} entries")
        else:
            print(f"⚠️  Corpus details not found")
            self.corpus_details = None
        
        # Load frame details
        frame_file = self.csv_dir / "ISL_CSLRT_Corpus_frame_details.xlsx"
        if frame_file.exists():
            self.frame_details = pd.read_excel(frame_file)
            print(f"✅ Loaded frame details: {len(self.frame_details)} entries")
        else:
            print(f"⚠️  Frame details not found")
            self.frame_details = None
    
    def explore_structure(self):
        """Explore dataset directory structure"""
        print("\n📁 Exploring Dataset Structure...")
        
        # Get all sentence folders
        sentence_folders = sorted([f for f in self.frames_dir.iterdir() 
                                  if f.is_dir() and not f.name.startswith('.')])
        
        print(f"\n📊 Dataset Statistics:")
        print(f"   Total sentence folders: {len(sentence_folders)}")
        
        # Analyze each sentence
        stats = []
        for sentence_folder in tqdm(sentence_folders, desc="Analyzing sentences"):
            sentence_name = sentence_folder.name
            
            # Get signer folders
            signer_folders = [f for f in sentence_folder.iterdir() 
                            if f.is_dir() and not f.name.startswith('.')]
            
            for signer_folder in signer_folders:
                signer_id = signer_folder.name
                
                # Count frames
                frames = list(signer_folder.glob("*.jpg"))
                num_frames = len(frames)
                
                stats.append({
                    'sentence': sentence_name,
                    'signer': signer_id,
                    'num_frames': num_frames,
                    'path': str(signer_folder)
                })
        
        self.structure_df = pd.DataFrame(stats)
        
        print(f"\n📈 Structure Analysis:")
        print(f"   Total videos: {len(self.structure_df)}")
        print(f"   Unique sentences: {self.structure_df['sentence'].nunique()}")
        print(f"   Unique signers: {self.structure_df['signer'].nunique()}")
        print(f"   Total frames: {self.structure_df['num_frames'].sum():,}")
        
        # Frame statistics
        print(f"\n🎬 Frame Statistics:")
        print(f"   Mean frames per video: {self.structure_df['num_frames'].mean():.1f}")
        print(f"   Median frames per video: {self.structure_df['num_frames'].median():.0f}")
        print(f"   Min frames: {self.structure_df['num_frames'].min()}")
        print(f"   Max frames: {self.structure_df['num_frames'].max()}")
        print(f"   Std deviation: {self.structure_df['num_frames'].std():.1f}")
        
        return self.structure_df
    
    def analyze_distributions(self):
        """Analyze data distributions"""
        print("\n📊 Analyzing Distributions...")
        
        # Sentence distribution
        sentence_counts = self.structure_df['sentence'].value_counts()
        print(f"\n📝 Sentence Distribution:")
        print(f"   Most common: '{sentence_counts.index[0]}' ({sentence_counts.iloc[0]} videos)")
        print(f"   Least common: '{sentence_counts.index[-1]}' ({sentence_counts.iloc[-1]} videos)")
        
        # Signer distribution
        signer_counts = self.structure_df.groupby('signer')['num_frames'].agg(['count', 'mean', 'sum'])
        print(f"\n👤 Signer Distribution:")
        print(signer_counts)
        
        # Frame length distribution
        print(f"\n🎬 Frame Length Distribution:")
        frame_bins = pd.cut(self.structure_df['num_frames'], 
                           bins=[0, 20, 30, 40, 50, 100])
        frame_dist = frame_bins.value_counts().sort_index()
        for interval, count in frame_dist.items():
            print(f"   {interval}: {count} videos ({count/len(self.structure_df)*100:.1f}%)")
    
    def create_visualizations(self):
        """Create comprehensive visualizations"""
        print("\n📊 Creating Visualizations...")
        
        # Create figure with subplots
        fig = plt.figure(figsize=(20, 12))
        
        # 1. Frame count distribution
        ax1 = plt.subplot(2, 3, 1)
        self.structure_df['num_frames'].hist(bins=30, edgecolor='black', alpha=0.7)
        plt.axvline(self.structure_df['num_frames'].mean(), 
                   color='red', linestyle='--', label=f'Mean: {self.structure_df["num_frames"].mean():.1f}')
        plt.axvline(self.structure_df['num_frames'].median(), 
                   color='green', linestyle='--', label=f'Median: {self.structure_df["num_frames"].median():.0f}')
        plt.xlabel('Number of Frames', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.title('Distribution of Frame Counts', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 2. Box plot by signer
        ax2 = plt.subplot(2, 3, 2)
        self.structure_df.boxplot(column='num_frames', by='signer', ax=ax2)
        plt.xlabel('Signer ID', fontsize=12)
        plt.ylabel('Number of Frames', fontsize=12)
        plt.title('Frame Distribution by Signer', fontsize=14, fontweight='bold')
        plt.suptitle('')  # Remove default title
        
        # 3. Top 15 sentences by video count
        ax3 = plt.subplot(2, 3, 3)
        top_sentences = self.structure_df['sentence'].value_counts().head(15)
        top_sentences.plot(kind='barh', ax=ax3, color='skyblue', edgecolor='black')
        plt.xlabel('Number of Videos', fontsize=12)
        plt.ylabel('Sentence', fontsize=12)
        plt.title('Top 15 Sentences by Video Count', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        # 4. Videos per signer
        ax4 = plt.subplot(2, 3, 4)
        signer_counts = self.structure_df['signer'].value_counts().sort_index()
        signer_counts.plot(kind='bar', ax=ax4, color='lightcoral', edgecolor='black')
        plt.xlabel('Signer ID', fontsize=12)
        plt.ylabel('Number of Videos', fontsize=12)
        plt.title('Videos per Signer', fontsize=14, fontweight='bold')
        plt.xticks(rotation=0)
        
        # 5. Cumulative frame distribution
        ax5 = plt.subplot(2, 3, 5)
        sorted_frames = np.sort(self.structure_df['num_frames'].values)
        cumulative = np.arange(1, len(sorted_frames) + 1) / len(sorted_frames) * 100
        plt.plot(sorted_frames, cumulative, linewidth=2, color='purple')
        plt.xlabel('Number of Frames', fontsize=12)
        plt.ylabel('Cumulative Percentage', fontsize=12)
        plt.title('Cumulative Distribution of Frame Counts', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        # 6. Heatmap: Sentence vs Signer
        ax6 = plt.subplot(2, 3, 6)
        pivot_table = self.structure_df.pivot_table(
            values='num_frames', 
            index='signer', 
            columns='sentence', 
            aggfunc='mean'
        )
        # Show only first 20 sentences for readability
        pivot_subset = pivot_table.iloc[:, :20]
        sns.heatmap(pivot_subset, cmap='YlOrRd', cbar_kws={'label': 'Avg Frames'}, ax=ax6)
        plt.title('Avg Frames: Signer vs Sentence (First 20)', fontsize=14, fontweight='bold')
        plt.xlabel('Sentence', fontsize=12)
        plt.ylabel('Signer ID', fontsize=12)
        plt.xticks(rotation=90, fontsize=8)
        
        plt.tight_layout()
        
        # Save figure
        viz_path = self.results_dir / "dataset_exploration.png"
        plt.savefig(viz_path, dpi=300, bbox_inches='tight')
        print(f"✅ Visualization saved: {viz_path}")
        plt.close()
        
        # Additional: Detailed sentence length analysis
        fig2, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Violin plot
        import matplotlib.patches as mpatches
        axes[0].violinplot([self.structure_df[self.structure_df['signer']==str(i)]['num_frames'].values 
                            for i in range(1, 8)], 
                          positions=range(1, 8), 
                          showmeans=True, 
                          showmedians=True)
        axes[0].set_xlabel('Signer ID', fontsize=12)
        axes[0].set_ylabel('Number of Frames', fontsize=12)
        axes[0].set_title('Frame Distribution by Signer (Violin Plot)', fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # Sentence length categories
        categories = pd.cut(self.structure_df['num_frames'], 
                          bins=[0, 15, 25, 35, 100], 
                          labels=['Very Short\n(0-15)', 'Short\n(16-25)', 
                                 'Medium\n(26-35)', 'Long\n(36+)'])
        cat_counts = categories.value_counts()
        axes[1].bar(range(len(cat_counts)), cat_counts.values, 
                   color=['#ff9999', '#66b3ff', '#99ff99', '#ffcc99'],
                   edgecolor='black', linewidth=1.5)
        axes[1].set_xticks(range(len(cat_counts)))
        axes[1].set_xticklabels(cat_counts.index, fontsize=11)
        axes[1].set_ylabel('Number of Videos', fontsize=12)
        axes[1].set_title('Video Length Categories', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3, axis='y')
        
        # Add percentages on bars
        for i, v in enumerate(cat_counts.values):
            axes[1].text(i, v + 5, f'{v}\n({v/len(self.structure_df)*100:.1f}%)', 
                        ha='center', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        viz_path2 = self.results_dir / "detailed_analysis.png"
        plt.savefig(viz_path2, dpi=300, bbox_inches='tight')
        print(f"✅ Detailed analysis saved: {viz_path2}")
        plt.close()
    
    def save_statistics(self):
        """Save statistics to CSV"""
        print("\n💾 Saving Statistics...")
        
        # Save structure dataframe
        csv_path = self.results_dir / "dataset_structure.csv"
        self.structure_df.to_csv(csv_path, index=False)
        print(f"✅ Structure data saved: {csv_path}")
        
        # Save summary statistics
        summary = {
            'Total Videos': len(self.structure_df),
            'Unique Sentences': self.structure_df['sentence'].nunique(),
            'Unique Signers': self.structure_df['signer'].nunique(),
            'Total Frames': self.structure_df['num_frames'].sum(),
            'Mean Frames': self.structure_df['num_frames'].mean(),
            'Median Frames': self.structure_df['num_frames'].median(),
            'Min Frames': self.structure_df['num_frames'].min(),
            'Max Frames': self.structure_df['num_frames'].max(),
            'Std Frames': self.structure_df['num_frames'].std(),
        }
        
        summary_df = pd.DataFrame([summary])
        summary_path = self.results_dir / "summary_statistics.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"✅ Summary statistics saved: {summary_path}")
        
        # Print summary
        print("\n" + "="*60)
        print("📊 DATASET SUMMARY")
        print("="*60)
        for key, value in summary.items():
            if isinstance(value, float):
                print(f"{key:.<35} {value:>10.2f}")
            else:
                print(f"{key:.<35} {value:>10,}")
        print("="*60)
    
    def run_full_exploration(self):
        """Run complete exploration pipeline"""
        print("\n" + "="*60)
        print("🚀 ISL-CSLRT Dataset Exploration")
        print("="*60)
        
        # Load annotations
        self.load_annotations()
        
        # Explore structure
        self.explore_structure()
        
        # Analyze distributions
        self.analyze_distributions()
        
        # Create visualizations
        self.create_visualizations()
        
        # Save statistics
        self.save_statistics()
        
        print("\n" + "="*60)
        print("✅ Dataset Exploration Complete!")
        print("="*60)
        print(f"\n📂 Results saved to: {self.results_dir}")
        print("\n📝 Next Steps:")
        print("   1. Review visualizations in results/feature_02_exploration/")
        print("   2. Check dataset_structure.csv for detailed info")
        print("   3. Ready to proceed to Feature 3: Landmark Extraction")
        print("="*60)


def main():
    """Main execution"""
    explorer = DatasetExplorer()
    explorer.run_full_exploration()


if __name__ == "__main__":
    main()
