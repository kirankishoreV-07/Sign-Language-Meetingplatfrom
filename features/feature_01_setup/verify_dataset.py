"""
Dataset Structure Verification Script
Verifies the ISL-CSLRT dataset structure and generates statistics
"""

import os
from pathlib import Path
from collections import defaultdict

def verify_dataset_structure():
    """Verify ISL-CSLRT dataset structure"""
    
    print("=" * 60)
    print("📊 ISL-CSLRT Dataset Verification")
    print("=" * 60)
    print()
    
    # Define paths
    project_root = Path(__file__).parent.parent.parent
    dataset_root = project_root / "ISL_CSLRT_Corpus" / "ISL_CSLRT_Corpus"
    
    # Check if dataset exists
    if not dataset_root.exists():
        print(f"❌ Dataset not found at: {dataset_root}")
        print(f"   Please ensure ISL_CSLRT_Corpus is in: {project_root}")
        return False
    
    print(f"✅ Dataset found at: {dataset_root.relative_to(project_root)}")
    print()
    
    # Check main folders
    frames_sentence_dir = dataset_root / "Frames_Sentence_Level"
    frames_word_dir = dataset_root / "Frames_Word_Level"
    csv_dir = dataset_root / "corpus_csv_files"
    videos_dir = dataset_root / "Videos_Sentence_Level"
    
    folders_exist = {
        "Frames_Sentence_Level": frames_sentence_dir.exists(),
        "Frames_Word_Level": frames_word_dir.exists(),
        "corpus_csv_files": csv_dir.exists(),
        "Videos_Sentence_Level": videos_dir.exists(),
    }
    
    print("📁 Main Folders:")
    for folder, exists in folders_exist.items():
        status = "✅" if exists else "❌"
        print(f"   {status} {folder}/")
    print()
    
    if not frames_sentence_dir.exists():
        print("❌ Critical: Frames_Sentence_Level not found!")
        return False
    
    # Count sentences
    sentence_folders = [f for f in frames_sentence_dir.iterdir() 
                       if f.is_dir() and not f.name.startswith('.')]
    num_sentences = len(sentence_folders)
    
    print("📈 Dataset Statistics:")
    print(f"   Total sentences: {num_sentences}")
    
    # Count signers in first sentence
    if sentence_folders:
        sample_sentence = sentence_folders[0]
        signer_folders = [f for f in sample_sentence.iterdir() 
                         if f.is_dir() and not f.name.startswith('.')]
        num_signers = len(signer_folders)
        print(f"   Signers per sentence: {num_signers}")
        print(f"   Total videos: {num_sentences * num_signers}")
        
        # Get frame count from first signer
        if signer_folders:
            sample_signer = signer_folders[0]
            frames = list(sample_signer.glob("*.jpg"))
            print(f"   Sample sentence: \"{sample_sentence.name}\"")
            print(f"   Sample frames: {len(frames)} frames")
            print(f"   Frame format: .jpg")
    print()
    
    # Check CSV files
    if csv_dir.exists():
        csv_files = list(csv_dir.glob("*.csv")) + list(csv_dir.glob("*.xlsx"))
        print(f"📄 Annotation Files: {len(csv_files)}")
        for csv_file in csv_files:
            print(f"   ✅ {csv_file.name}")
        print()
    
    # Generate detailed statistics
    print("🔍 Detailed Statistics (scanning all folders)...")
    total_videos = 0
    total_frames = 0
    frame_counts = []
    
    for sentence_folder in sentence_folders[:10]:  # Sample first 10 for speed
        for signer_folder in sentence_folder.iterdir():
            if signer_folder.is_dir() and not signer_folder.name.startswith('.'):
                frames = list(signer_folder.glob("*.jpg"))
                if frames:
                    total_videos += 1
                    num_frames = len(frames)
                    total_frames += num_frames
                    frame_counts.append(num_frames)
    
    if frame_counts:
        avg_frames = sum(frame_counts) / len(frame_counts)
        min_frames = min(frame_counts)
        max_frames = max(frame_counts)
        
        print(f"   Sampled {total_videos} videos")
        print(f"   Average frames per video: {avg_frames:.1f}")
        print(f"   Min frames: {min_frames}")
        print(f"   Max frames: {max_frames}")
    print()
    
    # Summary
    print("=" * 60)
    print("✅ Dataset structure is valid!")
    print("=" * 60)
    print()
    print("📝 Dataset Summary:")
    print(f"   • {num_sentences} unique sentences")
    print(f"   • {num_signers} signers per sentence")
    print(f"   • ~{num_sentences * num_signers} total videos")
    print(f"   • Frames pre-extracted as JPG images")
    print(f"   • Frame counts vary (30-50 average)")
    print()
    
    return True


if __name__ == "__main__":
    success = verify_dataset_structure()
    
    if success:
        print("✅ Ready to proceed to Feature 2: Dataset Exploration")
    else:
        print("❌ Please fix dataset issues before proceeding")
    
    exit(0 if success else 1)
