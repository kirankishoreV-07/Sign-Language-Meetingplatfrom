"""
Feature 2: Dataset Exploration Test
Verify that dataset exploration completed successfully
"""

import sys
from pathlib import Path
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


def print_header(text):
    """Print formatted header"""
    print("\n" + "=" * 60)
    print(f"  {text}")
    print("=" * 60)


def test_exploration_results():
    """Test if exploration results exist"""
    print("\n📊 Test 1: Exploration Results")
    print("-" * 60)
    
    results_dir = project_root / "results" / "feature_02_exploration"
    
    if not results_dir.exists():
        print(f"   ❌ Results directory not found")
        return False
    
    print(f"   ✅ Results directory exists")
    
    # Check for required files
    required_files = [
        "dataset_structure.csv",
        "summary_statistics.csv",
        "dataset_exploration.png",
        "detailed_analysis.png"
    ]
    
    all_exist = True
    for filename in required_files:
        filepath = results_dir / filename
        if filepath.exists():
            print(f"   ✅ {filename}")
        else:
            print(f"   ❌ {filename} - MISSING")
            all_exist = False
    
    return all_exist


def test_dataset_structure():
    """Test dataset structure CSV"""
    print("\n📁 Test 2: Dataset Structure Data")
    print("-" * 60)
    
    csv_path = project_root / "results" / "feature_02_exploration" / "dataset_structure.csv"
    
    if not csv_path.exists():
        print(f"   ❌ Structure CSV not found")
        return False
    
    try:
        df = pd.read_csv(csv_path)
        print(f"   ✅ Structure CSV loaded")
        print(f"   Total videos: {len(df)}")
        print(f"   Unique sentences: {df['sentence'].nunique()}")
        print(f"   Unique signers: {df['signer'].nunique()}")
        print(f"   Total frames: {df['num_frames'].sum():,}")
        
        # Validate required columns
        required_cols = ['sentence', 'signer', 'num_frames', 'path']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            print(f"   ❌ Missing columns: {missing_cols}")
            return False
        
        print(f"   ✅ All required columns present")
        
        # Check for reasonable values
        if len(df) < 600:  # Should be around 679
            print(f"   ⚠️  Low video count: {len(df)}")
        
        if df['num_frames'].sum() < 15000:  # Should be around 18,863
            print(f"   ⚠️  Low frame count: {df['num_frames'].sum()}")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Error loading CSV: {e}")
        return False


def test_summary_statistics():
    """Test summary statistics"""
    print("\n📈 Test 3: Summary Statistics")
    print("-" * 60)
    
    csv_path = project_root / "results" / "feature_02_exploration" / "summary_statistics.csv"
    
    if not csv_path.exists():
        print(f"   ❌ Summary CSV not found")
        return False
    
    try:
        df = pd.read_csv(csv_path)
        print(f"   ✅ Summary statistics loaded")
        
        # Display key metrics
        for col in df.columns:
            value = df[col].iloc[0]
            if isinstance(value, (int, float)):
                print(f"   {col}: {value:,.2f}")
            else:
                print(f"   {col}: {value}")
        
        # Validate reasonable ranges
        total_videos = df['Total Videos'].iloc[0]
        total_frames = df['Total Frames'].iloc[0]
        
        if total_videos < 600:
            print(f"   ⚠️  Low video count")
        else:
            print(f"   ✅ Video count looks good")
        
        if total_frames < 15000:
            print(f"   ⚠️  Low frame count")
        else:
            print(f"   ✅ Frame count looks good")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Error loading summary: {e}")
        return False


def test_visualizations():
    """Test if visualizations were created"""
    print("\n🎨 Test 4: Visualizations")
    print("-" * 60)
    
    results_dir = project_root / "results" / "feature_02_exploration"
    
    viz_files = [
        ("dataset_exploration.png", "Main exploration dashboard"),
        ("detailed_analysis.png", "Detailed analysis plots")
    ]
    
    all_exist = True
    for filename, description in viz_files:
        filepath = results_dir / filename
        if filepath.exists():
            size_kb = filepath.stat().st_size / 1024
            print(f"   ✅ {description}")
            print(f"      {filename} ({size_kb:.1f} KB)")
        else:
            print(f"   ❌ {description} - MISSING")
            all_exist = False
    
    return all_exist


def test_data_quality():
    """Test data quality checks"""
    print("\n🔍 Test 5: Data Quality")
    print("-" * 60)
    
    csv_path = project_root / "results" / "feature_02_exploration" / "dataset_structure.csv"
    
    try:
        df = pd.read_csv(csv_path)
        
        # Check for missing values
        missing = df.isnull().sum()
        if missing.sum() == 0:
            print(f"   ✅ No missing values")
        else:
            print(f"   ⚠️  Missing values found:")
            for col, count in missing[missing > 0].items():
                print(f"      {col}: {count}")
        
        # Check for duplicates
        duplicates = df.duplicated().sum()
        if duplicates == 0:
            print(f"   ✅ No duplicate entries")
        else:
            print(f"   ⚠️  {duplicates} duplicate entries found")
        
        # Check frame counts
        zero_frames = (df['num_frames'] == 0).sum()
        if zero_frames == 0:
            print(f"   ✅ All videos have frames")
        else:
            print(f"   ❌ {zero_frames} videos with 0 frames")
        
        # Check signer distribution
        signer_counts = df['signer'].value_counts()
        print(f"\n   Signer distribution:")
        for signer, count in signer_counts.sort_index().items():
            print(f"      Signer {signer}: {count} videos")
        
        # Check if distribution is roughly equal
        if signer_counts.std() < 10:
            print(f"   ✅ Signers roughly equally distributed")
        else:
            print(f"   ⚠️  Uneven signer distribution (std={signer_counts.std():.1f})")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Error in quality check: {e}")
        return False


def run_all_tests():
    """Run all tests and generate report"""
    print_header("🚀 Feature 2: Dataset Exploration Test Suite")
    print(f"\nProject Root: {project_root}")
    
    tests = [
        ("Exploration Results", test_exploration_results),
        ("Dataset Structure Data", test_dataset_structure),
        ("Summary Statistics", test_summary_statistics),
        ("Visualizations", test_visualizations),
        ("Data Quality", test_data_quality),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n❌ Test '{name}' crashed: {e}")
            results.append((name, False))
    
    # Summary
    print_header("📊 TEST SUMMARY")
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"   {status:12} | {name}")
    
    print(f"\n   Total: {passed}/{total} tests passed")
    
    # Final verdict
    print("\n" + "=" * 60)
    if passed == total:
        print("🎉 ALL TESTS PASSED!")
        print("✅ Feature 2 Complete!")
        print("\n📝 Dataset Summary:")
        
        # Load and display quick summary
        try:
            summary_path = project_root / "results" / "feature_02_exploration" / "summary_statistics.csv"
            summary = pd.read_csv(summary_path)
            print(f"   • Videos: {summary['Total Videos'].iloc[0]:,.0f}")
            print(f"   • Sentences: {summary['Unique Sentences'].iloc[0]:.0f}")
            print(f"   • Signers: {summary['Unique Signers'].iloc[0]:.0f}")
            print(f"   • Total Frames: {summary['Total Frames'].iloc[0]:,.0f}")
            print(f"   • Avg Frames/Video: {summary['Mean Frames'].iloc[0]:.1f}")
        except:
            pass
        
        print("\n📝 Next Steps:")
        print("   1. Review visualizations in results/feature_02_exploration/")
        print("   2. Mark Feature 2 complete in PROJECT_PLAN.md")
        print("   3. Start Feature 3: Landmark Extraction")
    else:
        print("⚠️  SOME TESTS FAILED")
        print(f"   {total - passed} test(s) need attention")
        print("\n📝 Action Items:")
        for name, result in results:
            if not result:
                print(f"   • Fix: {name}")
    print("=" * 60)
    
    return passed == total


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
