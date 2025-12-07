"""
Quick Start Script for Feature 1
Run this to complete Feature 1 setup
"""

import os
import sys
from pathlib import Path

def print_header(text):
    """Print formatted header"""
    print("\n" + "=" * 60)
    print(f"  {text}")
    print("=" * 60)

def run_command(cmd, description):
    """Run a shell command and report status"""
    print(f"\n📌 {description}...")
    print(f"   Command: {cmd}")
    result = os.system(cmd)
    if result == 0:
        print(f"   ✅ Success")
        return True
    else:
        print(f"   ❌ Failed (exit code: {result})")
        return False

def main():
    print_header("FEATURE 1: Quick Setup")
    
    print("""
This script will:
1. Make setup.sh executable
2. Run setup.sh (creates folders, installs packages)
3. Run verification tests

This will take 5-10 minutes depending on your internet speed.
    """)
    
    response = input("Continue? (y/n): ")
    if response.lower() != 'y':
        print("Setup cancelled.")
        return
    
    project_root = Path(__file__).parent.parent.parent
    os.chdir(project_root)
    
    print(f"\n📁 Working directory: {project_root}")
    
    # Step 1: Make setup.sh executable
    if not run_command("chmod +x setup.sh", "Making setup.sh executable"):
        print("\n⚠️  Could not make setup.sh executable")
        print("   Run manually: chmod +x setup.sh")
        return
    
    # Step 2: Run setup.sh
    print_header("Running Setup Script")
    print("This will take 5-10 minutes...")
    print("(Installing PyTorch, MediaPipe, OpenCV, and other packages)")
    
    if not run_command("./setup.sh", "Running setup script"):
        print("\n⚠️  Setup script failed")
        print("\n📝 Manual setup instructions:")
        print("   1. Create venv: python3 -m venv venv")
        print("   2. Activate: source venv/bin/activate")
        print("   3. Install: pip install -r requirements.txt")
        return
    
    # Step 3: Run verification
    print_header("Running Verification Tests")
    
    if not run_command("source venv/bin/activate && python src/utils/verify_setup.py", 
                      "Verifying installation"):
        print("\n⚠️  Verification failed")
        print("   Check src/utils/verify_setup.py output for details")
        return
    
    # Step 4: Run feature test
    print_header("Testing Feature 1")
    
    if not run_command("source venv/bin/activate && python features/feature_01_setup/test_feature.py",
                      "Running feature tests"):
        print("\n⚠️  Feature tests failed")
        return
    
    # Success!
    print_header("FEATURE 1 COMPLETE! 🎉")
    
    print("""
✅ Environment set up successfully!
✅ All packages installed
✅ All tests passed

📝 Next Steps:
   1. Activate environment: source venv/bin/activate
   2. Read: features/feature_02_dataset/README.md
   3. Start Feature 2: Dataset Download

💡 Tip: Always activate venv before working:
   source venv/bin/activate
    """)

if __name__ == "__main__":
    main()
