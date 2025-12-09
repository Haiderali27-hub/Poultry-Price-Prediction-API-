"""
================================================================================
🧹 CLEANUP SCRIPT
================================================================================
Removes old/unnecessary files from workspace
================================================================================
"""

import os
import shutil
from pathlib import Path

# Files/folders to DELETE from main workspace
TO_DELETE_MAIN = [
    'agbro.py',
    'all_cities_predict.py',
    'app.py',
    'cleaner_agbro.py',
    'extract_features.py',
    'linearity_check.py',
    'pickle_model.py',
    'predict.py',
    'test_pickle.py',
    'train_predict.py',
    'Working_SAVE_PREDICT.py',
    'check_ready.py',
    'debug_columns.py',
    'diagnose_features.py',
    'find_nan_culprit.py',
    'quick_test.py',
    'ALL_CITIES_LINEARITY_ANALYSIS.png',
    'IMPLEMENTATION_SUMMARY.md',
    'QUICKSTART.md',
    'README_v2.md',
    'training_log.txt',
    'scheduler.log',
    'models_selected/',
    'pickled_models/',
    'plots/',
    'validation_reports/',
    'models_unified/',  # Keep only production_models in V2
]

# Files/folders to DELETE from ROOMI AUTOMATION V2
TO_DELETE_V2 = [
    'claude_v3.py',
    'cleaner_fuel.py',
    'clean_feed_scrape.py',
    'clean_feed_scrapee.py',
    'debug.py',
    'deep_pre.py',
    'deep_predict.py',
    'feed_s_claude.py',
    'inflation_scrape.py',
    'main.py',
    'main2.py',
    'nbp_nointer_scrape.py',
    'predict.py',
    'V3.py',
    'v3_deep.py',
    'catboost_info/',
    'models/',  # Old models
    'models_selected/',
    'v3_enhanced/',
    'v3_ensemble_delta/',
    'v3_hybrid_fixed/',
    'v3_hybrid_retrained/',
    'fixed_models/',  # Old version
]

# Files to KEEP in ROOMI AUTOMATION V2
TO_KEEP_V2 = [
    'production_training.py',
    'production_api.py',
    'automated_scraper.py',
    'automated_scheduler.py',
    'requirements_production.txt',
    'Dockerfile',
    'docker-compose.yml',
    'data/',
    'production_models/',
    'venv/',
    '.vscode/',
]

def delete_path(path, base_dir):
    """Delete file or directory"""
    full_path = os.path.join(base_dir, path)
    
    if os.path.exists(full_path):
        try:
            if os.path.isdir(full_path):
                shutil.rmtree(full_path)
                print(f"  ✅ Deleted directory: {path}")
            else:
                os.remove(full_path)
                print(f"  ✅ Deleted file: {path}")
            return True
        except Exception as e:
            print(f"  ❌ Error deleting {path}: {e}")
            return False
    else:
        print(f"  ⏭️  Skipped (not found): {path}")
        return False

def cleanup_main_workspace():
    """Clean up main workspace"""
    print("\n🧹 Cleaning up main workspace...")
    print("-" * 60)
    
    base_dir = r"c:\Users\DELL\Downloads\poultry_price_predictor"
    deleted = 0
    
    for item in TO_DELETE_MAIN:
        if delete_path(item, base_dir):
            deleted += 1
    
    print(f"\n✅ Deleted {deleted}/{len(TO_DELETE_MAIN)} items from main workspace")

def cleanup_v2_workspace():
    """Clean up ROOMI AUTOMATION V2"""
    print("\n🧹 Cleaning up ROOMI AUTOMATION V2...")
    print("-" * 60)
    
    base_dir = r"c:\Users\DELL\Downloads\poultry_price_predictor\ROOMI AUTOMATION V2"
    deleted = 0
    
    for item in TO_DELETE_V2:
        if delete_path(item, base_dir):
            deleted += 1
    
    print(f"\n✅ Deleted {deleted}/{len(TO_DELETE_V2)} items from V2 workspace")

def create_production_structure():
    """Create clean production structure"""
    print("\n📁 Creating production structure...")
    print("-" * 60)
    
    v2_dir = r"c:\Users\DELL\Downloads\poultry_price_predictor\ROOMI AUTOMATION V2"
    
    dirs_to_create = [
        'production_models',
        'logs',
        'backups'
    ]
    
    for dir_name in dirs_to_create:
        dir_path = os.path.join(v2_dir, dir_name)
        os.makedirs(dir_path, exist_ok=True)
        print(f"  ✅ Created: {dir_name}/")
    
    print("\n✅ Production structure ready")

def main():
    """Main cleanup workflow"""
    print("="*80)
    print("🧹 WORKSPACE CLEANUP")
    print("="*80)
    print("\nThis will DELETE old/unnecessary files.")
    print("Production files in ROOMI AUTOMATION V2 will be PRESERVED.")
    
    response = input("\n⚠️  Continue? (yes/no): ").lower()
    
    if response != 'yes':
        print("\n❌ Cleanup cancelled")
        return
    
    # Cleanup
    cleanup_main_workspace()
    cleanup_v2_workspace()
    create_production_structure()
    
    print("\n" + "="*80)
    print("✅ CLEANUP COMPLETED!")
    print("="*80)
    print("\n📂 Production workspace: ROOMI AUTOMATION V2/")
    print("   ├── production_training.py")
    print("   ├── production_api.py")
    print("   ├── automated_scraper.py")
    print("   ├── automated_scheduler.py")
    print("   ├── data/")
    print("   ├── production_models/")
    print("   └── logs/")
    print("\n🚀 Ready for production deployment!")

if __name__ == "__main__":
    main()
