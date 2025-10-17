#!/usr/bin/env python3
"""
Diagnose why training loss is so high (3.26)
Check training data and dataset issues
"""
from pathlib import Path
from envpath.env import MANGA109_ROOT, DATA_SYNTHETIC_ROOT, TRAIN_ROOT

def check_training_data():
    print("=" * 80)
    print("TRAINING DATA DIAGNOSIS")
    print("=" * 80)
    
    print("\n1. Checking Manga109 Dataset:")
    print(f"   Path: {MANGA109_ROOT}")
    print(f"   Exists: {MANGA109_ROOT.exists()}")
    
    if MANGA109_ROOT.exists():
        data_csv = MANGA109_ROOT / "data.csv"
        if data_csv.exists():
            import pandas as pd
            df = pd.read_csv(data_csv)
            train_df = df[df['split'] == 'train']
            test_df = df[df['split'] == 'test']
            print(f"   ✓ data.csv found")
            print(f"   Training samples: {len(train_df)}")
            print(f"   Test samples: {len(test_df)}")
            
            if len(train_df) < 5000:
                print(f"   ⚠️  WARNING: Only {len(train_df)} training samples!")
                print("      This is very low. Need 10,000+ for good results")
        else:
            print(f"   ✗ data.csv NOT FOUND")
            print(f"   Expected at: {data_csv}")
            print("   Run: python data/process_manga109s.py")
    else:
        print(f"   ✗ Manga109 directory not found!")
        print("   You need to download and extract Manga109-s dataset")
    
    print("\n2. Checking Synthetic Data:")
    print(f"   Path: {DATA_SYNTHETIC_ROOT}")
    print(f"   Exists: {DATA_SYNTHETIC_ROOT.exists()}")
    
    if DATA_SYNTHETIC_ROOT.exists():
        meta_dir = DATA_SYNTHETIC_ROOT / "meta"
        img_dir = DATA_SYNTHETIC_ROOT / "img"
        
        if meta_dir.exists():
            packages = list(meta_dir.glob("*.csv"))
            print(f"   Metadata packages: {len(packages)}")
            
            total_synthetic = 0
            for pkg in packages:
                import pandas as pd
                df = pd.read_csv(pkg)
                total_synthetic += len(df)
            
            print(f"   Total synthetic samples: {total_synthetic}")
            
            if total_synthetic < 10000:
                print(f"   ⚠️  WARNING: Only {total_synthetic} synthetic samples!")
                print("      Recommended: 100,000+ for good generalization")
            elif total_synthetic < 50000:
                print(f"   ⚠️  {total_synthetic} samples is okay but could be better")
            else:
                print(f"   ✓ Good amount of synthetic data")
        else:
            print(f"   ✗ No synthetic data generated")
            print("   Run: python synthetic_data_generator/run_generate.py")
    else:
        print(f"   ✗ Synthetic data directory not found")
    
    print("\n3. Training Loss Analysis:")
    print("   Your final loss: 3.26")
    print("   Expected for good model: < 0.5")
    print("   Difference: 6.5x too high!")
    print()
    print("   Possible causes:")
    print("   ❌ Insufficient training data (< 50K samples)")
    print("   ❌ Training not converged (need more epochs)")
    print("   ❌ Learning rate issues")
    print("   ❌ Data quality problems")
    
    print("\n4. Checking training checkpoints:")
    if TRAIN_ROOT.exists():
        checkpoints = list(TRAIN_ROOT.glob("checkpoint-*"))
        print(f"   Found {len(checkpoints)} checkpoints")
        
        # Check if training logs exist
        log_file = TRAIN_ROOT / "trainer_state.json"
        if log_file.exists():
            import json
            with open(log_file) as f:
                state = json.load(f)
            
            if 'log_history' in state:
                logs = state['log_history']
                print(f"\n   Training progress:")
                
                train_losses = [log['loss'] for log in logs if 'loss' in log]
                if train_losses:
                    print(f"   Initial loss: {train_losses[0]:.4f}")
                    print(f"   Final loss:   {train_losses[-1]:.4f}")
                    print(f"   Improvement:  {train_losses[0] - train_losses[-1]:.4f}")
                    
                    if train_losses[-1] > 2.0:
                        print("   ❌ Loss still very high - model undertrained!")
                    elif train_losses[-1] > 1.0:
                        print("   ⚠️  Loss moderately high - needs more training")
                    else:
                        print("   ✓ Loss looks reasonable")
                
                eval_losses = [log.get('eval_loss') for log in logs if 'eval_loss' in log]
                if eval_losses:
                    print(f"\n   Validation losses: {[f'{l:.4f}' for l in eval_losses[-3:]]}")
    
    print("\n" + "=" * 80)
    print("RECOMMENDATIONS:")
    print("=" * 80)
    
    # Calculate total data
    total_data = 0
    has_manga109 = (MANGA109_ROOT / "data.csv").exists()
    has_synthetic = (DATA_SYNTHETIC_ROOT / "meta").exists()
    
    if has_manga109:
        df = pd.read_csv(MANGA109_ROOT / "data.csv")
        total_data += len(df[df['split'] == 'train'])
    
    if has_synthetic:
        meta_dir = DATA_SYNTHETIC_ROOT / "meta"
        for pkg in meta_dir.glob("*.csv"):
            df = pd.read_csv(pkg)
            total_data += len(df)
    
    print(f"\nTotal training data: {total_data} samples")
    
    if total_data < 10000:
        print("\n❌ CRITICAL: Not enough data!")
        print("   - Generate more synthetic data")
        print("   - Process Manga109 dataset")
        print("   - Target: 50K+ samples minimum")
    elif total_data < 50000:
        print("\n⚠️  Data amount is borderline")
        print("   - Generate more synthetic data for better results")
        print("   - Or train for more epochs (15-20)")
    else:
        print("\n✓ Data amount is good")
        print("   If loss is still high:")
        print("   - Train for more epochs")
        print("   - Check learning rate")
        print("   - Verify data quality")

if __name__ == "__main__":
    check_training_data()
