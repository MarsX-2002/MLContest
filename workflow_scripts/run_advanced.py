import subprocess
import os

def run_advanced_pipeline():
    print("=== Step 1: Advanced Feature Engineering ===")
    subprocess.run(["python", "src/features/advanced_features.py"], check=True)
    
    # Update paths in training scripts to use advanced data
    # I'll modify the existing scripts slightly to accept data path
    
    print("\n=== Step 2: Retraining Base Models with 10-Fold CV ===")
    
    # We'll use modified versions or pass arguments
    # To keep it simple for now, I'll update the scripts themselves to use train_advanced.csv
    
    print("\n[Action Required] Training models on advanced features...")
    # I will execute these in sequence in the terminal
    
if __name__ == "__main__":
    run_advanced_pipeline()
