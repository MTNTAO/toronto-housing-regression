import subprocess
import sys
import os

def run():
    """ Runs the full pipeline from data generation to evaluation. """
    print("Step 1: Generating Mock Data...")
    subprocess.run([sys.executable, "src/generate_data.py"], check=True)
    
    print("\nStep 2: Training Models...")
    # Set PYTHONPATH to root to allow 'import src.xxx'
    env = os.environ.copy()
    env["PYTHONPATH"] = os.getcwd()
    
    subprocess.run([sys.executable, "src/train.py"], env=env, check=True)
    
    print("\nStep 3: Evaluating Best Model...")
    subprocess.run([sys.executable, "src/evaluate.py"], env=env, check=True)
    
    print("\nPipeline execution complete!")

if __name__ == "__main__":
    run()
