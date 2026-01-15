import subprocess
import sys

def run_script(script_name):
    result = subprocess.run([sys.executable, script_name], capture_output=False)
    if result.returncode != 0:
        sys.exit(1)

if __name__ == "__main__":
    scripts = [
        "eda.py",
        "preprocessing.py",
        "vectorization.py",
        "data_split.py",
        "model_training.py",
        "model_evaluation.py"
    ]
    
    for script in scripts:
        run_script(script)
    
