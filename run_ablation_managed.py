import subprocess
import sys
import os
import csv
from pathlib import Path

# CUDA Optimization for Windows
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

scenarios = ["Full_Pipeline", "No_Pruning", "No_Distill", "No_Quant"]
# Drastically reduced for speed (Ablation study only needs trends)
# 3 epochs, 100 batches max per epoch
common_args = ["--epochs", "3", "--fine-tune-epochs", "1", "--num-workers", "0", "--batch-size", "16", "--max-batches", "100"]

summary_csv = Path("results/ablation/ablation_summary.csv")

def get_finished_scenarios():
    if not summary_csv.exists():
        return set()
    try:
        with open(summary_csv, "r") as f:
            reader = csv.DictReader(f)
            return {row["scenario"] for row in reader}
    except Exception:
        return set()

finished = get_finished_scenarios()

for scenario in scenarios:
    if scenario in finished:
        print(f"\n>>> Skipping scenario {scenario} (already finished)")
        continue
        
    print(f"\n\n" + "="*60)
    print(f">>> MANAGING SCENARIO: {scenario}")
    print("="*60)
    cmd = [sys.executable, "run_ablation_studies.py", "--scenario", scenario] + common_args
    print(f"Executing: {' '.join(cmd)}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"!!! Scenario {scenario} failed with return code {result.returncode}")
    else:
        print(f"--- Scenario {scenario} completed successfully.")

print("\n\nAll scenarios processed.")
