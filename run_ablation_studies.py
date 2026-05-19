from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from torch import nn

from run_advanced_pipeline import (
    _create_dataloaders,
    _load_teacher_checkpoint,
    _prune_teacher,
    _fine_tune_teacher,
    _train_student_distillation,
    _quantize_student,
    _resolve_num_classes
)
from src.utils import ensure_dir, save_json, set_seed, load_json
from src.train_utils import checkpoint_size_mb, evaluate

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Ablation Studies for the Advanced Compression Pipeline.")
    parser.add_argument("--dataset", type=str, choices=["cifar10"], default="cifar10")
    parser.add_argument("--reference-json", type=str, default="results/baseline_reference.json")
    parser.add_argument("--teacher-model", type=str, default=None)
    parser.add_argument("--config", type=str, default="configs/preprocessing.json")
    parser.add_argument("--output-dir", type=str, default="results/ablation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=15) # Reduced for ablation speed
    parser.add_argument("--fine-tune-epochs", type=int, default=2) # Reduced
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None) # For debugging/fast run
    parser.add_argument("--scenario", type=str, default="all", choices=["all", "Full_Pipeline", "No_Pruning", "No_Distill", "No_Quant"])
    return parser.parse_args()

import gc

def run_scenario(name: str, use_pruning: bool, use_distill: bool, use_quant: bool, args: argparse.Namespace, loaders: Dict, device: torch.device, num_classes: int) -> Dict[str, Any]:
    print(f"\n" + "="*50)
    print(f">>> SCENARIO: {name}")
    print(f">>> Flags: Pruning={use_pruning}, Distillation={use_distill}, Quantization={use_quant}")
    print("="*50)
    
    start_time = time.perf_counter()
    
    # 1. Load Teacher (always start from fresh ResNet-18)
    teacher, teacher_meta = _load_teacher_checkpoint(args.dataset, args, device, num_classes)
    
    # 2. Pruning
    if use_pruning:
        print("--- Step: Pruning Teacher ---")
        _prune_teacher(teacher, sparsity=0.3)
        if args.fine_tune_epochs > 0:
            print(f"--- Step: Fine-tuning Pruned Teacher ({args.fine_tune_epochs} eps) ---")
            _fine_tune_teacher(teacher, loaders, device, args.fine_tune_epochs, 0.01, 0.9, 5e-4, 5, 0.1, args.max_batches, args.max_batches)
    
    # 3. Distillation (Architecture Change)
    if use_distill:
        print("--- Step: Distillation (Teacher -> MobileNetV2) ---")
        distill_args = argparse.Namespace(
            student_model="mobilenet_v2",
            lr=0.01, momentum=0.9, weight_decay=5e-4,
            scheduler="step", step_size=5, gamma=0.1,
            epochs=args.epochs, patience=5,
            temperature=4.0, alpha=0.5,
            max_train_batches=args.max_batches,
            max_val_batches=args.max_batches,
            max_test_batches=args.max_batches
        )
        distill_stats = _train_student_distillation(teacher, loaders, device, args.dataset, distill_args)
        final_model = distill_stats["student"]
        
        # Free teacher memory if possible
        del teacher
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print("--- Step: Skipping Distillation (Staying on ResNet-18) ---")
        final_model = teacher
        
    # 4. Quantization
    if use_quant:
        print("--- Step: Quantization (Int8) ---")
        quant_stats = _quantize_student(final_model, loaders, "fbgemm", "static", 32, device)
        final_model = quant_stats["quantized_model"]
        
    total_time = time.perf_counter() - start_time
    
    # Final evaluation
    print("--- Step: Final Evaluation ---")
    criterion = nn.CrossEntropyLoss()
    eval_device = torch.device("cpu") if use_quant else device
    final_model = final_model.to(eval_device)
    
    eval_metrics = evaluate(final_model, loaders["test"], criterion, eval_device, max_batches=args.max_batches)
    
    # Save checkpoint to measure size
    temp_checkpoint = Path(args.output_dir) / "checkpoints" / f"ablation_{name}.pt"
    ensure_dir(temp_checkpoint.parent)
    torch.save(final_model.state_dict(), temp_checkpoint)
    size_mb = checkpoint_size_mb(str(temp_checkpoint))
    
    res = {
        "scenario": name,
        "pruning": use_pruning,
        "distill": use_distill,
        "quant": use_quant,
        "accuracy": round(eval_metrics["acc"], 4),
        "size_mb": round(size_mb, 2),
        "time_min": round(total_time / 60, 2)
    }
    
    # CLEANUP
    del final_model
    gc.collect()
    torch.cuda.empty_cache()
    
    print(f"Results for {name}: Acc={res['accuracy']}, Size={res['size_mb']}MB, Time={res['time_min']}min")
    return res

def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = _resolve_num_classes(args.dataset)
    
    output_dir = ensure_dir(args.output_dir)
    csv_path = output_dir / "ablation_summary.csv"
    
    loaders = _create_dataloaders(args.dataset, args.config, None, args.batch_size, args.num_workers, device.type == "cuda")
    
    # Define scenarios to run
    all_scenarios = {
        "Full_Pipeline": (True, True, True),
        "No_Pruning":   (False, True, True),
        "No_Distill":   (True, False, True),
        "No_Quant":     (True, True, False),
    }
    
    if args.scenario == "all":
        scenarios_to_run = [(k, *v) for k, v in all_scenarios.items()]
    else:
        scenarios_to_run = [(args.scenario, *all_scenarios[args.scenario])]
    
    # Load previous results if they exist
    all_results = []
    if csv_path.exists() and args.scenario != "all":
        with open(csv_path, "r") as f:
            reader = csv.DictReader(f)
            all_results = list(reader)
    
    for name, p, d, q in scenarios_to_run:
        try:
            res = run_scenario(name, p, d, q, args, loaders, device, num_classes)
            # If scenario already in results, update it, else append
            updated = False
            for i, existing in enumerate(all_results):
                if existing["scenario"] == name:
                    all_results[i] = res
                    updated = True
                    break
            if not updated:
                all_results.append(res)
            
            # Write/Update CSV after each scenario
            with open(csv_path, "w", newline="") as f:
                if all_results:
                    writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
                    writer.writeheader()
                    writer.writerows(all_results)
        except Exception as e:
            print(f"Failed scenario {name}: {e}")
            import traceback
            traceback.print_exc()

    print(f"\nAblation studies finished. Summary in {csv_path}")

if __name__ == "__main__":
    main()
