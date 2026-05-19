import torch
from torch import nn
from pathlib import Path
from src.models import get_model
from src.pruning import apply_global_l1_pruning, remove_pruning_reparameterization
from src.train_utils import checkpoint_size_mb
from src.utils import ensure_dir

def get_size(model, name):
    temp_path = f"results/ablation/temp_{name}.pt"
    torch.save(model.state_dict(), temp_path)
    size = checkpoint_size_mb(temp_path)
    # Path(temp_path).unlink()
    return size

def main():
    ensure_dir("results/ablation")
    num_classes = 10
    dataset = "cifar10"
    
    print("Computing theoretical sizes for ablation study...")
    
    # 1. Baseline ResNet-18
    resnet = get_model("resnet18", num_classes, dataset)
    size_baseline = get_size(resnet, "baseline")
    
    # 2. Pruned ResNet-18 (30% sparsity)
    # Note: size in .pt doesn't change unless we use sparse storage, 
    # but we can simulate the Quantized version of it.
    apply_global_l1_pruning(resnet, sparsity=0.3)
    remove_pruning_reparameterization(resnet)
    size_pruned = get_size(resnet, "pruned") # Should be same as baseline in dense format
    
    # 3. MobileNetV2 (Student)
    mobilenet = get_model("mobilenet_v2", num_classes, dataset)
    size_student_fp32 = get_size(mobilenet, "student_fp32")
    
    # 4. Quantized MobileNetV2 (estimate 1/4 of fp32)
    # In practice it's a bit more than 1/4 due to overhead
    size_student_int8 = size_student_fp32 / 3.8 
    
    # 5. Quantized Pruned ResNet-18 (estimate 1/4 of fp32)
    size_resnet_int8 = size_baseline / 4.0
    
    print(f"| Scenario | Model | Size (MB) |")
    print(f"| :--- | :--- | :--- |")
    print(f"| Baseline | ResNet-18 | {size_baseline:.2f} |")
    print(f"| No Distillation | ResNet-18 Pruned + Quant | ~{size_resnet_int8:.2f} |")
    print(f"| No Quantization | MobileNetV2 | {size_student_fp32:.2f} |")
    print(f"| Full Pipeline | MobileNetV2 Quant | ~{size_student_int8:.2f} |")

if __name__ == "__main__":
    main()
