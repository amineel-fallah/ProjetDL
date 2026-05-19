import pandas as pd
import matplotlib.pyplot as plt
import os

# Paths
baseline_csv = "results/baseline_results.csv"
advanced_csv = "results/advanced/advanced_results.csv"
output_plot = "results/advanced/advanced_compression_plot.png"

# Load data
df_baseline = pd.read_csv(baseline_csv)
df_advanced = pd.read_csv(advanced_csv)

# Filter for the relevant baseline (teacher)
teacher_run_name = df_advanced.iloc[0]["teacher_run_name"]
baseline = df_baseline[df_baseline["run_name"] == teacher_run_name].iloc[0]

# Advanced data
advanced = df_advanced.iloc[0]

# Prepare points for the plot
# Format: (label, size_mb, accuracy_pct, color, marker)
points = [
    ("Baseline (ResNet-18)", baseline["checkpoint_size_mb"], baseline["test_acc"] * 100, "blue", "o"),
    ("Student (MobileNetV2)", advanced["student_checkpoint_size_mb"], advanced["distill_test_acc"] * 100, "green", "s"),
    ("Final (Quantized Int8)", advanced["quant_checkpoint_size_mb"], advanced["quant_eval_acc"] * 100, "red", "D")
]

# Create plot
plt.figure(figsize=(12, 7))
plt.grid(True, linestyle='--', alpha=0.6)

# Plot points and annotate
for label, size, acc, color, marker in points:
    plt.scatter(size, acc, color=color, s=150, label=label, marker=marker, edgecolor='black', zorder=5)
    plt.annotate(
        f"{label}\n({size:.2f} MB, {acc:.1f}%)",
        (size, acc),
        xytext=(10, 5) if size > 5 else (10, -15),
        textcoords='offset points',
        fontsize=10,
        fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8, ec=color)
    )

# Draw arrows to show the sequence
# 1. Baseline -> Student
plt.annotate("", 
             xy=(advanced["student_checkpoint_size_mb"], advanced["distill_test_acc"] * 100), 
             xytext=(baseline["checkpoint_size_mb"], baseline["test_acc"] * 100),
             arrowprops=dict(arrowstyle="->", color="black", lw=1.5, ls="--", connectionstyle="arc3,rad=0.1"))

# 2. Student -> Quantized
plt.annotate("", 
             xy=(advanced["quant_checkpoint_size_mb"], advanced["quant_eval_acc"] * 100), 
             xytext=(advanced["student_checkpoint_size_mb"], advanced["distill_test_acc"] * 100),
             arrowprops=dict(arrowstyle="->", color="black", lw=1.5, ls="--", connectionstyle="arc3,rad=0.1"))

# Decorations
plt.title("Le Voyage de la Compression : De la Baseline au Modèle Ultime (CIFAR-10)", fontsize=14, fontweight='bold', pad=20)
plt.xlabel("Taille du Modèle (MB)", fontsize=12)
plt.ylabel("Précision (Accuracy %)", fontsize=12)
plt.legend(loc='upper left', frameon=True, shadow=True)

# Set limits for better visibility
plt.xlim(-2, 50)
plt.ylim(min([p[2] for p in points]) - 10, 90)

# Add compression ratio text
compression_ratio = baseline["checkpoint_size_mb"] / advanced["quant_checkpoint_size_mb"]
plt.text(25, 50, f"Ratio de Compression Total : {compression_ratio:.1f}x", 
         fontsize=12, fontweight='bold', color='darkred',
         bbox=dict(facecolor='yellow', alpha=0.3, boxstyle='round'))

# Save
plt.tight_layout()
plt.savefig(output_plot, dpi=300)
print(f"Graphique généré avec succès : {output_plot}")
