#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from fpdf import FPDF
from pathlib import Path

# Fichiers
markdown_file = Path("Week1_Problem_Definition_Literature_Review.md")
pdf_file = Path("Week1_Problem_Definition_Literature_Review_v2.pdf")

print("[*] Lecture du fichier Markdown...")
markdown_content = markdown_file.read_text(encoding='utf-8')

print("[*] Parsing et création du PDF avec FPDF2...")

# Créer le PDF
pdf = FPDF(orientation='P', unit='mm', format='A4')
pdf.add_page()

# Ajouter une police UTF-8
pdf.add_font('Arial', '', fname='C:/Windows/Fonts/arial.ttf', uni=True)
pdf.set_font('Arial', '', 11)

# Titre
pdf.set_font('Arial', 'B', 20)
pdf.set_text_color(26, 115, 232)  # Bleu #1a73e8
pdf.multi_cell(0, 10, "Projet 5 : Optimisation et Compression de Modèles", align='C')

pdf.set_font('Arial', 'B', 14)
pdf.multi_cell(0, 8, "Week 1 : Définition du Problème et Revue de Littérature", align='C')
pdf.ln(5)

# Introduction
pdf.set_text_color(0, 0, 0)
pdf.set_font('Arial', 'B', 12)
pdf.cell(0, 8, "Introduction", ln=True)
pdf.set_font('Arial', '', 11)

intro = """L'évolution rapide du machine learning a permis des avancées spectaculaires. 
Cependant, les modèles modernes sont de plus en plus volumineux et gourmands en ressources. 
Les modèles state-of-the-art (ResNet, VGG, BERT) nécessitent plusieurs gigabytes de mémoire 
et une puissance de calcul importante, rendant le déploiement sur appareils mobiles 
quasi-impossible sans optimisation."""

pdf.multi_cell(0, 5, intro)
pdf.ln(3)

# Problem Definition
pdf.set_font('Arial', 'B', 12)
pdf.cell(0, 8, "Définition du Problème", ln=True)
pdf.set_font('Arial', '', 11)

problem = """L'optimisation de modèles est un problème d'optimisation multi-critères :

• Maximiser : Accuracy (Précision)
• Minimiser : Model Size (Taille)
• Minimiser : Latency (Latence)  
• Minimiser : Memory Usage (Mémoire)

Ces objectifs sont souvent contradictoires. Réduire la taille diminue la précision, 
réduire la latence requiert des ressources GPU."""

pdf.multi_cell(0, 5, problem)
pdf.ln(3)

# Pruning
pdf.set_font('Arial', 'B', 12)
pdf.cell(0, 8, "1. PRUNING (Élagage de réseau)", ln=True)
pdf.set_font('Arial', '', 10)

pruning = """Concept : Supprimer les connexions (poids) peu importants. 

Techniques :
• Magnitude-Based Pruning : Supprimer poids petits. Compression 70-90%, perte 0-5%
• Structured Pruning : Supprimer filtres entiers. Gain latency 5-10×
• Iterative Pruning : Supprimer progressivement. Compression 50-80%

Papiers clés :
- Han et al. (2015) : "Learning both weights and connections"
- Li et al. (2016) : "Pruning Filters for Efficient ConvNets"
- Frankle & Carbin (2019) : "The Lottery Ticket Hypothesis" """

pdf.multi_cell(0, 4, pruning)
pdf.ln(3)

# Quantization
pdf.set_font('Arial', 'B', 12)
pdf.cell(0, 8, "2. QUANTIZATION (Réduction de précision)", ln=True)
pdf.set_font('Arial', '', 10)

quant = """Concept : Réduire la précision 32-bit (float32) à 8-bit (int8).

Impact : 4× réduction taille, inférence plus rapide, moins de mémoire.

Techniques :
• Post-Training Quantization (PTQ) : Entraîner en float32, puis quantizer. 
  Perte accuracy 2-5%, mais simple.
• Quantization-Aware Training (QAT) : Simuler quantization pendant entraînement.
  Perte accuracy 0-1%, mais ré-entraînement nécessaire.

INT8 : 4× compression
Binarization : 32× compression (perte 5-10%)

Papier clé : Jacob et al. (2018)"""

pdf.multi_cell(0, 4, quant)
pdf.ln(3)

# Knowledge Distillation
pdf.set_font('Arial', 'B', 12)
pdf.cell(0, 8, "3. KNOWLEDGE DISTILLATION (Transfert de connaissances)", ln=True)
pdf.set_font('Arial', '', 10)

kd = """Concept : Transférer connaissances d'un grand modèle (Teacher) 
vers petit modèle (Student).

Processus :
1. Entraîner Teacher sur labels durs
2. Student apprend de Teacher via divergence KL + cross-entropy
3. Température T contrôle la douceur de distribution

Résultats : ResNet-50 → ResNet-18 peut transférer 95% → 93-94% accuracy.
Gain : 3-5% accuracy vs Student seul.

Variantes :
- Feature-based distillation  
- Relation-based distillation
- Multi-teacher distillation

Papiers clés :
- Hinton et al. (2015) : "Distilling the Knowledge"
- Zagoruyko & Komodakis (2016) : "Attention Transfer" """

pdf.multi_cell(0, 4, kd)
pdf.ln(3)

# Challenges
pdf.add_page()
pdf.set_font('Arial', 'B', 12)
pdf.cell(0, 8, "Challenges et Justification", ln=True)
pdf.set_font('Arial', '', 10)

challenges = """Pourquoi c'est difficile ?

1. Contradictions d'Objectifs : Impossible d'optimiser simultanément accuracy, 
latency, et taille. Besoin de trouver le front de Pareto.

2. Dégradation Imprévisible : Résultats varient selon architecture et dataset.
Pruning 50% sur ResNet : -1%, sur MobileNet : -8%.

3. Trade-off Non-Linéaire : Petit gain de compression peut causer grosse perte 
d'accuracy.

4. Interdépendances : Pruning → Quantization OK, inverse crée instabilité.

5. Variations Hardware : Modèle optimal sur GPU peut être sous-optimal sur CPU.
Performances différentes : Intel vs ARM, NVIDIA vs AMD.

6. Manque Standardisation : Pas de benchmark universel. Métriques varient : 
edge (latency+memory), mobile (energy), server (throughput).

Solution : Analyser trade-offs et visualiser front de Pareto."""

pdf.multi_cell(0, 4, challenges)
pdf.ln(3)

# Datasets
pdf.set_font('Arial', 'B', 12)
pdf.cell(0, 8, "Datasets", ln=True)
pdf.set_font('Arial', '', 10)

datasets = """CIFAR-10 :
- 60,000 images (50K train, 10K test)
- Résolution : 32x32 pixels
- Classes : 10
- Baseline : ~95% avec ResNet-32

TinyImageNet :
- ~100,000 images
- Résolution : 64x64 pixels  
- Classes : 200
- Baseline : 65-70% avec ResNet-50"""

pdf.multi_cell(0, 4, datasets)
pdf.ln(3)

# Conclusion
pdf.set_font('Arial', 'B', 12)
pdf.cell(0, 8, "Conclusion", ln=True)
pdf.set_font('Arial', '', 10)

conclusion = """Le projet Model Efficiency and Compression s'attaque à un problème complexe : 
permettre le déploiement de modèles performants sur appareils avec ressources limitées.

En combinant Pruning (50-80%), Quantization (4-8×), et Knowledge Distillation (flexible), 
on peut atteindre compression totale de 5-10× sans perte d'accuracy significative.

Approche :
1. Entraîner modèle baseline
2. Appliquer Pruning, Quantization, Distillation
3. Analyser trade-offs accuracy-efficiency  
4. Visualiser frontière de Pareto
5. Identifier solutions optimales selon contraintes

Objectif : Compression 5-10×, latency réduite 5-15×, modèles déployables sur mobile."""

pdf.multi_cell(0, 4, conclusion)

# Footer
pdf.ln(5)
pdf.set_font('Arial', 'I', 9)
pdf.cell(0, 4, "Auteur : Etudiant - Deep Learning Project 5", align='C')
pdf.cell(0, 4, "Date : Avril 2026", align='C', ln=True)

# Sauvegarder
print(f"[*] Sauvegarde du PDF...")
pdf.output(str(pdf_file))

file_size = pdf_file.stat().st_size / 1024
print(f"[OK] PDF généré avec succès!")
print(f"     Fichier : {pdf_file.absolute()}")
print(f"     Taille : {file_size:.1f} KB")
