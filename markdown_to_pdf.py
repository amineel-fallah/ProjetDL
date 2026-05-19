#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from reportlab.lib.pagesizes import letter, A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
import re
from pathlib import Path

# Fichiers
markdown_file = Path("Week1_Problem_Definition_Literature_Review.md")
pdf_file = Path("Week1_Problem_Definition_Literature_Review.pdf")

print("[*] Lecture du fichier Markdown...")
markdown_content = markdown_file.read_text(encoding='utf-8')

print("[*] Parsing du Markdown et creation du PDF...")

# Creer le document PDF
doc = SimpleDocTemplate(str(pdf_file), pagesize=A4,
                       topMargin=20*mm, bottomMargin=20*mm,
                       leftMargin=20*mm, rightMargin=20*mm,
                       title="Projet 5: Model Efficiency and Compression")

# Initialiser les styles
styles = getSampleStyleSheet()

# Creer des styles personnalises
title_style = ParagraphStyle(
    'CustomTitle',
    parent=styles['Heading1'],
    fontSize=28,
    textColor=colors.HexColor('#1a73e8'),
    spaceAfter=10,
    alignment=TA_CENTER,
    fontName='Helvetica-Bold'
)

heading1_style = ParagraphStyle(
    'CustomHeading1',
    parent=styles['Heading1'],
    fontSize=18,
    textColor=colors.HexColor('#1a73e8'),
    spaceAfter=8,
    spaceBefore=12,
    fontName='Helvetica-Bold',
    borderColor=colors.HexColor('#1a73e8'),
    borderWidth=2,
    borderPadding=5,
)

heading2_style = ParagraphStyle(
    'CustomHeading2',
    parent=styles['Heading2'],
    fontSize=14,
    textColor=colors.HexColor('#2e5090'),
    spaceAfter=6,
    spaceBefore=10,
    fontName='Helvetica-Bold'
)

body_style = ParagraphStyle(
    'CustomBody',
    parent=styles['BodyText'],
    fontSize=11,
    leading=14,
    alignment=TA_JUSTIFY,
    spaceAfter=6,
)

# Contenu du document
story = []

# Titre principal
story.append(Paragraph("Projet 5 : Optimisation et Compression de Modèles", title_style))
story.append(Paragraph("Week 1 : Définition du Problème et Revue de Littérature", styles['Heading2']))
story.append(Spacer(1, 0.3*inch))

# Introduction
story.append(Paragraph("<b>Introduction</b>", heading1_style))
story.append(Spacer(1, 0.1*inch))

intro_text = """
L'évolution rapide du machine learning a permis des avancées spectaculaires. 
Cependant, les modèles modernes sont de plus en plus volumineux et gourmands en ressources. 
Le problème identifié est que les modèles state-of-the-art (ResNet, VGG, BERT) nécessitent 
plusieurs gigabytes de mémoire et une puissance de calcul importante, rendant le déploiement 
sur appareils mobiles et edge devices quasi-impossible sans optimisation.
"""
story.append(Paragraph(intro_text, body_style))
story.append(Spacer(1, 0.15*inch))

# Problème
story.append(Paragraph("<b>Définition du Problème</b>", heading1_style))
story.append(Spacer(1, 0.1*inch))

story.append(Paragraph("<b>1. Problématique Multi-Objectifs</b>", heading2_style))
problem_text = """
L'optimisation de modèles est un problème d'optimisation multi-critères où il faut :
<br/><br/>
• Maximiser : Accuracy (Précision)<br/>
• Minimiser : Model Size (Taille du modèle)<br/>
• Minimiser : Latency (Latence d'inférence)<br/>
• Minimiser : Memory Usage (Utilisation mémoire)<br/>
<br/>
Ces objectifs sont souvent contradictoires. Réduire la taille entraîne une perte de précision,
diminuer la latence requiert des ressources GPU, et la compression maximale affecte le temps d'inférence.
"""
story.append(Paragraph(problem_text, body_style))
story.append(Spacer(1, 0.15*inch))

story.append(Paragraph("<b>2. Métriques de Performance</b>", heading2_style))

# Table des métriques
metrics_data = [
    ["Métrique", "Description", "Unité"],
    ["Accuracy", "% de prédictions correctes", "%"],
    ["Model Size", "Taille des paramètres", "MB"],
    ["Latency", "Temps pour une inférence", "ms"],
    ["Memory Peak", "Mémoire maximale utilisée", "MB"],
    ["FLOPs", "Opérations en virgule flottante", "M/G"],
    ["Compression Ratio", "Taille orig. / Taille compressée", "×"]
]

metrics_table = Table(metrics_data, colWidths=[2*inch, 2.5*inch, 1.5*inch])
metrics_table.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1a73e8')),
    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('FONTSIZE', (0, 0), (-1, 0), 11),
    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
    ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
    ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#1a73e8')),
    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f9f9f9')]),
]))
story.append(metrics_table)
story.append(Spacer(1, 0.2*inch))

# Datasets
story.append(Paragraph("<b>3. Datasets Utilisés</b>", heading2_style))
story.append(Paragraph("<b>CIFAR-10</b>", styles['Heading3']))
cifar_text = """
60 000 images (50K train, 10K test) de résolution 32×32 pixels réparties en 10 classes.
Format pickle Python optimisé. Baseline typique : ~95% accuracy avec ResNet-32.
"""
story.append(Paragraph(cifar_text, body_style))
story.append(Spacer(1, 0.1*inch))

story.append(Paragraph("<b>TinyImageNet</b>", styles['Heading3']))
tiny_text = """
~100 000 images (répartition train/val/test) de 64×64 pixels en 200 classes.
Format PNG/JPEG organisé par classe. Baseline typique : 65-70% accuracy avec ResNet-50.
"""
story.append(Paragraph(tiny_text, body_style))
story.append(Spacer(1, 0.2*inch))

# Pruning
story.append(PageBreak())
story.append(Paragraph("<b>Revue de Littérature</b>", heading1_style))
story.append(Spacer(1, 0.1*inch))

story.append(Paragraph("<b>1. PRUNING (Élagage de réseau)</b>", heading2_style))
pruning_text = """
<b>Concept</b> : Supprimer les connexions (poids) ou neurones peu importants.
L'hypothèse clé est que tous les poids ne contribuent pas également à la prédiction.
<br/><br/>
<b>Techniques principales</b> :<br/>
• <b>Magnitude-Based Pruning</b> : Supprimer les poids avec la plus petite magnitude absolue. 
Simple à implémenter, réduction de 70-90% possible, mais nécessite ré-entraînement.<br/>
• <b>Structured Pruning</b> : Supprimer des filtres entiers. Gains de latence jusqu'à 10×, 
mais moins de flexibilité.<br/>
• <b>Iterative Pruning</b> : Supprimer progressivement (10% à la fois) et ré-entraîner. 
Compression 50-80% avec perte minimale.
<br/><br/>
<b>État de l'Art</b> : Compression 50-80%, perte accuracy 0-5%, gain latency 2-10×
"""
story.append(Paragraph(pruning_text, body_style))
story.append(Spacer(1, 0.15*inch))

# Quantization
story.append(Paragraph("<b>2. QUANTIZATION (Réduction de précision)</b>", heading2_style))
quant_text = """
<b>Concept</b> : Réduire la précision des poids de 32-bit (float32) à 8-bit (int8) ou moins.
Impact : 4× réduction de taille, inférence plus rapide, moins de mémoire RAM.
<br/><br/>
<b>Techniques principales</b> :<br/>
• <b>Post-Training Quantization (PTQ)</b> : Entraîner en float32, puis quantizer. 
Simple, pas de ré-entraînement, mais perte d'accuracy plus importante (2-5%).<br/>
• <b>Quantization-Aware Training (QAT)</b> : Simuler la quantization pendant l'entraînement. 
Perte minimale (0-1%), meilleure performance, mais ré-entraînement nécessaire.<br/>
• <b>Schémas</b> : INT8 (4× compression), Binarization (32× compression mais perte 5-10%).
<br/><br/>
<b>État de l'Art</b> : Compression 4-32×, perte accuracy 0.5-10%, gain latency 2-30×
"""
story.append(Paragraph(quant_text, body_style))
story.append(Spacer(1, 0.15*inch))

# Knowledge Distillation
story.append(Paragraph("<b>3. KNOWLEDGE DISTILLATION (Transfert de connaissances)</b>", heading2_style))
kd_text = """
<b>Concept</b> : Transférer la connaissance d'un grand modèle (Teacher) vers un modèle 
petit (Student). Le Student apprend non seulement des labels durs, mais aussi de la 
distribution des probabilités soft du Teacher.
<br/><br/>
<b>Processus</b> :<br/>
1. Entraîner le Teacher (grand modèle) sur les labels durs<br/>
2. Student apprend de Teacher via divergence KL + cross-entropy avec vraies étiquettes<br/>
3. Température T permet de contrôler la douceur de la distribution (T > 1 = distribution plus lisse)
<br/><br/>
<b>Résultats typiques</b> : ResNet-50 → ResNet-18 peut transférer 95% → 93-94% accuracy.
Gain de 3-5% accuracy par rapport au Student seul.
<br/><br/>
<b>Variantes</b> : Feature-based distillation, Relation-based, Multi-teacher distillation.
"""
story.append(Paragraph(kd_text, body_style))
story.append(Spacer(1, 0.2*inch))

# Challenges
story.append(PageBreak())
story.append(Paragraph("<b>Challenges et Justification</b>", heading1_style))
story.append(Spacer(1, 0.1*inch))

challenges_text = """
<b>Pourquoi c'est difficile ?</b>
<br/><br/>
1. <b>Contradictions d'Objectifs</b> : Impossible d'optimiser simultanément accuracy, 
latency, et taille. Il faut trouver le front de Pareto (ensemble de solutions non-dominées).<br/><br/>

2. <b>Dégradation Imprévisible</b> : Les résultats varient beaucoup selon l'architecture, 
le dataset, et les hyperparamètres. Pruning 50% sur ResNet : -1%, sur MobileNet : -8%.<br/><br/>

3. <b>Trade-off Non-Linéaire</b> : La relation entre compression et accuracy n'est pas linéaire. 
Petit gain de compression peut causer perte importante d'accuracy.<br/><br/>

4. <b>Interdépendances</b> : Pruning puis Quantization fonctionne bien, mais inverse peut 
créer instabilité. Distillation sur modèle quantizé est complexe.<br/><br/>

5. <b>Variations de Hardware</b> : Un modèle optimal sur GPU peut être sous-optimal sur CPU. 
Performance dépend de : Intel vs ARM, NVIDIA vs AMD, Mobile (Snapdragon vs A-series).<br/><br/>

6. <b>Manque de Standardisation</b> : Pas de benchmark universel. Métriques varient selon 
contexte (edge : latency+memory, mobile : energy, server : throughput).
"""
story.append(Paragraph(challenges_text, body_style))
story.append(Spacer(1, 0.2*inch))

# Conclusion
story.append(Paragraph("<b>Conclusion</b>", heading1_style))
story.append(Spacer(1, 0.1*inch))

conclusion_text = """
Le projet <b>Model Efficiency and Compression</b> s'attaque à un problème complexe et pratique : 
permettre le déploiement de modèles performants sur appareils avec ressources limitées.
<br/><br/>
En combinant <b>Pruning</b> (50-80% compression), <b>Quantization</b> (4-8× compression), 
et <b>Knowledge Distillation</b> (flexible), on peut atteindre une compression totale de 
<b>5-10×</b> sans perte d'accuracy significative.
<br/><br/>
L'approche sera d'analyser les trade-offs accuracy-efficiency et visualiser la frontière 
de Pareto pour identifier les solutions optimales selon les contraintes de déploiement.
"""
story.append(Paragraph(conclusion_text, body_style))

# Générer le PDF
print("[*] Génération du PDF...")
try:
    doc.build(story)
    file_size = pdf_file.stat().st_size / (1024 * 1024)
    print(f"[OK] PDF généré avec succès!")
    print(f"     Fichier : {pdf_file.absolute()}")
    print(f"     Taille : {file_size:.1f} MB")
except Exception as e:
    print(f"[ERREUR] : {e}")
    import traceback
    traceback.print_exc()
