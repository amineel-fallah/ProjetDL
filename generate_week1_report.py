#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY

pdf_file = "Week1_Report.pdf"

# Créer le document PDF
doc = SimpleDocTemplate(pdf_file, pagesize=A4,
                       topMargin=15*mm, bottomMargin=15*mm,
                       leftMargin=15*mm, rightMargin=15*mm)

# Styles
styles = getSampleStyleSheet()

title_style = ParagraphStyle(
    'Title',
    parent=styles['Heading1'],
    fontSize=22,
    textColor=colors.HexColor('#1a73e8'),
    spaceAfter=6,
    alignment=TA_CENTER,
    fontName='Helvetica-Bold'
)

subtitle_style = ParagraphStyle(
    'Subtitle',
    parent=styles['Heading2'],
    fontSize=11,
    textColor=colors.HexColor('#333333'),
    spaceAfter=12,
    alignment=TA_CENTER,
    fontName='Helvetica'
)

heading_style = ParagraphStyle(
    'Heading',
    parent=styles['Heading2'],
    fontSize=13,
    textColor=colors.HexColor('#1a73e8'),
    spaceAfter=6,
    spaceBefore=8,
    fontName='Helvetica-Bold'
)

body_style = ParagraphStyle(
    'Body',
    parent=styles['BodyText'],
    fontSize=10,
    leading=12,
    alignment=TA_JUSTIFY,
    spaceAfter=6,
)

small_style = ParagraphStyle(
    'Small',
    parent=styles['BodyText'],
    fontSize=9,
    leading=11,
    alignment=TA_JUSTIFY,
    spaceAfter=4,
)

# Contenu
story = []

# ==================== PAGE 1 ====================

# Titre
story.append(Paragraph("Projet 5 : Optimisation et Compression de Modeles", title_style))
story.append(Paragraph("Semaine 1 : Probleme et Revue de Litterature", subtitle_style))
story.append(Spacer(1, 0.1*inch))

# Problem Definition
story.append(Paragraph("1. DEFINITION DU PROBLEME", heading_style))

problem_text = """
<b>Contexte :</b> Les modeles de deep learning modernes (ResNet, VGG, BERT) sont tres gourmands 
en ressources. Un ResNet-152 compte 230 millions de parametres et necessite 11 GB de memoire. 
Le deploiement sur appareils mobiles et edge devices (IoT, drones) est quasi-impossible sans optimisation.
"""
story.append(Paragraph(problem_text, body_style))

story.append(Paragraph("<b>Objectifs multiples et contradictoires :</b>", body_style))
objectives = """
• Maximiser la precision (Accuracy)<br/>
• Minimiser la taille du modele (Model Size)<br/>
• Minimiser la latence d'inference (Latency)<br/>
• Minimiser l'utilisation memoire (Memory Usage)<br/>
<br/>
<b>Challenge :</b> Ces objectifs sont contradictoires. Reduire la taille diminue la precision. 
Reduire la latence demande plus de ressources GPU. Il faut trouver un equilibre optimal.
"""
story.append(Paragraph(objectives, small_style))

# Métriques
story.append(Paragraph("<b>Metriques cles :</b>", body_style))
metrics_text = """
Accuracy (%), Model Size (MB), Latency (ms), Memory Peak (MB), FLOPs (M/G), Compression Ratio (x)
"""
story.append(Paragraph(metrics_text, small_style))
story.append(Spacer(1, 0.08*inch))

# Datasets
story.append(Paragraph("2. DATASETS", heading_style))

datasets_text = """
<b>CIFAR-10 :</b> 60 000 images (50K train, 10K test), resolution 32x32, 10 classes. 
Baseline (~95% accuracy avec ResNet-32).<br/><br/>

<b>TinyImageNet :</b> 100 000 images, resolution 64x64, 200 classes. 
Baseline (~65-70% accuracy avec ResNet-50).
"""
story.append(Paragraph(datasets_text, small_style))
story.append(Spacer(1, 0.1*inch))

# Literature Review Intro
story.append(Paragraph("3. REVUE DE LITTERATURE", heading_style))
story.append(Spacer(1, 0.05*inch))

# Pruning
story.append(Paragraph("<b>A. PRUNING (Elagage)</b>", body_style))

pruning_text = """
<b>Principe :</b> Supprimer les connexions (poids) peu importantes.<br/><br/>

<b>Techniques :</b><br/>
1. <b>Magnitude-Based Pruning</b> - Supprimer les poids < seuil. Compression 70-90%, perte accuracy 0-5%.<br/>
2. <b>Structured Pruning</b> - Supprimer filtres entiers. Gain latency 5-10x, compression 30-70%.<br/>
3. <b>Iterative Pruning</b> - Supprimer progressivement (10% a chaque iteration) puis reentrainer. 
Compression 50-80% avec perte minimale.<br/><br/>

<b>References :</b> Han et al. (2015), Li et al. (2016), Frankle & Carbin (2019 - Lottery Ticket Hypothesis)
"""
story.append(Paragraph(pruning_text, small_style))
story.append(Spacer(1, 0.08*inch))

# Quantization
story.append(Paragraph("<b>B. QUANTIZATION (Reduction de precision)</b>", body_style))

quant_text = """
<b>Principe :</b> Reduire la precision des poids de 32-bit (float32) a 8-bit (int8).<br/><br/>

<b>Impact :</b> 4x reduction de taille, inference plus rapide, moins de memoire.<br/><br/>

<b>Techniques :</b><br/>
1. <b>Post-Training Quantization (PTQ)</b> - Entrainer en float32, quantizer apres. 
Perte accuracy 2-5%, rapide mais moins precis.<br/>
2. <b>Quantization-Aware Training (QAT)</b> - Simuler quantization pendant entrainement. 
Perte accuracy 0-1%, meilleure qualite mais reentrainement necessaire.<br/>
3. <b>Schemes :</b> INT8 (4x compression), Binarization (32x compression, perte 5-10%).<br/><br/>

<b>Reference :</b> Jacob et al. (2018)
"""
story.append(Paragraph(quant_text, small_style))

# ==================== PAGE 2 ====================
story.append(PageBreak())

# Knowledge Distillation
story.append(Paragraph("<b>C. KNOWLEDGE DISTILLATION (Transfert de connaissances)</b>", body_style))

kd_text = """
<b>Principe :</b> Transmettre la connaissance d'un grand modele (Teacher) vers un petit modele (Student).<br/><br/>

<b>Processus :</b><br/>
1. Entrainer le Teacher sur les labels durs (one-hot)<br/>
2. Student apprend de deux sources :<br/>
   - Labels durs (cross-entropy classique)<br/>
   - Distribution "soft" du Teacher (divergence KL avec temperature T)<br/>
3. Temperature T controle la douceur : T > 1 = distribution plus lisse = plus d'information<br/><br/>

<b>Resultats :</b> ResNet-50 Teacher vers ResNet-18 Student : 
95% accuracy Teacher -> 93-94% Student (gain +3-4% vs Student seul).<br/><br/>

<b>Variantes :</b> Feature-based distillation, Relation-based, Multi-teacher.<br/><br/>

<b>References :</b> Hinton et al. (2015), Zagoruyko & Komodakis (2016)
"""
story.append(Paragraph(kd_text, small_style))
story.append(Spacer(1, 0.08*inch))

# Combinaison des techniques
story.append(Paragraph("4. COMBINAISON DES TECHNIQUES", heading_style))

combo_text = """
Les trois techniques peuvent etre combinées pour maximiser la compression :<br/><br/>

<b>Approche sequentielle :</b><br/>
1. Pruning du Teacher -> reduction 50%<br/>
2. Knowledge Distillation (Pruned-Teacher -> Student)<br/>
3. Quantization INT8 du Student -> compression 4x<br/><br/>

<b>Resultat combine :</b> Compression totale 7.5-10x avec seulement 1-2% perte d'accuracy.<br/><br/>

<b>Exemple sur CIFAR-10 :</b><br/>
Baseline (ResNet-50) : 95% accuracy, 90 MB, 50ms latence<br/>
Final (ResNet-18-Distilled-Quantized) : 93.5% accuracy, 12 MB, 15ms latence<br/>
=> Compression 7.5x, Latence divisee par 3.3x, Perte 1.5%
"""
story.append(Paragraph(combo_text, small_style))
story.append(Spacer(1, 0.08*inch))

# Challenges
story.append(Paragraph("5. CHALLENGES ET JUSTIFICATION", heading_style))

challenges_text = """
<b>Pourquoi est-ce difficile ?</b><br/><br/>

1. <b>Multi-objectifs contradictoires</b> - Accuracy vs Latency vs Memory. Necessite trouver la frontiere de Pareto 
(ensemble de solutions non-dominees).<br/><br/>

2. <b>Degradation impredictible</b> - Resultats varies selon architecture et dataset. 
Pruning 50% : -1% accuracy sur ResNet, -8% sur MobileNet.<br/><br/>

3. <b>Trade-off non-lineaire</b> - Petit gain de compression peut causer grosse perte d'accuracy. 
Pas de relation lineaire.<br/><br/>

4. <b>Interdependances</b> - Pruning puis Quantization = OK. Quantization puis Pruning = instabilite. 
Distillation sur modele quantize = complexe.<br/><br/>

5. <b>Variations hardware</b> - Modele optimal sur GPU peut etre sous-optimal sur CPU. 
Performances differentes : Intel vs ARM, NVIDIA vs AMD, Mobile (Snapdragon vs A-series).<br/><br/>

6. <b>Manque de standardisation</b> - Pas de benchmark universel. Metriques varient selon contexte : 
edge (latency+memory), mobile (energy), server (throughput).
"""
story.append(Paragraph(challenges_text, small_style))
story.append(Spacer(1, 0.08*inch))

# ==================== PAGE 3 ====================
story.append(PageBreak())

# Frontière de Pareto
story.append(Paragraph("6. FRONTIERE DE PARETO", heading_style))

pareto_text = """
<b>Definition :</b> L'ensemble des solutions ou impossible d'ameliorer un objectif sans degrader un autre.<br/><br/>

<b>Exemple :</b><br/>
- Solution A : 95% accuracy, 100 MB (baseline) - sur frontier<br/>
- Solution B : 92% accuracy, 30 MB - sur frontier<br/>
- Solution C : 85% accuracy, 10 MB - sur frontier<br/>
- Solution Dominee : 90% accuracy, 80 MB - EVITER (pire que A et B)<br/><br/>

<b>Objectif du projet :</b> Identifier et visualiser cette frontier pour le dataset donne. 
Les solutions "optimales" seront celles sur la frontier, pas celles dominees.
"""
story.append(Paragraph(pareto_text, small_style))
story.append(Spacer(1, 0.1*inch))

# Conclusion
story.append(Paragraph("7. CONCLUSION", heading_style))

conclusion_text = """
Le projet vise a optimiser les modeles de deep learning en equilibrant precision, latence et taille. 
Les trois techniques principales (Pruning, Quantization, Knowledge Distillation) peuvent etre combinées 
pour atteindre une compression de 5-10x avec perte d'accuracy minimale (1-2%).<br/><br/>

<b>Approche :</b><br/>
1. Entrainer modele baseline sur CIFAR-10 et TinyImageNet<br/>
2. Appliquer Pruning, Quantization, Distillation<br/>
3. Mesurer trade-offs accuracy vs efficiency<br/>
4. Visualiser et analyser la frontiere de Pareto<br/>
5. Identifier solutions optimales selon contraintes de deploiement<br/><br/>

<b>Objectifs :</b> Compression 5-10x, Latence reduite 5-15x, Modeles deployables sur mobile (< 50 MB).
"""
story.append(Paragraph(conclusion_text, small_style))

# Footer
story.append(Spacer(1, 0.15*inch))
story.append(Paragraph("Auteur : Etudiant | Deep Learning Project 5 | Avril 2026", 
                      ParagraphStyle('Footer', parent=styles['Normal'], fontSize=8, 
                                   textColor=colors.grey, alignment=TA_CENTER)))

# Générer le PDF
print("[*] Generation du PDF de 3 pages...")
try:
    doc.build(story)
    import os
    size_kb = os.path.getsize(pdf_file) / 1024
    print(f"[OK] PDF genere avec succes!")
    print(f"     Fichier : {pdf_file}")
    print(f"     Taille : {size_kb:.1f} KB")
    print(f"     Pages : 3")
except Exception as e:
    print(f"[ERREUR] : {e}")
    import traceback
    traceback.print_exc()
