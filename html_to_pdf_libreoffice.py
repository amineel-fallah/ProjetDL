#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import subprocess
from pathlib import Path

html_file = Path("Week1_Problem_Definition_Literature_Review.html")
pdf_file = Path("Week1_Problem_Definition_Literature_Review.pdf")

print("[*] Utilisation de LibreOffice pour convertir HTML en PDF...")

# Supprimer l'ancien PDF s'il existe
if pdf_file.exists():
    pdf_file.unlink()

try:
    # Essayer avec LibreOffice
    result = subprocess.run([
        'soffice',
        '--headless',
        '--convert-to', 'pdf',
        '--outdir', str(Path.cwd()),
        str(html_file)
    ], capture_output=True, text=True, timeout=60)
    
    if result.returncode == 0:
        print(f"[OK] PDF généré avec LibreOffice!")
        if pdf_file.exists():
            size_kb = pdf_file.stat().st_size / 1024
            print(f"     Fichier : {pdf_file.absolute()}")
            print(f"     Taille : {size_kb:.1f} KB")
        else:
            print("[!] Attention : Fichier PDF non trouvé après conversion")
    else:
        print(f"[ERREUR] LibreOffice : {result.stderr}")
        
except FileNotFoundError:
    print("[!] LibreOffice (soffice) non trouvé sur le système")
    print("    Alternatives :")
    print("    1. Installer LibreOffice")
    print("    2. Ouvrir le fichier HTML dans un navigateur et imprimer en PDF")
    print("    3. Utiliser un convertisseur en ligne")
    
except subprocess.TimeoutExpired:
    print("[ERREUR] Timeout avec LibreOffice")

except Exception as e:
    print(f"[ERREUR] : {e}")
    import traceback
    traceback.print_exc()

# Si PDF existe, afficher résumé
if pdf_file.exists():
    print("\n" + "="*60)
    print("SUCCES !")
    print("="*60)
    size_mb = pdf_file.stat().st_size / (1024*1024)
    print(f"\n✓ PDF généré avec succès!")
    print(f"  Chemin : {pdf_file.absolute()}")
    print(f"  Taille : {size_mb*1024:.1f} KB")
else:
    print("\n[!] PDF non généré - voir alternatives ci-dessus")
