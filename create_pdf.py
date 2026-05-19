#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from weasyprint import HTML, CSS
from pathlib import Path

html_file = Path("Week1_Problem_Definition_Literature_Review.html")
pdf_file = Path("Week1_Problem_Definition_Literature_Review.pdf")

print("[*] Conversion HTML -> PDF avec WeasyPrint...")

try:
    # Convertir HTML en PDF
    HTML(string=html_file.read_text(encoding='utf-8')).write_pdf(
        pdf_file,
        optimize_size=['shapes', 'colors']
    )
    print(f"[OK] PDF genere avec succes : {pdf_file}")
    print(f"[OK] Fichier : {pdf_file.absolute()}")
    print(f"[OK] Taille : {pdf_file.stat().st_size / 1024:.1f} KB")
    
except Exception as e:
    print(f"[ERREUR] : {e}")
    import traceback
    traceback.print_exc()
