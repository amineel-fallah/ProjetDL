#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import markdown2
from pathlib import Path

# Chemin des fichiers
markdown_file = Path("Week1_Problem_Definition_Literature_Review.md")
html_file = Path("Week1_Problem_Definition_Literature_Review.html")
pdf_file = Path("Week1_Problem_Definition_Literature_Review.pdf")

print("[*] Conversion Markdown -> HTML...")

# Lire le fichier Markdown
with open(markdown_file, 'r', encoding='utf-8') as f:
    markdown_content = f.read()

# Convertir en HTML avec extras
html_content = markdown2.markdown(
    markdown_content,
    extras=['fenced-code-blocks', 'tables', 'toc']
)

# Créer un HTML complet avec CSS
full_html = f"""
<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Projet 5 : Optimisation et Compression de Modèles</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: #333;
            background: #f5f5f5;
        }}
        
        .container {{
            max-width: 900px;
            margin: 0 auto;
            padding: 40px 20px;
            background: white;
            box-shadow: 0 0 20px rgba(0,0,0,0.1);
        }}
        
        h1 {{
            color: #1a73e8;
            border-bottom: 3px solid #1a73e8;
            padding-bottom: 10px;
            margin-top: 30px;
            margin-bottom: 20px;
            font-size: 2.5em;
        }}
        
        h2 {{
            color: #1a73e8;
            margin-top: 25px;
            margin-bottom: 15px;
            font-size: 1.8em;
            border-left: 4px solid #1a73e8;
            padding-left: 10px;
        }}
        
        h3 {{
            color: #2e5090;
            margin-top: 20px;
            margin-bottom: 10px;
            font-size: 1.3em;
        }}
        
        h4, h5, h6 {{
            color: #404040;
            margin-top: 15px;
            margin-bottom: 8px;
        }}
        
        p {{
            margin-bottom: 15px;
            text-align: justify;
        }}
        
        a {{
            color: #1a73e8;
            text-decoration: none;
        }}
        
        a:hover {{
            text-decoration: underline;
        }}
        
        ul, ol {{
            margin-left: 30px;
            margin-bottom: 15px;
        }}
        
        li {{
            margin-bottom: 8px;
        }}
        
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
            font-size: 0.95em;
        }}
        
        th {{
            background-color: #1a73e8;
            color: white;
            padding: 12px;
            text-align: left;
            border: 1px solid #1a73e8;
            font-weight: bold;
        }}
        
        td {{
            padding: 10px 12px;
            border: 1px solid #ddd;
        }}
        
        tr:nth-child(even) {{
            background-color: #f9f9f9;
        }}
        
        tr:hover {{
            background-color: #f0f0f0;
        }}
        
        code {{
            background-color: #f4f4f4;
            padding: 2px 6px;
            border-radius: 3px;
            font-family: 'Courier New', monospace;
            color: #d63384;
        }}
        
        pre {{
            background-color: #f4f4f4;
            padding: 15px;
            border-radius: 5px;
            overflow-x: auto;
            margin: 15px 0;
            border-left: 4px solid #1a73e8;
        }}
        
        pre code {{
            background-color: transparent;
            color: #333;
            padding: 0;
        }}
        
        blockquote {{
            border-left: 4px solid #1a73e8;
            padding-left: 20px;
            margin: 20px 0;
            color: #555;
            font-style: italic;
        }}
        
        hr {{
            border: none;
            border-top: 2px solid #1a73e8;
            margin: 30px 0;
        }}
        
        .highlight {{
            background-color: #fff3cd;
            padding: 2px 4px;
        }}
        
        @media print {{
            body {{
                background: white;
            }}
            .container {{
                box-shadow: none;
                max-width: 100%;
            }}
            h1 {{
                page-break-before: always;
            }}
        }}
    </style>
</head>
<body>
    <div class="container">
        {html_content}
    </div>
</body>
</html>
"""

# Sauvegarder le HTML
with open(html_file, 'w', encoding='utf-8') as f:
    f.write(full_html)

print(f"[OK] HTML genere : {html_file}")

# Convertir HTML en PDF avec pdfkit
try:
    import pdfkit
    from pathlib import Path
    import subprocess
    
    # Chercher wkhtmltopdf
    wkhtmltopdf_path = None
    
    # Chemins courants pour wkhtmltopdf sur Windows
    possible_paths = [
        r"C:\Program Files\wkhtmltopdf\bin\wkhtmltopdf.exe",
        r"C:\Program Files (x86)\wkhtmltopdf\bin\wkhtmltopdf.exe",
        r"C:\Users\msi\AppData\Local\Packages\PythonSoftwareFoundation.Python.3.10_qbz5n2kfra8p0\LocalCache\local-packages\Python310\Scripts\wkhtmltopdf.exe"
    ]
    
    for path in possible_paths:
        if Path(path).exists():
            wkhtmltopdf_path = path
            break
    
    if wkhtmltopdf_path:
        print(f"[*] Conversion HTML -> PDF avec wkhtmltopdf...")
        options = {
            'page-size': 'A4',
            'margin-top': '0.75in',
            'margin-right': '0.75in',
            'margin-bottom': '0.75in',
            'margin-left': '0.75in',
            'encoding': "UTF-8",
            'no-outline': None,
            'enable-local-file-access': None,
        }
        
        try:
            pdfkit.from_file(str(html_file), str(pdf_file), options=options, 
                           configuration=pdfkit.configuration(wkhtmltopdf=wkhtmltopdf_path))
            print(f"[OK] PDF genere : {pdf_file}")
        except Exception as e:
            print(f"[ERREUR] wkhtmltopdf : {e}")
            print("[*] Tentative avec le chemin par defaut...")
            pdfkit.from_file(str(html_file), str(pdf_file), options=options)
            print(f"[OK] PDF genere : {pdf_file}")
    else:
        print("[!] wkhtmltopdf non trouve. Installation requise:")
        print("    - Windows: Installer depuis https://wkhtmltopdf.org/")
        print("    - Linux: sudo apt-get install wkhtmltopdf")
        print("    - macOS: brew install --cask wkhtmltopdf")
        
except Exception as e:
    print(f"[ERREUR] Conversion PDF : {e}")
    print(f"[!] Le fichier HTML est disponible : {html_file}")
    print("[*] Vous pouvez le convertir manuellement en PDF avec votre navigateur")

print("\n[✓] Conversion terminee !")
print(f"    - Markdown : {markdown_file}")
print(f"    - HTML : {html_file}")
print(f"    - PDF : {pdf_file} (si disponible)")
