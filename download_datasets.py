import os
import sys
import torch
import torchvision.transforms as transforms
from torchvision.datasets import CIFAR10
import urllib.request
import zipfile

# Forcer l'encodage UTF-8
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Créer le dossier data s'il n'existe pas
data_dir = "./data"
if not os.path.exists(data_dir):
    os.makedirs(data_dir)
    print("[OK] Dossier 'data' cree")

print("\n" + "="*60)
print("TELECHARGEMENT DES DATASETS")
print("="*60 + "\n")

# 1. Télécharger CIFAR-10
print("[1/2] Telechargement de CIFAR-10...")
print("-" * 40)
try:
    cifar_train = CIFAR10(root=data_dir, train=True, download=True)
    cifar_test = CIFAR10(root=data_dir, train=False, download=True)
    print("[OK] CIFAR-10 telecharge avec succes!")
    print(f"  - Ensemble d'entraînement: {len(cifar_train)} images")
    print(f"  - Ensemble de test: {len(cifar_test)} images")
except Exception as e:
    print(f"[ERREUR] Probleme lors du telechargement de CIFAR-10: {e}")

# 2. Télécharger TinyImageNet
print("\n[2/2] Telechargement de TinyImageNet...")
print("-" * 40)

tiny_imagenet_url = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
tiny_imagenet_zip = os.path.join(data_dir, "tiny-imagenet-200.zip")
tiny_imagenet_extracted = os.path.join(data_dir, "tiny-imagenet-200")

try:
    if not os.path.exists(tiny_imagenet_extracted):
        print("Telechargement en cours (cela peut prendre quelques minutes)...")
        urllib.request.urlretrieve(tiny_imagenet_url, tiny_imagenet_zip)
        print("[OK] Fichier telecharge")
        
        print("Extraction en cours...")
        with zipfile.ZipFile(tiny_imagenet_zip, 'r') as zip_ref:
            zip_ref.extractall(data_dir)
        print("[OK] Fichier extrait")
        
        # Supprimer le fichier zip pour économiser l'espace
        os.remove(tiny_imagenet_zip)
        print("[OK] Fichier ZIP supprime")
        print("[OK] TinyImageNet telecharge avec succes!")
    else:
        print("[OK] TinyImageNet déjà présent")
except Exception as e:
    print(f"[ERREUR] Probleme lors du telechargement de TinyImageNet: {e}")
    print("Alternative: Vous pouvez le télécharger manuellement depuis:")
    print("https://www.kaggle.com/c/tiny-imagenet")

print("\n" + "="*60)
print("RESUME")
print("="*60)
print(f"Les datasets sont stockes dans: {os.path.abspath(data_dir)}")
print(f"\nStructure des dossiers creee:")
print("data/")
print("├── cifar-10-batches-py/")
print("└── tiny-imagenet-200/")
print("="*60 + "\n")
