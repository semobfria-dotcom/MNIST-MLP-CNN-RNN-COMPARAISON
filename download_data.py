"""
Downloads the MNIST dataset (as .npz) into the data/ folder.
Run this once before train_compare.py.
"""
import os
import urllib.request

os.makedirs("data", exist_ok=True)
url = "https://raw.githubusercontent.com/SebLague/Mnist-data-numpy-format/master/mnist.npz"
dest = "data/mnist.npz"

if os.path.exists(dest):
    print(f"{dest} already exists, skipping download.")
else:
    print(f"Downloading MNIST data from {url} ...")
    urllib.request.urlretrieve(url, dest)
    print(f"Saved to {dest}")
