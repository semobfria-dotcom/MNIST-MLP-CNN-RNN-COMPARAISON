# MLP vs CNN vs RNN on MNIST — Structural Intelligence Survey

Source code accompanying the final survey report *"Structural Intelligence Survey:
Structural Evolution and Performance Comparison of MLP, CNN and RNN"*
(Advanced Artificial Intelligence course, HITSZ, 2026).

## Overview

This repository trains and compares three classic neural network architectures
on the MNIST handwritten digit classification task:

- **MLP** (Multi-Layer Perceptron) — flattened pixel input, 2 hidden layers
- **CNN** (Convolutional Neural Network) — 2 conv blocks + max pooling
- **RNN** (LSTM) — treats each image as a sequence of 28 rows (28 timesteps)

## Files

- `download_data.py` — downloads the MNIST dataset into `data/mnist.npz`
- `train_compare.py` — main training/evaluation script
- `results.json` — raw metrics (accuracy, loss curves, params, training time)
- `fig_val_accuracy.png` — validation accuracy vs epoch, all 3 models
- `fig_train_loss.png` — training loss vs epoch, all 3 models
- `fig_comparison_bars.png` — summary bar chart (accuracy / params / time)

## How to run

```bash
pip install torch numpy matplotlib
python download_data.py
python train_compare.py
```

## Results (8 epochs, CPU)

| Model | Parameters | Training time | Test accuracy |
|---|---|---|---|
| MLP | 235,146 | 14.3 s | 97.85% |
| CNN | 206,922 | 146.1 s | 98.93% |
| RNN (LSTM) | 82,186 | 81.2 s | 97.67% |

## Author

Mouctar BAH (Student ID: 25SF52008) — Master's student, School of Information Science and Technology, Harbin Institute of Technology, Shenzhen.
