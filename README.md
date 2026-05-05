# Micrograd — Building an Autograd Engine from Scratch

A from-scratch implementation of a scalar-valued automatic differentiation engine and multi-layer perceptron, following [Andrej Karpathy's](https://github.com/karpathy) *Neural Networks: Zero to Hero* lecture series.

---

## What This Is

Modern deep learning libraries like PyTorch and JAX are, at their core, autograd engines — they automatically compute gradients of a computation graph to enable training via backpropagation. This project implements that same engine from scratch using only Python, operating on scalar values to make every step of the math explicit and followable.

The result is a working neural network trained via gradient descent, built entirely from first principles.

---

## Contents

| File | Description |
|---|---|
| `micrograd.ipynb` | Full implementation with documented explanations |

### Notebook Sections

1. **The `Value` Class** — scalar autograd engine with operator overloading, chain rule closures, and topological-sort-based backpropagation
2. **Computation Graph Visualization** — Graphviz-based rendering of the full forward/backward graph
3. **Single Neuron Demo** — forward and backward pass using both composite and atomic `tanh`, showing identical gradients either way
4. **PyTorch Verification** — gradient sanity check against PyTorch's autograd
5. **Neural Network Classes** — `Neuron`, `Layer`, and `MLP` built on top of the engine
6. **Binary Classifier Training** — full gradient descent loop on a toy dataset

---

## Key Concepts Covered

- **Backpropagation** — recursive application of the chain rule through a directed acyclic computation graph
- **Gradient accumulation** — why `+=` is required when a variable appears in multiple paths (Multivariate Chain Rule)
- **Topological sort** — enforcing correct ordering of `_backward` calls via DFS
- **Neuron model** — weighted inputs, bias, and activation function
- **Activation functions** — `tanh` (composite vs. atomic) and the role of non-linearity
- **Training loop** — forward pass → zero gradients → backward pass → parameter update
- **Scalars vs. tensors** — why production libraries swap scalar `Value` nodes for n-dimensional tensors without changing the underlying math

---

## Usage

```bash
git clone https://github.com/vedhjaishankar/micrograd-from-scratch
cd micrograd-from-scratch
pip install numpy matplotlib graphviz torch
jupyter notebook micrograd.ipynb
```

---

## A Note on Process

Lecture notes were taken manually during the course and subsequently reformatted for clarity using Claude. All conceptual content, code, and understanding is my own.

---

## Acknowledgements

This implementation is based on Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd) and his lecture *"The spelled-out intro to neural networks and backpropagation"* from the [Neural Networks: Zero to Hero](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) series. The visualization utility (`draw_dot`) is sourced directly from his implementation.
