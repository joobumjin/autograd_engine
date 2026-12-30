# AutoGrad Engine

This project rebuilds PyTorch's approach to automating the computation of gradients through the computation graph.

Moreover, I build outwards to further rebuild layers, sequentials, and optimizers all out of AutoGrad components.

My AutoGrad is built primarily with NumPy and manually computes + tracks gradients through `Diffable` layers processing `Tensor` arrays.

This project was initially built as an adaptation of Tensorflow's GradientTape (as well as Keras). Some small artifacts (like model compiling), are still leftover from that version. To this end, gradient computation functions were handled at the layer level rather than by backward operation objects until recently. Some small inconsistencies with the backward operation objects might still persist because of this migration.

To get things started, you'll need at least the following packages
- `numpy`
- `matplotlib`
- `keras` (for data)
- `wandb`
- `torch` (for testing)

Check things out by running `python main.py`! 

If you want an even deeper look, set `Tensor.debug_print = True` in `main.py`!

## Codebase

### `autograd/`

The key code is packaged inside `autograd/`, with most Tensor logic being stored within `autograd/core.py`

### `tests/`

A small assortment of local tests built with PyTest

### `utils/`

Some small util scripts including memory tracking and wandb login

### `cheatsheet.md`

This document dives into the math and logic that underpins the entire project. 

## Differentiation

There aren't many optimizations done to make the differentiation really snappy. To that end, NumPy also doesn't support GPU acceleration, and so big models can definitely get bogged down.

Jacobian composition is vectorized for efficiency. For some, more complicated gradients (e.g. Softmax), Einsum is used in place of a batch-level loop. 

Importantly, I only implement Linear layers (and not other weighted modules like conv2D). This allows me to really simplify the gradient calculation and composition (reducing a matmul with a 4D diagonal derivative matrix @ the upstream jacobian to a elementwise product with a 2D derivative matrix @ the upstream jacobian).

## Future Work

This project is already pretty expansive, effectively rebuilding an entire MLP from scratch. However, I think there are a couple points for further build out which could be pretty fun. 

For one, to really start getting close to PyTorch or Tensorflow performance, I could build out C++ and CUDA backends to take advantage of the GPU. Or, we could also play with a fully Python approach and implement Triton kernels for a twist!

I could then start playing with things like kernel fusion to reduce backwards calls.

It could also be really interesting to play with torch compile

