# gradlite: autograd from scratch

A reverse-mode automatic differentiation engine and small neural network library
written in NumPy. It trains MLPs and CNNs, and its training runs match PyTorch.

## Results

Scikit-learn's 8x8 digits (1,797 images), 25% stratified test split, 15 epochs,
mean and standard deviation over 5 seeds:

| Model | Test accuracy |
|---|---|
| MLP, 128 hidden units, dropout | 96.8% ± 0.5 |
| CNN, 2 conv blocks with batch norm | 98.6% ± 0.4 |

Digits is a small, easy dataset. These numbers show that the library trains
correctly; they are not a benchmark claim. Per-seed results are in `results/`.

## How correctness is checked

- **Finite differences.** Every differentiable op is compared with central
  differences in float64, including broadcasting, repeated indices and strided,
  padded convolutions. One test feeds the checker a wrong gradient to confirm it fails.
- **PyTorch parity.** A conv, batch norm, pooling and linear network starts from the
  same weights in both libraries and trains for 20 steps. Losses agree to a relative
  tolerance of 1e-8 at every step, for SGD with momentum and for AdamW.

## Design notes

- **Topological order.** A node's gradient is propagated only once all its consumers
  have contributed. The traversal is iterative, so a 5,000-op chain does not hit
  Python's recursion limit.
- **Broadcasting.** Gradients are summed over whichever axes NumPy expanded.
- **Combined log-softmax.** Computing it as one op keeps the loss finite for logits
  of ±10,000, where a separate softmax and log would give `log(0)`.
- **Released graphs.** Calling `backward()` twice on one graph raises an error
  instead of silently producing wrong gradients.

## Run it

```
pip install -e ".[dev]"
pytest
python experiments/digits.py --model cnn --jobs 4
```

## Limitations

CPU only, first-order gradients only, and no in-place operations. Convolution is
vectorised NumPy and far slower than a tuned kernel.
