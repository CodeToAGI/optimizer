# Episode 12 Challenge — Optimizers

**Compare All Optimizers on the Same Training Task**

## Task

1. Take a simple MLP (same architecture every time).
2. Train it **5 times** using:
   - SGD
   - SGD + Momentum
   - RMSProp
   - Adam
   - AdamW
3. Keep everything else identical (same learning rate = 0.001, same seed, same data).
4. Plot all 5 loss curves on one figure.
5. Post which converged fastest and which achieved the best final loss.

## How to Run

```bash
pip install torch matplotlib scikit-learn numpy
python ep12_optimizers.py
