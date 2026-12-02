# Explicit-feature attribution

Training saves a 16-midpoint Integrated Gradients diagnostic. Its numerical
completeness is not reliable for the explicit branch's input LayerNorm and it
must not be treated as the verified attribution evidence used in the paper.

`scripts/recompute_ccro_attributions.py` reads the fixed trained checkpoints and
checks predictions, then applies adaptive Gauss-Legendre quadrature at orders
64, 128, 256, or 512. The acceptance bound is
`max(0.0001, 0.01 * abs(target_logit_difference))`. It writes separate verified
outputs under `runs/revision/exploratory_verified_attributions/`, preserving the
original fold files. This step requires the original checkpoints and a CUDA GPU.
Numerical completeness does not establish semantic faithfulness or human utility.
