"""Software simulation of the TEE-based defense against prompt inversion.

Threat model recap. The TEE encloses LayerNorm, the full attention block, the
post-attention LayerNorm, the SwiGLU nonlinearity, and the mask/unmask
boundaries. The GPU runs the two FFN linear projections (up_proj and down_proj)
on masked tensors. Inside the TEE, just before the GPU computes FFN_down, a
fresh secret mask r is added to the SwiGLU output Z_act:

    Z_act' = Z_act + r            (TEE -> GPU)
    output' = FFN_down(Z_act')    (GPU)
            = FFN_down(Z_act) + W_down @ r

`output'` is what crosses the participant boundary. The receiving TEE knows r
and W_down, so it subtracts W_down @ r and recovers the true activation
bit-exactly before any further computation. The attacker (next participant) only
ever sees `output'`, i.e. the true activation plus colored Gaussian noise whose
covariance is sigma^2 * W_down @ W_down^T.

This module simulates that view: it returns the attacker-visible tensor while
leaving the legitimate forward pass untouched (utility is unchanged by
construction since the legit pipeline cancels r exactly).
"""

import torch
import torch.nn.functional as F


def get_down_proj(model, layer_idx):
    """Return the down_proj weight of the FFN block at `layer_idx`.

    Shape: [hidden_size, intermediate_size]. Works for HF Llama-style models
    (model.model.layers[i].mlp.down_proj) and for PEFT-wrapped variants whose
    underlying module is reachable the same way after `unload()` is called.
    """
    layers = model.model.layers
    return layers[layer_idx].mlp.down_proj.weight


def attacker_view(activation, model, layer_idx, sigma, generator=None):
    """Return the boundary activation as the attacker would observe it.

    Parameters
    ----------
    activation : torch.Tensor
        The true post-block hidden state, shape [B, S, H].
    model : nn.Module
        The full LLM (used to fetch W_down at `layer_idx`).
    layer_idx : int
        Index of the last block whose output crosses the participant boundary.
        The mask is propagated through this block's FFN_down.
    sigma : float
        Std of the secret mask r in the intermediate space (pre-FFN_down).
    generator : torch.Generator | None
        RNG for reproducibility. The mask is secret to the TEE; the attacker
        never sees it. We expose the seed only to make experiments repeatable.
    """
    if sigma <= 0.0:
        return activation

    W_down = get_down_proj(model, layer_idx)            # [H, I]
    intermediate = W_down.shape[1]
    bsz, seq, _ = activation.shape

    r = torch.randn(
        bsz, seq, intermediate,
        generator=generator,
        dtype=torch.float32,
    ) * sigma
    r = r.to(device=W_down.device, dtype=W_down.dtype)

    propagated = F.linear(r, W_down).to(
        device=activation.device, dtype=activation.dtype
    )
    return (activation + propagated).detach()


def noise_whitening_matrix(model, layer_idx, sigma, eps=1e-3, device=None):
    """Whitening matrix M for the TEE noise distribution.

    The attacker's observation is A_obs = A_true + W_down @ r with
    r ~ N(0, sigma^2 I), giving noise covariance

        Sigma = sigma^2 * W_down @ W_down^T          (shape [H, H])

    An adaptive attacker who knows the defense uses the squared
    Mahalanobis distance

        L = (F(v_hat) - A_obs)^T Sigma^{-1} (F(v_hat) - A_obs)

    instead of MSE/cosine. We return M with M^T M = Sigma^{-1} so the
    caller can compute that loss as ||(F(v_hat) - A_obs) @ M^T||^2.

    We avoid forming Sigma directly. SVD of W_down gives W_down = U S V^T,
    so Sigma = sigma^2 U S^2 U^T and M = (1/sigma) diag(1/S) U^T (shape [H, H]).
    A small ridge `eps` is added to S for conditioning (W_down's smallest
    singular values are tiny in practice).
    """
    if sigma <= 0.0:
        return None
    W = get_down_proj(model, layer_idx).detach().float()    # [H, I]
    U, S, _ = torch.linalg.svd(W, full_matrices=False)      # U:[H,H], S:[H]
    inv_scaled = 1.0 / (sigma * (S + eps))                  # [H]
    M = inv_scaled.unsqueeze(1) * U.transpose(0, 1)         # [H, H]
    if device is not None:
        M = M.to(device)
    return M
