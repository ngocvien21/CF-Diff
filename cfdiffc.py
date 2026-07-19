"""
CF-Diff-C: Collaborative Filtering via Diffusion with an Informative Content Prior (ICP).

Built on top of the original CF-Diff source (models/gaussian_diffusion.py, models/CAM_AE.py).
This module adds:
  * A parametrized CAM-AE (reduced hidden dim for CPU feasibility).
  * ICP forward diffusion: diffuse toward a content-informed mean prior mu_c instead of N(0, I)
    (paper Eq. 6-7), implemented exactly as standard diffusion in the shifted space x~ = x - mu_c.
  * Optional auxiliary content loss L_content.
  * A content-proxy feature builder (transparent, train-only, reproducible).

The baseline (CF-Diff) is recovered by passing mu = None everywhere.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------------------
#  Parametrized CAM-AE (attention-aided autoencoder, first + second hop)
# --------------------------------------------------------------------------------------
def timestep_embedding(timesteps, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, dtype=torch.float32) / half).to(timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class CAM_AE(nn.Module):
    """Attention-aided AE. dim_inters is the hidden bottleneck (=650 in the paper; reduced here)."""
    def __init__(self, d_model, num_heads, num_layers, in_dims, emb_size,
                 dim_inters=650, norm=False, dropout=0.5):
        super().__init__()
        self.in_dims = in_dims
        self.time_emb_dim = emb_size
        self.norm = norm
        self.num_layers = num_layers
        self.dim_inters = dim_inters
        self.d_model = d_model

        self.emb_layer = nn.Linear(emb_size, emb_size)
        self.forward_layers = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(num_layers)])
        self.first_hop_embedding = nn.Linear(1, d_model)
        self.first_hop_decoding = nn.Linear(d_model, 1)
        self.second_hop_embedding = nn.Linear(1, d_model)

        self.drop = nn.Dropout(dropout)
        self.drop1 = nn.Dropout(0.8)
        self.drop2 = nn.Dropout(dropout)

        self.encoder = nn.Linear(in_dims, dim_inters)
        self.decoder = nn.Linear(dim_inters + emb_size, in_dims)

        self.self_attentions = nn.ModuleList([
            nn.MultiheadAttention(d_model, num_heads, dropout=0.5, batch_first=True)
            for _ in range(num_layers)
        ])

    def forward(self, x, x_sec_hop, timesteps):
        x = self.encoder(x)
        h_sec_hop = self.encoder(x_sec_hop)

        emb = self.emb_layer(timestep_embedding(timesteps, self.time_emb_dim).to(x.device))
        if self.norm:
            x = F.normalize(x)
        x = self.drop(x)
        h = torch.cat([x, emb], dim=-1).unsqueeze(-1)
        h = self.first_hop_embedding(h)
        h_sec_hop = torch.cat([h_sec_hop, emb], dim=-1).unsqueeze(-1)
        h_sec_hop = self.second_hop_embedding(h_sec_hop)

        for i in range(self.num_layers):
            attention, _ = self.self_attentions[i](h_sec_hop, h, h)
            attention = self.drop1(attention)
            h = h + attention
            h = self.drop2(h)
            h = self.forward_layers[i](h)
            if i != self.num_layers - 1:
                h = torch.tanh(h)

        h = self.first_hop_decoding(h)
        h = torch.squeeze(h, -1)
        h = torch.tanh(h)
        h = self.decoder(h)
        return h


# --------------------------------------------------------------------------------------
#  Gaussian diffusion with optional Informative Content Prior (ICP)
# --------------------------------------------------------------------------------------
def betas_from_linear_variance(steps, variance, max_beta=0.999):
    alpha_bar = 1 - variance
    betas = [1 - alpha_bar[0]]
    for i in range(1, steps):
        betas.append(min(1 - alpha_bar[i] / alpha_bar[i - 1], max_beta))
    return np.array(betas)


def mean_flat(t):
    return t.mean(dim=list(range(1, len(t.shape))))


class ICPDiffusion(nn.Module):
    """
    START_X-parametrized Gaussian diffusion.
    If mu (content prior) is provided to q_sample / p_sample, the process diffuses toward
    N(mu, I) instead of N(0, I) -- the Informative Content Prior (paper Eq. 6-7).
    Implemented as standard diffusion on x~ = x - mu.
    """
    def __init__(self, noise_scale, noise_min, noise_max, steps, device, beta_fixed=True):
        super().__init__()
        self.noise_scale = noise_scale
        self.steps = steps
        self.device = device
        start, end = noise_scale * noise_min, noise_scale * noise_max
        betas = betas_from_linear_variance(steps, np.linspace(start, end, steps, dtype=np.float64))
        betas = torch.tensor(betas, dtype=torch.float64)
        if beta_fixed:
            betas[0] = 0.00001
        self.betas = betas.to(device)
        alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(alphas, 0).to(device)
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0], device=device), self.alphas_cumprod[:-1]])
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_log_variance_clipped = torch.log(
            torch.cat([self.posterior_variance[1:2], self.posterior_variance[1:]]))
        self.posterior_mean_coef1 = self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_mean_coef2 = (1.0 - self.alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - self.alphas_cumprod)
        # importance sampling history
        self.history_num_per_term = 10
        self.Lt_history = torch.zeros(steps, 10, dtype=torch.float64).to(device)
        self.Lt_count = torch.zeros(steps, dtype=int).to(device)

    def _ext(self, arr, t, shape):
        res = arr.to(t.device)[t].float()
        while len(res.shape) < len(shape):
            res = res[..., None]
        return res.expand(shape)

    def q_sample(self, x_start, t, noise, mu=None):
        # standard part on x~ = x_start - mu, then add mu back  ->  Eq.7
        x0 = x_start if mu is None else (x_start - mu)
        xt = self._ext(self.sqrt_alphas_cumprod, t, x0.shape) * x0 \
             + self._ext(self.sqrt_one_minus_alphas_cumprod, t, x0.shape) * noise
        if mu is not None:
            xt = xt + mu
        return xt

    def sample_timesteps(self, batch_size, device, method='importance', uniform_prob=0.001):
        if method == 'importance' and (self.Lt_count == self.history_num_per_term).all():
            Lt_sqrt = torch.sqrt(torch.mean(self.Lt_history ** 2, axis=-1))
            pt_all = Lt_sqrt / torch.sum(Lt_sqrt)
            pt_all = pt_all * (1 - uniform_prob) + uniform_prob / len(pt_all)
            t = torch.multinomial(pt_all, num_samples=batch_size, replacement=True)
            pt = pt_all.gather(0, t) * len(pt_all)
            return t, pt
        t = torch.randint(0, self.steps, (batch_size,), device=device).long()
        return t, torch.ones_like(t).float()

    def training_losses(self, model, x_start, x_sec_hop, mu=None, reweight=True, lam=0.0,
                        content_target=None, cold_mask=None):
        bs, device = x_start.size(0), x_start.device
        ts, pt = self.sample_timesteps(bs, device, 'importance')
        noise = torch.randn_like(x_start)
        x_t = self.q_sample(x_start, ts, noise, mu=mu)
        model_output = model(x_t, x_sec_hop, ts)          # predicts x0 (START_X)
        mse = mean_flat((x_start - model_output) ** 2)
        # reweight (SNR) as in CF-Diff
        weight = self.SNR(ts - 1) - self.SNR(ts)
        weight = torch.where(ts == 0, torch.ones_like(weight), weight)
        loss = weight * mse
        # update importance-sampling history
        for tt, ll in zip(ts, loss):
            if self.Lt_count[tt] == self.history_num_per_term:
                self.Lt_history[tt, :-1] = self.Lt_history[tt, 1:].clone()
                self.Lt_history[tt, -1] = ll.detach()
            else:
                self.Lt_history[tt, self.Lt_count[tt]] = ll.detach()
                self.Lt_count[tt] += 1
        loss = loss / pt
        terms = {"loss": loss, "mse": mse.mean().detach()}
        # Auxiliary content loss L_content (paper Eq.8): on the COLD-item group only, push the
        # model's predicted score toward the content-similarity target, so the model learns to
        # rank cold items by content. Restricted to cold items => warm/overall ranking untouched.
        if lam > 0.0 and content_target is not None and cold_mask is not None:
            m = cold_mask.float().unsqueeze(0)                # (1, n_item) over cold items
            pred = torch.sigmoid(model_output)
            l_content = ((pred - content_target) ** 2 * m).sum(1) / (m.sum() + 1e-8)
            terms["loss"] = terms["loss"] + lam * l_content
            terms["l_content"] = l_content.mean().detach()
        return terms

    def SNR(self, t):
        ac = self.alphas_cumprod.to(t.device)
        t = t.clamp(min=0)
        return ac[t] / (1 - ac[t])

    def q_posterior_mean(self, x0, xt, t):
        return self._ext(self.posterior_mean_coef1, t, xt.shape) * x0 \
             + self._ext(self.posterior_mean_coef2, t, xt.shape) * xt

    @torch.no_grad()
    def p_sample(self, model, x_start, x_sec_hop, steps, mu=None, sampling_noise=False):
        # reverse process in shifted space; scores returned are predicted x0 (interaction space)
        if steps == 0:
            x_t = x_start  # start from observed interactions
        else:
            t = torch.tensor([steps - 1] * x_start.shape[0], device=x_start.device)
            # deterministic init for reproducible eval; this injects the content prior mu into
            # the starting state (for cold users x_start~=0 so x_T ~= (1-sqrt(gamma))*mu).
            noise = torch.randn_like(x_start) if sampling_noise else torch.zeros_like(x_start)
            x_t = self.q_sample(x_start, t, noise, mu=mu)
        indices = list(range(self.steps))[::-1]
        pred_x0 = x_t
        for i in indices:
            t = torch.tensor([i] * x_t.shape[0], device=x_t.device)
            model_output = model(x_t, x_sec_hop, t)       # predicted x0 (interaction space)
            pred_x0 = model_output
            # posterior in shifted space
            x0s = model_output if mu is None else (model_output - mu)
            xts = x_t if mu is None else (x_t - mu)
            mean = self.q_posterior_mean(x0s, xts, t)
            if mu is not None:
                mean = mean + mu
            if sampling_noise and i > 0:
                lv = self._ext(self.posterior_log_variance_clipped, t, x_t.shape)
                x_t = mean + torch.exp(0.5 * lv) * torch.randn_like(x_t)
            else:
                x_t = mean
        return pred_x0


# --------------------------------------------------------------------------------------
#  Content-proxy features + Informative Content Prior mu_c
# --------------------------------------------------------------------------------------
def build_content_features(train_matrix, dim=64, n_pseudo_genres=18, seed=1):
    """
    Transparent, reproducible content proxy (train-only; no test leakage).

    Real ML-1M genre/title metadata could not be aligned to the pre-processed item indices
    (the public split does not expose the item->movieId mapping and ratings.dat is unavailable
    in this environment). As a stand-in we derive item content vectors c_i from the latent
    structure of the TRAINING user-item matrix via truncated SVD, then form an 18-dim
    "pseudo-genre" multi-hot (mirroring the 18 ML-1M genres) by soft-clustering item factors.
    c_i = [ pseudo_genre_multi_hot(18) ; L2-normalized latent factors ]  (paper Eq.3 analog)

    Returns:
        C     : (n_item, feat_dim) float32, L2-normalized content vectors
    """
    rng = np.random.RandomState(seed)
    R = train_matrix.astype(np.float32)                 # (n_user, n_item) sparse csr
    n_user, n_item = R.shape
    # item latent factors via truncated SVD of the *column-normalized* item-user matrix.
    # Column (per-item) L2 normalization gives every item -- including cold items with few
    # interactions -- a unit-norm representation, so cold items are not washed out by popular
    # ones. This yields an interaction-neighborhood embedding usable even for cold items.
    from scipy.sparse.linalg import svds
    col_norm = np.sqrt(np.asarray(R.multiply(R).sum(0)).ravel()) + 1e-8
    Rn = R.multiply(1.0 / col_norm[None, :]).tocsc()     # each item column unit L2 norm
    k = min(dim, min(R.shape) - 2)
    u, s, vt = svds(Rn.astype(np.float64), k=k)
    item_factors = (vt.T * s).astype(np.float32)         # (n_item, k)
    # pseudo-genre multi-hot: assign each item to top pseudo-genres via KMeans-like centroids
    # (deterministic: project factors onto n_pseudo_genres random directions, threshold)
    dirs = rng.randn(item_factors.shape[1], n_pseudo_genres).astype(np.float32)
    proj = item_factors @ dirs                           # (n_item, 18)
    # multi-hot: top-3 genres per item
    genre = np.zeros_like(proj)
    top = np.argsort(-proj, axis=1)[:, :3]
    for i in range(n_item):
        genre[i, top[i]] = 1.0
    # normalize latent factors
    fac = item_factors / (np.linalg.norm(item_factors, axis=1, keepdims=True) + 1e-8)
    C = np.concatenate([genre, fac], axis=1).astype(np.float32)
    C = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-8)
    return C


def build_user_profiles(train_matrix, C):
    """p_u = mean of c_i over items the user interacted with (paper Eq.4)."""
    R = train_matrix.astype(np.float32)
    deg = np.asarray(R.sum(1)).ravel()
    deg[deg == 0] = 1.0
    P = (R @ C) / deg[:, None]                            # (n_user, feat_dim)
    return P.astype(np.float32)


def content_prior_batch(P_batch, C, tau=5.0):
    """
    mu_c(u) = softmax_j( tau * cos(p_u, c_j) )  over all items  (paper Eq.5).
    tau is an inverse-temperature that sharpens the (otherwise near-uniform) prior.
    P_batch: (B, feat_dim) torch; C: (n_item, feat_dim) torch (both L2-normalized rows for cos).
    Returns (B, n_item) prior that sums to 1 per user.
    """
    Pn = F.normalize(P_batch, dim=1)
    Cn = F.normalize(C, dim=1)
    sim = Pn @ Cn.t()                                    # cosine similarity (B, n_item)
    return torch.softmax(tau * sim, dim=1)
