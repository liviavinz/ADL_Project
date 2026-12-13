"""vae.py - stage 2 of the DL project: variational autoencoder on the bin sequences.

    batch (codes, NOT masked)
      -> embed + encoder (from the pretraining, best.pt; transformer or bidirectional LSTM,
         as saved in the checkpoint's config["arch"])                -> h  [B, L, d]
      -> attention pooling over the real bins of each patient          -> pooled [B, d]
      -> mu [B, k], logvar [B, k]                                       (one distribution per patient)
      -> z = mu + sigma * eps   (training; mu for clustering)          -> z [B, k]
      -> decoder(z, position, drugs, airway [, previous observed bin]) -> cons logits [B, L, 8],
                                                                          item logits [B, L, 7]
Loss per patient = sum over observed bins of -log P(true cons) - log P(true items)  (reconstruction)
                 + beta * w * KL(N(mu, sigma) || N(0, I))                          (w: annealing 0 -> 1)

Three decoders (the only part that differs):
  mlp          each bin on its own from [z, time, drugs, airway]. Bins independent given z
               -> the whole course must be in z. Statistical relative: GBTM / latent class growth.
  transformer  same inputs, attention between the bins of the patient (no outcomes in the input,
               so nothing can be copied). Can use the drug pattern of the whole stay.
  ar           first order: as mlp + the outcome of the LAST OBSERVED bin before t and the gap to it.
               z changes how bin t follows from the previous one. Relative: mixture Markov / HMM.
               In training the previous outcome is hidden at random (p_prev_drop), so z is needed.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import bin_tokens as bt
import masking as mk
from model import MaskedBinModel

N_CONS = mk.N_CONS_CLASSES            # 8: coma + 7 RASS groups
N_ITEMS = len(bt.ITEMS)               # 7
N_EXPO = len(bt.EXPO)                 # 5


def observed_mask(batch):
    """Bins with something observed (coma, RASS only, arousable); never empty bins or padding."""
    obs_kinds = torch.tensor(mk.OBSERVED_KINDS, device=batch["kind"].device)
    return batch["pad_mask"] & torch.isin(batch["kind"], obs_kinds)


def time_features(pos, dim=32, max_period=400.0):
    """Smooth time code of the bin number (sin / cos at periods 2 .. max_period bins): neighbouring
    bins get similar vectors, so z can shape a curve over time."""
    half = dim // 2
    periods = torch.exp(torch.linspace(math.log(2.0), math.log(max_period), half, device=pos.device))
    ang = pos.float().unsqueeze(-1) * (2 * math.pi / periods)
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1) * (pos > 0).unsqueeze(-1)


class AttentionPool(nn.Module):
    """score_t = q . h_t (one number per bin) -> softmax over the real bins of each patient
    -> weighted average of the bin vectors (one d-vector per patient). Padding gets weight 0."""
    def __init__(self, d):
        super().__init__()
        self.q = nn.Parameter(torch.zeros(d))          # starts as a plain mean over the bins

    def forward(self, h, pad_mask):
        score = (h @ self.q).masked_fill(~pad_mask, float("-inf"))
        a = torch.softmax(score, dim=1)                 # [B, L], sums to 1 per patient
        return (a.unsqueeze(-1) * h).sum(1), a


class _Context(nn.Module):
    """Per-bin context every decoder gets: time code, drugs, airway (never the outcomes)."""
    def __init__(self, d_time=32, d_air=8):
        super().__init__()
        self.d_time = d_time
        self.air = nn.Embedding(2, d_air)
        self.dim = d_time + N_EXPO + d_air

    def forward(self, batch):
        return torch.cat([time_features(batch["pos"], self.d_time), batch["cov"], self.air(batch["air"])], -1)


class _Heads(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.cons = nn.Linear(d, N_CONS)
        self.items = nn.Linear(d, N_ITEMS)

    def forward(self, x):
        return self.cons(x), self.items(x)


class MLPDecoder(nn.Module):
    def __init__(self, k, hidden=128, dropout=0.1):
        super().__init__()
        self.ctx = _Context()
        self.net = nn.Sequential(nn.Linear(k + self.ctx.dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.GELU())
        self.heads = _Heads(hidden)

    def forward(self, z, batch):
        L = batch["pos"].shape[1]
        x = torch.cat([z.unsqueeze(1).expand(-1, L, -1), self.ctx(batch)], -1)
        return self.heads(self.net(x))


class TransformerDecoder(nn.Module):
    def __init__(self, k, d=64, n_layers=2, n_heads=4, d_ff=128, dropout=0.1):
        super().__init__()
        self.ctx = _Context()
        self.proj = nn.Linear(k + self.ctx.dim, d)
        layer = nn.TransformerEncoderLayer(d, n_heads, d_ff, dropout, batch_first=True, norm_first=True)
        self.attn = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.heads = _Heads(d)

    def forward(self, z, batch):
        L = batch["pos"].shape[1]
        x = self.proj(torch.cat([z.unsqueeze(1).expand(-1, L, -1), self.ctx(batch)], -1))
        x = self.norm(self.attn(x, src_key_padding_mask=~batch["pad_mask"]))
        return self.heads(x)


def previous_observed(batch):
    """For every bin t: index of the last OBSERVED bin before t (-1 = none yet) and the gap t - that."""
    obs = observed_mask(batch)
    B, L = obs.shape
    t = torch.arange(L, device=obs.device).expand(B, L)
    idx = torch.where(obs, t, torch.full_like(t, -1))
    last_upto = torch.cummax(idx, dim=1).values                     # last observed index <= t
    prev = torch.cat([torch.full((B, 1), -1, device=obs.device, dtype=idx.dtype), last_upto[:, :-1]], 1)
    gap = torch.where(prev >= 0, t - prev, torch.zeros_like(t))
    return prev, gap


class ARDecoder(nn.Module):
    """First-order: bin t from [z, context, outcome of the last observed bin before t, gap]."""
    def __init__(self, k, hidden=128, dropout=0.1, d_prev=16, p_prev_drop=0.3):
        super().__init__()
        self.ctx = _Context()
        self.p_prev_drop = p_prev_drop
        self.prev_cons = nn.Embedding(len(bt.CONS_VOCAB), d_prev)
        self.prev_items = nn.Embedding(N_ITEMS * len(bt.ITEM_VOCAB), d_prev)
        self.register_buffer("item_offset", torch.arange(N_ITEMS) * len(bt.ITEM_VOCAB))
        self.none = nn.Parameter(torch.zeros(d_prev))                 # "no previous outcome known"
        self.net = nn.Sequential(nn.Linear(k + self.ctx.dim + d_prev + 1, hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU())
        self.heads = _Heads(hidden)

    def forward(self, z, batch):
        B, L = batch["pos"].shape
        prev, gap = previous_observed(batch)
        known = prev >= 0
        if self.training and self.p_prev_drop > 0:                    # input dropout: z must carry the course
            known = known & (torch.rand(B, L, device=prev.device) >= self.p_prev_drop)
        pc = prev.clamp(min=0)
        c_prev = batch["cons"].gather(1, pc)
        i_prev = batch["items"].gather(1, pc.unsqueeze(-1).expand(-1, -1, N_ITEMS))
        e_prev = self.prev_cons(c_prev) + self.prev_items(i_prev + self.item_offset).sum(-2)
        e_prev = torch.where(known.unsqueeze(-1), e_prev, self.none.expand(B, L, -1))
        g = (torch.log1p(gap.float()) / math.log(bt.H_BINS + 1)) * known
        x = torch.cat([z.unsqueeze(1).expand(-1, L, -1), self.ctx(batch), e_prev, g.unsqueeze(-1)], -1)
        return self.heads(self.net(x))


DECODERS = {"mlp": MLPDecoder, "transformer": TransformerDecoder, "ar": ARDecoder}


class BinVAE(nn.Module):
    def __init__(self, k=8, decoder="mlp", enc_config=None, dec_kwargs=None):
        super().__init__()
        enc_config = enc_config or dict(d=64, n_layers=4, n_heads=4, d_ff=128, dropout=0.1)
        base = MaskedBinModel(**enc_config)                 # the pretraining model; heads not used
        self.embed, self.encoder, self.enc_norm = base.embed, base.encoder, base.norm
        d = enc_config["d"]
        self.pool = AttentionPool(d)
        self.mu = nn.Linear(d, k)
        self.logvar = nn.Linear(d, k)
        self.decoder = DECODERS[decoder](k, **(dec_kwargs or {}))
        self.config = dict(k=k, decoder=decoder, enc_config=enc_config, dec_kwargs=dec_kwargs or {})

    @classmethod
    def from_pretrained(cls, ckpt_path, k=8, decoder="mlp", dec_kwargs=None, map_location="cpu"):
        ck = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        vae = cls(k, decoder, ck["config"], dec_kwargs)
        base = MaskedBinModel(**ck["config"]); base.load_state_dict(ck["model"])
        vae.embed.load_state_dict(base.embed.state_dict())
        vae.encoder.load_state_dict(base.encoder.state_dict())
        vae.enc_norm.load_state_dict(base.norm.state_dict())
        return vae

    def encoder_parameters(self):
        return [p for m in (self.embed, self.encoder, self.enc_norm) for p in m.parameters()]

    def encode(self, batch):
        h = self.embed(batch)
        h = self.enc_norm(self.encoder(h, src_key_padding_mask=~batch["pad_mask"]))
        pooled, att = self.pool(h, batch["pad_mask"])
        return self.mu(pooled), self.logvar(pooled).clamp(-12, 6), att

    def forward(self, batch, sample=True):
        mu, logvar, att = self.encode(batch)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if sample else mu
        cons_logits, item_logits = self.decoder(z, batch)
        return {"mu": mu, "logvar": logvar, "z": z, "att": att,
                "cons_logits": cons_logits, "item_logits": item_logits}


def recon_per_patient(out, batch):
    """-log P(observed outcomes | z), summed over the observed bins of each patient [B];
    and the number of targets per patient [B]."""
    cons, items = batch["cons"], batch["items"]
    c_ok = batch["pad_mask"] & (cons >= mk.CONS_FIRST)                    # coma or a RASS group
    i_ok = batch["pad_mask"].unsqueeze(-1) & ((items == mk.ABSENT) | (items == mk.PRESENT))
    B, L = cons.shape
    ce = F.cross_entropy(out["cons_logits"].reshape(-1, N_CONS), (cons - mk.CONS_FIRST).clamp(min=0).reshape(-1),
                         reduction="none").view(B, L)
    bce = F.binary_cross_entropy_with_logits(out["item_logits"], (items == mk.PRESENT).float(), reduction="none")
    rec = (ce * c_ok).sum(1) + (bce * i_ok).sum((1, 2))
    n = c_ok.sum(1) + i_ok.sum((1, 2))
    return rec, n


def kl_per_dim(mu, logvar):
    """KL(N(mu, sigma^2) || N(0, 1)) per patient and dimension [B, k]."""
    return 0.5 * (mu.pow(2) + logvar.exp() - logvar - 1)


def vae_loss(out, batch, beta=1.0, w=1.0):
    rec, n = recon_per_patient(out, batch)
    kld = kl_per_dim(out["mu"], out["logvar"])
    kl = kld.sum(1)
    loss = (rec + beta * w * kl).mean()
    return loss, {"recon": rec.mean().item(), "kl": kl.mean().item(),
                  "recon_per_target": (rec.sum() / n.sum().clamp(min=1)).item(),
                  "kl_dim": kld.mean(0).detach().cpu(), "n_pat": len(rec)}
