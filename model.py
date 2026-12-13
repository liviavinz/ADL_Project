"""model.py - step 3 of the pretraining: the model and the loss.

    masked batch (codes) -> BinEmbedding -> encoder -> per-bin vectors [B, L, d]
    encoder (arch): "transformer"  4 self-attention layers (every bin attends to every bin)
                    "lstm"         bidirectional LSTM, 2 layers (information passes bin by bin, both
                                   directions); about as many parameters as the transformer
                                   -> per-bin vectors [B, L, d]
                                                               -> cons head  [B, L, 8]
                                                               -> item head  [B, L, 7]
Loss: cross-entropy (cons) + BCE (items), only on the masked fields with a real value
(the masks come from masking.mask_batch). After pretraining only `embed` + `encoder` are kept;
the heads belong to the pretraining task.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import bin_tokens as bt
import masking as mk


class BiLSTMEncoder(nn.Module):
    """Drop-in for nn.TransformerEncoder: same call (h, src_key_padding_mask), same output [B, L, d].
    Padding is packed away, so the LSTM never runs over padded bins; residual as in the transformer."""
    def __init__(self, d, n_layers=2, hidden=56, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(d, hidden, num_layers=n_layers, batch_first=True, bidirectional=True,
                            dropout=dropout if n_layers > 1 else 0.0)
        self.proj = nn.Linear(2 * hidden, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, src_key_padding_mask):
        lengths = (~src_key_padding_mask).sum(1).cpu()
        packed = pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=h.shape[1])
        return h + self.drop(self.proj(out))


class MaskedBinModel(nn.Module):
    def __init__(self, d=64, n_layers=4, n_heads=4, d_ff=128, dropout=0.1, arch="transformer",
                 lstm_layers=2, lstm_hidden=56):
        super().__init__()
        self.config = dict(d=d, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff, dropout=dropout, arch=arch,
                           lstm_layers=lstm_layers, lstm_hidden=lstm_hidden)
        self.embed = bt.BinEmbedding(d)
        if arch == "transformer":
            layer = nn.TransformerEncoderLayer(d_model=d, nhead=n_heads, dim_feedforward=d_ff,
                                               dropout=dropout, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        elif arch == "lstm":
            self.encoder = BiLSTMEncoder(d, lstm_layers, lstm_hidden, dropout)
        else:
            raise ValueError(f"arch must be transformer or lstm, not {arch}")
        self.norm = nn.LayerNorm(d)
        self.cons_head = nn.Linear(d, mk.N_CONS_CLASSES)     # 64 -> 8: coma + 7 RASS groups
        self.item_head = nn.Linear(d, len(bt.ITEMS))         # 64 -> 7: one logit per item

    def encode(self, batch):
        """Per-bin vectors after the encoder, [B, L, d]; padded bins are 0. Used later by the VAE."""
        h = self.embed(batch)
        # only real bins of the same patient: padding is ignored (True = ignore)
        h = self.encoder(h, src_key_padding_mask=~batch["pad_mask"])
        return self.norm(h) * batch["pad_mask"].unsqueeze(-1)

    def forward(self, batch):
        h = self.encode(batch)
        return {"h": h, "cons_logits": self.cons_head(h), "item_logits": self.item_head(h)}


def masked_loss(out, info, lam=1.0):
    """L = mean CE over masked cons + lam * mean BCE over masked items (each mean over its own count)."""
    cl, il = info["cons_loss"], info["item_loss"]
    zero = out["cons_logits"].sum() * 0                     # keeps the graph if a part is empty
    l_cons = F.cross_entropy(out["cons_logits"][cl], info["cons_target"][cl]) if cl.any() else zero
    l_items = (F.binary_cross_entropy_with_logits(out["item_logits"][il], info["item_target"][il])
               if il.any() else zero)
    return l_cons + lam * l_items, {"cons": l_cons.item(), "items": l_items.item(),
                                    "n_cons": int(cl.sum()), "n_items": int(il.sum())}
