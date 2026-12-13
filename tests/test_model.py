"""test_model.py - the model ignores padding, and the checkpoint loads."""
import torch
import bin_tokens as bt, masking as mk
from model import MaskedBinModel, masked_loss
from make_test_data import fake_cohort

ds = bt.GridDataset(bt.read_grid(fake_cohort(40, seed=3)))
ck = torch.load("runs/fake/best.pt", weights_only=False)
model = MaskedBinModel(**ck["config"]); model.load_state_dict(ck["model"]); model.eval()
print("checkpoint loaded: epoch", ck["epoch"], "| config", ck["config"])

# a short patient alone vs. together with the longest patient (= lots of padding)
short = min(range(len(ds)), key=lambda i: ds.lengths[i]); long = max(range(len(ds)), key=lambda i: ds.lengths[i])
with torch.no_grad():
    alone = model(bt.collate([ds[short]]))
    both = model(bt.collate([ds[short], ds[long]]))
L = ds.lengths[short]
for k in ("h", "cons_logits", "item_logits"):
    d = (alone[k][0, :L] - both[k][0, :L]).abs().max().item()
    assert d < 1e-5, (k, d)
print(f"patient with {L} bins: same output alone and padded to {ds.lengths[long]} bins")
assert torch.all(both["h"][0, L:] == 0), "padded bins = 0"

# shapes: B x L x 64, B x L x 8, B x L x 7
b = bt.collate([ds[i] for i in range(8)])
out = model(b)
print("shapes:", {k: tuple(v.shape) for k, v in out.items()})
m, info = mk.mask_batch(b, generator=torch.Generator().manual_seed(0))
loss, parts = masked_loss(model(m), info)
print("loss on one masked batch:", round(loss.item(), 3), parts)
# the LSTM encoder (random weights): same output alone and padded, padded bins 0, same size as the transformer
torch.manual_seed(0)
lm = MaskedBinModel(arch="lstm").eval()
with torch.no_grad():
    a = lm(bt.collate([ds[short]])); c = lm(bt.collate([ds[short], ds[long]]))
for k in ("h", "cons_logits", "item_logits"):
    d = (a[k][0, :L] - c[k][0, :L]).abs().max().item()
    assert d < 1e-5, ("lstm", k, d)
assert torch.all(c["h"][0, L:] == 0)
ne = lambda m: sum(p.numel() for p in m.encoder.parameters())
print(f"LSTM encoder: same output alone and padded; encoder parameters {ne(lm):,} vs transformer {ne(model):,}")
m2, info2 = mk.mask_batch(b, generator=torch.Generator().manual_seed(0))
loss2, _ = masked_loss(lm.train()(m2), info2); loss2.backward()
print("LSTM loss + backward on one masked batch:", round(loss2.item(), 3))
print("all checks passed")
