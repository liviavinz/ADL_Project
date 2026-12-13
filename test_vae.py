"""test_vae.py - unit checks of vae.py (run make_test_data.py and a fake pretraining first:
   python3 train_pretrain.py --fake 800 --epochs 30 --out runs/fake)."""
import torch
import bin_tokens as bt
import vae as V
from make_test_data import fake_cohort

torch.manual_seed(0)
ds = bt.GridDataset(bt.read_grid("test_grid.csv"))

# 1. previous observed bin: P1 bins 1-12 = coma, coma, EMPTY, ar, ar, rass_only, ar, EMPTY, ar, ar, ar, ar
b = bt.collate([ds[ds.ids.index("P1")]])
prev, gap = V.previous_observed(b)
exp_prev = [-1, 0, 1, 1, 3, 4, 5, 6, 6, 8, 9, 10]          # 0-based index of the last observed bin before t
exp_gap  = [0, 1, 1, 2, 1, 1, 1, 1, 2, 1, 1, 1]
assert prev[0].tolist() == exp_prev, prev[0].tolist()
assert gap[0].tolist() == exp_gap, gap[0].tolist()
print("previous observed bin: correct (empty bins skipped, gap counted)")

# 2. KL formula = torch.distributions
mu, lv = torch.randn(5, 8), torch.randn(5, 8)
ref = torch.distributions.kl_divergence(torch.distributions.Normal(mu, (0.5 * lv).exp()),
                                        torch.distributions.Normal(0., 1.))
assert torch.allclose(V.kl_per_dim(mu, lv), ref, atol=1e-5)
print("KL formula: matches torch.distributions")

# 3. load the pretrained encoder; mu of a patient is the same alone or padded in a batch; all decoders run
ds2 = bt.GridDataset(bt.read_grid(fake_cohort(40, seed=3)))
short = min(range(len(ds2)), key=lambda i: ds2.lengths[i]); long = max(range(len(ds2)), key=lambda i: ds2.lengths[i])
for dec in V.DECODERS:
    m = V.BinVAE.from_pretrained("runs/fake/best.pt", k=8, decoder=dec).eval()
    with torch.no_grad():
        a = m(bt.collate([ds2[short]]), sample=False)
        c = m(bt.collate([ds2[short], ds2[long]]), sample=False)
    L = ds2.lengths[short]
    assert torch.allclose(a["mu"][0], c["mu"][0], atol=1e-5), dec
    assert torch.allclose(a["cons_logits"][0, :L], c["cons_logits"][0, :L], atol=1e-4), dec
    assert torch.allclose(a["att"][0, :L].sum(), torch.tensor(1.)) and torch.all(c["att"][0, L:] == 0)
    bb = bt.collate([ds2[i] for i in range(8)])
    out = m.train()(bb)
    loss, parts = V.vae_loss(out, bb)
    loss.backward()
    print(f"decoder {dec:11s}: padding has no effect; loss {loss.item():.1f} "
          f"(recon {parts['recon']:.1f}, KL {parts['kl']:.2f}); shapes {tuple(out['cons_logits'].shape)}, {tuple(out['item_logits'].shape)}")

# 4. the pretrained weights were really loaded
ck = torch.load("runs/fake/best.pt", weights_only=False)
m = V.BinVAE.from_pretrained("runs/fake/best.pt")
assert torch.equal(m.embed.cons.weight, ck["model"]["embed.cons.weight"])
print("encoder weights = pretraining checkpoint")
# 5. VAE on the LSTM encoder (run_tests.sh pretrains runs/fake_lstm first)
import os
if os.path.exists("runs/fake_lstm/best.pt"):
    m = V.BinVAE.from_pretrained("runs/fake_lstm/best.pt", k=8, decoder="ar").eval()
    assert m.config["enc_config"]["arch"] == "lstm"
    with torch.no_grad():
        a = m(bt.collate([ds2[short]]), sample=False); c = m(bt.collate([ds2[short], ds2[long]]), sample=False)
    L = ds2.lengths[short]
    assert torch.allclose(a["mu"][0], c["mu"][0], atol=1e-5)
    bb = bt.collate([ds2[i] for i in range(8)])
    loss, _ = V.vae_loss(m.train()(bb), bb); loss.backward()
    ck = torch.load("runs/fake_lstm/best.pt", weights_only=False)
    assert torch.equal(m.encoder.lstm.weight_ih_l0, ck["model"]["encoder.lstm.weight_ih_l0"])
    print("LSTM encoder in the VAE: weights loaded, padding has no effect, loss", round(loss.item(), 1))
print("all checks passed")
