"""masking.py - step 2 of the pretraining: hide part of the outcomes of a batch.

Runs every training step, AFTER collate (padded batch of codes) and BEFORE BinEmbedding:

    BucketBatchSampler -> collate -> mask_batch -> BinEmbedding -> transformer -> heads -> loss

What is masked: the OUTCOMES of a bin (cons + items 2-8), replaced by code 1 (<mask>).
What is never masked: drugs (cov), airway (air), position (pos, shift) - context and address.
Which bins: only OBSERVED bins (coma, RASS only, arousable); never empty bins, never padding.

Two modes per masked bin:
- whole bin (default): cons and all 7 items hidden together -> the model must use the OTHER bins
  (course). Chosen in spans of 1-3 consecutive grid bins, so the nearest neighbours are hidden too.
- field (share p_field, arousable bins only): only cons, or only 1-2 items hidden -> the model can
  use the rest of the same bin (symptom structure). Coma bins are always whole: in a coma bin the
  items 'not applicable' would give the answer away.

Targets (what the loss compares with), for masked fields that had a real value:
- cons: 8 classes, 0 = coma, 1..7 = RASS groups <=-3 .. >=+3  ('no_rass' is not a target)
- items: 0 = absent, 1 = present                              ('not assessable' is not a target)
"""
import torch
import bin_tokens as bt

MASK = bt.MASK
OBSERVED_KINDS = [bt.KIND_ID[k] for k in ("coma", "rass_only", "arousable")]
CONS_FIRST = bt.CONS_ID["coma"]                       # code 3 -> class 0
N_CONS_CLASSES = len(bt.CONS_VOCAB) - CONS_FIRST      # 8: coma + 7 RASS groups
ABSENT, PRESENT = bt.ITEM_ID["absent"], bt.ITEM_ID["present"]


def mask_batch(batch, p_mask=0.2, max_span=3, p_field=0.0, generator=None):
    """Returns (masked, info).

    masked : copy of `batch` with cons / items of the chosen bins set to <mask>
    info   : cons_target [B, L] long   class 0..7 (only valid where cons_loss is True)
             item_target [B, L, 7] float 0 / 1   (only valid where item_loss is True)
             cons_loss   [B, L] bool    this cons enters the loss
             item_loss   [B, L, 7] bool this item enters the loss
             bin_masked  [B, L] bool    the bin was masked (whole or field)
             field_bin   [B, L] bool    ... in field mode
    p_mask   : target share of the observed bins of each patient that are masked
    max_span : spans of 1..max_span consecutive grid bins (uniform)
    p_field  : share of the masked arousable bins that are masked in field mode (0 = whole bins only)
    """
    g = generator
    cons, items, kind = batch["cons"], batch["items"], batch["kind"]
    B, L = cons.shape
    observed = batch["pad_mask"] & torch.isin(kind, torch.tensor(OBSERVED_KINDS))

    mask_cons = torch.zeros(B, L, dtype=torch.bool)
    mask_items = torch.zeros(B, L, items.shape[-1], dtype=torch.bool)
    bin_masked = torch.zeros(B, L, dtype=torch.bool)
    field_bin = torch.zeros(B, L, dtype=torch.bool)

    for i in range(B):
        obs = observed[i].nonzero().flatten()
        n_obs = len(obs)
        if n_obs == 0:
            continue
        # how many bins to mask: p_mask * n_obs, rounded at random so the mean is exact
        want = p_mask * n_obs
        n_target = int(want) + int(torch.rand(1, generator=g) < (want - int(want)))
        chosen = torch.zeros(L, dtype=torch.bool)
        while int(chosen.sum()) < n_target:
            free = obs[~chosen[obs]]                                  # observed, not yet masked
            start = free[torch.randint(len(free), (1,), generator=g)].item()
            span = torch.randint(1, max_span + 1, (1,), generator=g).item()
            for t in range(start, min(start + span, L)):              # consecutive GRID bins
                if observed[i, t] and int(chosen.sum()) < n_target:
                    chosen[t] = True                                  # empty bins in the span stay as they are
        for t in chosen.nonzero().flatten().tolist():
            bin_masked[i, t] = True
            arousable = kind[i, t] == bt.KIND_ID["arousable"]
            if arousable and p_field > 0 and torch.rand(1, generator=g) < p_field:
                # field mode: cons alone, or 1-2 of the scored items
                scored = ((items[i, t] == ABSENT) | (items[i, t] == PRESENT)).nonzero().flatten()
                has_rass = cons[i, t] >= CONS_FIRST + 1                # a RASS group, not no_rass
                if has_rass and (len(scored) == 0 or torch.rand(1, generator=g) < 0.5):
                    mask_cons[i, t] = True
                    field_bin[i, t] = True
                    continue
                if len(scored) > 0:
                    k = min(len(scored), torch.randint(1, 3, (1,), generator=g).item())
                    pick = scored[torch.randperm(len(scored), generator=g)[:k]]
                    mask_items[i, t, pick] = True
                    field_bin[i, t] = True
                    continue
                # nothing to mask field-wise (no RASS, no scored item): fall back to whole bin
            mask_cons[i, t] = True
            mask_items[i, t, :] = True

    masked = dict(batch)
    masked["cons"] = cons.masked_fill(mask_cons, MASK)
    masked["items"] = items.masked_fill(mask_items, MASK)

    cons_real = cons >= CONS_FIRST                                    # coma or a RASS group
    item_real = (items == ABSENT) | (items == PRESENT)
    info = {
        "cons_target": (cons - CONS_FIRST).clamp(min=0),
        "item_target": (items == PRESENT).float(),
        "cons_loss": mask_cons & cons_real,
        "item_loss": mask_items & item_real,
        "bin_masked": bin_masked,
        "field_bin": field_bin,
    }
    return masked, info
