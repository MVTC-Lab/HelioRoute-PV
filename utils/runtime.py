"""Randomness and minibatch iteration shared across models."""
import random
import torch
import numpy as np
from torch.utils.data import DataLoader, Subset

def reset(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def batches(ds, device, order=None):
    if order is not None:
        ds = Subset(ds, order.tolist())
    for batch in DataLoader(ds, batch_size=32, shuffle=False, num_workers=0):
        yield tuple(t.to(device) for t in batch)
