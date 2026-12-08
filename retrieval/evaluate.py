"""The kNN prediction rule that every retrieval script uses (predict_xy).

Each query photo ranks the gallery by cosine similarity; the prediction comes from the top k:
  mean   softmax(beta * similarity)-weighted average of the k gallery coordinates (the submission's rule, k = 5)
  mode   same weights, but first pick the neighbour with the most weight within sigma metres of it, then average only
         around that point, so two far-apart look-alikes do not get averaged into the space between them
"""
import torch


def predict_xy(sims, gxy, rule, k, beta, sigma):
    top = sims.topk(k, dim=1)
    w = torch.softmax(beta * top.values, dim=1)  # [q, k]
    xy = gxy[top.indices]  # [q, k, 2]
    if rule != "mode":
        return (w.unsqueeze(-1) * xy).sum(1)
    near = torch.exp(-(xy.unsqueeze(2) - xy.unsqueeze(1)).pow(2).sum(-1) / (2 * sigma ** 2))  # [q, k, k]
    center = xy[torch.arange(len(xy)), (near * w.unsqueeze(1)).sum(-1).argmax(1)]  # [q, 2]
    kw = w * torch.exp(-(xy - center.unsqueeze(1)).pow(2).sum(-1) / (2 * sigma ** 2))
    return (kw.unsqueeze(-1) * xy).sum(1) / kw.sum(1, keepdim=True)
