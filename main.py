import torch
from model.src.model import ViT

f = ViT(32, 32)
x = torch.randn(8, 3, 32, 32)

y = f(x)
print(y.shape)