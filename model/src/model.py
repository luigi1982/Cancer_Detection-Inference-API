import torch
from torch import nn
from torch.nn import functional as F

class Attention(nn.Module):

    '''
        Input - sequence x

        using three linear mappings Q, K and V the sequence is mapped on queries q, keys k and values v
        the attention scores between sequence members x_i and x_j is compute via a_ij = q_i^T k_j
        attention scores are normalized using the softmax
        outputs are computed by weighting values v_j according to attention scores
            y_i = sum_j a_ij v_j
    '''

    def __init__(self, in_dim=32, c=32, num_heads=8):

        super().__init__()

        assert c%num_heads == 0, "Channel dimension must be dividable by the number of heads"

        self.c = c
        self.h = num_heads
        self.qkv = nn.Linear(in_dim, 3*c)
        self.out = nn.Linear(c, in_dim)

    def forward(self, x):

        b, l, d = x.shape

        # compute queries, keys and values
        # split into heads
        qkv = self.qkv(x)
        q, k, v = map(
            lambda t: torch.permute(
                    torch.reshape(t, (b, l, self.h, self.c // self.h)),
                    (0, 2, 1, 3)
                ),
            torch.chunk(qkv, 3, dim=-1)
        )

        # compute attention scores
        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.h**0.5)
        attn = F.softmax(attn, dim=-1)

        # weight values according to attention scores
        y = torch.matmul(attn, v)

        # merge heads again and map to original dimension
        y = torch.permute(y, (0, 2, 1, 3))
        y = torch.reshape(y, (b, l, self.c))
        y = self.out(y)

        return y, attn
    

class Block(nn.Module):

    def __init__(self, dim, c=32, num_heads=8, s=2):

        super().__init__()
        
        self.ln = nn.LayerNorm(dim)
        self.attention = Attention(in_dim=dim, c=c, num_heads=num_heads)
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, s*dim),
            nn.GELU(),
            nn.Linear(s*dim, dim)
        )

    def forward(self, x):

        x_, attn = self.attention(self.ln(x))
        x = x + self.mlp(x + x_)

        return x, attn
    
class Sinusoidal_pe(nn.Module):

    def forward(self, x):

        _, l, d = x.shape
        pos = torch.arange(l, device=x.device, dtype=x.dtype).reshape(-1, 1)
        idx = torch.arange(d // 2, device=x.device, dtype=x.dtype).reshape(1, -1)
        f = pos / (1e4 ** (2 * idx / d))

        cos = torch.cos(f)
        sin = torch.sin(f)

        pos_emb = torch.zeros(1, l, d, device=x.device, dtype=x.dtype)
        pos_emb[0, :, 0::2] = sin
        pos_emb[0, :, 1::2] = cos

        return x + pos_emb


class VisionEmbedding(nn.Module):

    def __init__(self, dim, patch_size):

        super().__init__()

        self.dim = dim
        self.embedding = nn.Sequential(
            nn.Conv2d(
                3, 
                dim, 
                kernel_size=patch_size, 
                stride=patch_size, 
                padding="valid"
            ),
            nn.Flatten(start_dim=2),
            Sinusoidal_pe()
        )

        self.cls_token = nn.Parameter(torch.randn(1, 1, dim), requires_grad=True)


    def forward(self, x):

        b, _, _, _ = x.shape

        x = self.embedding(x).transpose(1, 2)
        cls_token = self.cls_token.expand(b, 1, self.dim)
        x = torch.cat([cls_token, x], dim=1)

        return x



class ViT(nn.Module):

    def __init__(self, dim, c, num_blocks=3, num_heads=8, patch_size=8, s=2):

        super().__init__()

        self.embedding = VisionEmbedding(dim, patch_size=patch_size)
        self.blocks = nn.ModuleList(
            [Block(dim, c=c, num_heads=num_heads, s=s) for _ in range(num_blocks)]
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 1)
        )

    def forward(self, x, return_attention=False):

        x = self.embedding(x)
        
        for block in self.blocks:
            x, attn = block(x)

        out = self.classifier(x[:, 0, :])

        if return_attention:
            return out, attn
        
        return out
