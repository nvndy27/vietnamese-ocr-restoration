"""NAFNet network, inference only.

Adapted from https://github.com/megvii-research/NAFNet (MIT, (c) 2022 megvii-model),
"Simple Baselines for Image Restoration", ECCV 2022. Dropout and training code removed;
parameter names are unchanged so the official checkpoints load with strict=True.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.weight, self.bias = nn.Parameter(torch.ones(c)), nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / (var + self.eps).sqrt()
        return self.weight.view(1, -1, 1, 1) * y + self.bias.view(1, -1, 1, 1)


class SimpleGate(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        return a * b


class WindowPool(nn.Module):
    """Average pooling for channel attention.

    `window` is None for plain global pooling. The official GoPro config uses TLC
    (NAFNetLocal): the average is taken over a 384x384 input-pixel window instead, so
    large images see the same statistics as the 256x256 training crops.
    """

    def __init__(self, window=None):
        super().__init__()
        self.window = window

    def forward(self, x):
        h, w = x.shape[-2:]
        if self.window is None or (self.window >= h and self.window >= w):
            return x.mean((2, 3), keepdim=True)
        kh, kw = min(self.window, h), min(self.window, w)
        # Summed-area table: the cost does not depend on the window size.
        s = F.pad(x.double().cumsum(-1).cumsum(-2), (1, 0, 1, 0))
        out = s[..., kh:, kw:] - s[..., :-kh, kw:] - s[..., kh:, :-kw] + s[..., :-kh, :-kw]
        out = (out / (kh * kw)).to(x.dtype)
        ph, pw = h - out.shape[-2], w - out.shape[-1]
        return F.pad(out, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2), mode="replicate")


class NAFBlock(nn.Module):
    def __init__(self, c, window=None):
        super().__init__()
        d = c * 2
        self.conv1 = nn.Conv2d(c, d, 1)
        self.conv2 = nn.Conv2d(d, d, 3, padding=1, groups=d)
        self.conv3 = nn.Conv2d(c, c, 1)
        self.sca = nn.Sequential(WindowPool(window), nn.Conv2d(c, c, 1))
        self.sg = SimpleGate()
        self.conv4 = nn.Conv2d(c, d, 1)
        self.conv5 = nn.Conv2d(c, c, 1)
        self.norm1, self.norm2 = LayerNorm2d(c), LayerNorm2d(c)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, inp):
        x = self.sg(self.conv2(self.conv1(self.norm1(inp))))
        x = self.conv3(x * self.sca(x))
        y = inp + x * self.beta
        x = self.conv5(self.sg(self.conv4(self.norm2(y))))
        return y + x * self.gamma


class NAFNet(nn.Module):
    def __init__(self, width, enc, mid, dec, window=None):
        super().__init__()
        self.intro = nn.Conv2d(3, width, 3, padding=1)
        self.ending = nn.Conv2d(width, 3, 3, padding=1)
        self.encoders, self.decoders = nn.ModuleList(), nn.ModuleList()
        self.ups, self.downs = nn.ModuleList(), nn.ModuleList()
        c, scale = width, 1

        def blocks(n):
            local = window // scale if window else None
            return nn.Sequential(*[NAFBlock(c, local) for _ in range(n)])

        for n in enc:
            self.encoders.append(blocks(n))
            self.downs.append(nn.Conv2d(c, 2 * c, 2, 2))
            c, scale = c * 2, scale * 2
        self.middle_blks = blocks(mid)
        for n in dec:
            self.ups.append(nn.Sequential(nn.Conv2d(c, c * 2, 1, bias=False), nn.PixelShuffle(2)))
            c, scale = c // 2, scale // 2
            self.decoders.append(blocks(n))
        self.stride = 2 ** len(enc)

    def forward(self, inp):
        h, w = inp.shape[-2:]
        inp = F.pad(inp, (0, -w % self.stride, 0, -h % self.stride))
        x, skips = self.intro(inp), []
        for enc, down in zip(self.encoders, self.downs):
            x = enc(x)
            skips.append(x)
            x = down(x)
        x = self.middle_blks(x)
        for dec, up, skip in zip(self.decoders, self.ups, skips[::-1]):
            x = dec(up(x) + skip)
        return (self.ending(x) + inp)[:, :, :h, :w]
