import time
import torch
import torch.nn as nn

torch.set_num_threads(8)


def cbr(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class TinyUNet(nn.Module):
    def __init__(self, base=16):
        super().__init__()
        self.e1 = cbr(1, base); self.e2 = cbr(base, base * 2)
        self.e3 = cbr(base * 2, base * 4); self.e4 = cbr(base * 4, base * 8)
        self.d3 = cbr(base * 12, base * 4); self.d2 = cbr(base * 6, base * 2)
        self.d1 = cbr(base * 3, base)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear")
        self.pool = nn.MaxPool2d(2)
        self.seg = nn.Conv2d(base, 1, 1)
        self.cls = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                 nn.Linear(base * 8, 32), nn.ReLU(), nn.Linear(32, 1))

    def enc(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        e4 = self.e4(self.pool(e3))
        return e1, e2, e3, e4

    def forward(self, x):
        e1, e2, e3, e4 = self.enc(x)
        d3 = self.d3(torch.cat([self.up(e4), e3], 1))
        d2 = self.d2(torch.cat([self.up(d3), e2], 1))
        d1 = self.d1(torch.cat([self.up(d2), e1], 1))
        return self.seg(d1), self.cls(e4)


for size in (128, 160):
    for B in (8, 16):
        m = TinyUNet(16)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        x = torch.randn(B, 1, size, size)
        y = torch.rand(B, 1, size, size)
        # warmup
        s, c = m(x)
        loss = nn.BCEWithLogitsLoss()(s, y) + nn.BCEWithLogitsLoss()(c, torch.rand(B, 1))
        loss.backward(); opt.step(); opt.zero_grad()
        t = time.time(); n = 5
        for _ in range(n):
            s, c = m(x)
            loss = nn.BCEWithLogitsLoss()(s, y) + nn.BCEWithLogitsLoss()(c, torch.rand(B, 1))
            loss.backward(); opt.step(); opt.zero_grad()
        dt = (time.time() - t) / n
        print(f"size={size} B={B}: {dt*1000:.0f} ms/step -> "
              f"epoch(450 img, {450//B} step) = {dt*(450//B):.1f} s | 40 epoch = {dt*(450//B)*40/60:.1f} menit")
        print("   params:", sum(p.numel() for p in m.parameters()))
