"""Mạng ReID kiểu BoT (Bag of Tricks): backbone ResNet ImageNet, last stride 1, giảm chiều + BNNeck.

    feat  = Linear(GAP(backbone(x)))          (dùng cho triplet loss)
    emb   = BN(feat)                          (dùng cho ID loss qua classifier, và là đặc trưng xuất ra, chuẩn hoá L2)
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

INPUT_HW = (256, 128)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def _backbone(name: str, pretrained: bool) -> tuple[nn.Module, int]:
    import torchvision
    if name == "resnet50":
        w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        m, dim = torchvision.models.resnet50(weights=w), 2048
    elif name == "resnet18":
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m, dim = torchvision.models.resnet18(weights=w), 512
    else:
        raise ValueError(f"backbone không hỗ trợ: {name}")
    # last stride 1: giữ bản đồ đặc trưng 16x8 thay vì 8x4 (trick chuẩn của ReID)
    blk = m.layer4[0]
    (blk.conv2 if hasattr(blk, "conv3") else blk.conv1).stride = (1, 1)   # Bottleneck: stride ở conv2
    if blk.downsample is not None:
        blk.downsample[0].stride = (1, 1)
    body = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4)
    return body, dim


class ReIDNet(nn.Module):
    def __init__(self, n_ids: int = 0, backbone: str = "resnet50", dim: int = 128, pretrained: bool = True):
        super().__init__()
        self.body, c = _backbone(backbone, pretrained)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.reduce = nn.Linear(c, dim, bias=False)
        self.neck = nn.BatchNorm1d(dim)
        self.neck.bias.requires_grad_(False)
        self.cls = nn.Linear(dim, n_ids, bias=False) if n_ids > 0 else None
        nn.init.kaiming_normal_(self.reduce.weight, mode="fan_out")
        if self.cls is not None:
            nn.init.normal_(self.cls.weight, std=0.001)

    def forward(self, x):
        feat = self.reduce(self.pool(self.body(x)).flatten(1))
        emb = self.neck(feat)
        if self.training:
            return feat, (self.cls(emb) if self.cls is not None else None)
        return nn.functional.normalize(emb, dim=1)


class MTReIDNet(ReIDNet):
    """ReID v2 đa nhiệm kiểu PRTReID: thêm đầu đội (vector `team_dim`, train bằng triplet trong cùng video) và đầu
    vai trò (player / goalkeeper / referee) trên cùng đặc trưng pool 2048 chiều. Ở chế độ eval, forward() vẫn chỉ
    trả vector ReID (như ReIDNet) nên mọi chỗ đang dùng ReIDNet (extract, embed) chạy được ngay;
    embed_all() trả cả ba."""

    def __init__(self, n_ids: int = 0, backbone: str = "resnet50", dim: int = 128, pretrained: bool = True,
                 team_dim: int = 32, n_roles: int = 3):
        super().__init__(n_ids, backbone, dim, pretrained)
        c = self.reduce.in_features
        self.team_head = nn.Sequential(nn.Linear(c, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
                                       nn.Linear(256, team_dim))
        self.role_head = nn.Linear(c, n_roles)

    def _heads(self, x):
        g = self.pool(self.body(x)).flatten(1)
        feat = self.reduce(g)
        return feat, self.neck(feat), self.team_head(g), self.role_head(g)

    def forward(self, x):
        feat, emb, team, role = self._heads(x)
        if self.training:
            return feat, (self.cls(emb) if self.cls is not None else None), team, role
        return nn.functional.normalize(emb, dim=1)

    def embed_all(self, x):
        _, emb, team, role = self._heads(x)
        return nn.functional.normalize(emb, dim=1), nn.functional.normalize(team, dim=1), role


def preprocess(crops_bgr: list[np.ndarray]) -> torch.Tensor:
    """List ảnh BGR (bất kỳ kích thước) -> tensor (N,3,256,128) đã chuẩn hoá."""
    import cv2
    h, w = INPUT_HW
    arr = np.stack([cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, ::-1] for c in crops_bgr])
    arr = (arr.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(arr.transpose(0, 3, 1, 2).copy())


def crop(img: np.ndarray, bbox, pad: float = 0.0) -> np.ndarray:
    H, W = img.shape[:2]
    x1, y1, x2, y2 = map(float, bbox)
    px, py = pad * (x2 - x1), pad * (y2 - y1)
    xa, ya = int(max(0, np.floor(x1 - px))), int(max(0, np.floor(y1 - py)))
    xb, yb = int(min(W, np.ceil(x2 + px))), int(min(H, np.ceil(y2 + py)))
    if xb - xa < 2 or yb - ya < 2:
        return np.zeros((INPUT_HW[0], INPUT_HW[1], 3), np.uint8)
    return img[ya:yb, xa:xb]


def save_reid(path, model: ReIDNet, cfg: dict, extra: dict | None = None):
    sd = {k: v for k, v in model.state_dict().items() if not k.startswith("cls.")}
    torch.save({"state_dict": sd, "cfg": cfg, **(extra or {})}, path)


def load_reid(path, device="cpu") -> tuple[ReIDNet, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    if cfg.get("multitask"):
        m = MTReIDNet(0, cfg.get("backbone", "resnet50"), cfg.get("dim", 128), pretrained=False,
                      team_dim=cfg.get("team_dim", 32), n_roles=len(cfg.get("roles", [0, 0, 0])))
    else:
        m = ReIDNet(0, cfg.get("backbone", "resnet50"), cfg.get("dim", 128), pretrained=False)
    m.load_state_dict(ck["state_dict"], strict=False)
    return m.to(device).eval(), ck


@torch.no_grad()
def embed(model: ReIDNet, crops_bgr: list[np.ndarray], device="cpu", batch: int = 256,
          half: bool = False) -> np.ndarray:
    out = []
    for i in range(0, len(crops_bgr), batch):
        x = preprocess(crops_bgr[i:i + batch]).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=half and str(device).startswith("cuda")):
            e = model(x)
        out.append(e.float().cpu().numpy())
    dim = model.neck.num_features
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, dim), np.float32)


@torch.no_grad()
def embed_team(model: MTReIDNet, crops_bgr: list[np.ndarray], device="cpu", batch: int = 256,
               half: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ReID, vector đội, xác suất vai trò) cho model đa nhiệm."""
    E, T, R = [], [], []
    for i in range(0, len(crops_bgr), batch):
        x = preprocess(crops_bgr[i:i + batch]).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=half and str(device).startswith("cuda")):
            e, t, r = model.embed_all(x)
        E.append(e.float().cpu().numpy())
        T.append(t.float().cpu().numpy())
        R.append(torch.softmax(r.float(), 1).cpu().numpy())
    return tuple(np.concatenate(a).astype(np.float32) for a in (E, T, R))
