"""The network: messages passed along the board's own graph (PyTorch).

Tiles, corners and edges each keep a vector, as does each player and the game as a whole. In every
block, neighbours on the board swap information, players hear from their own pieces and the other
way round, and the game vector gathers and spreads the overall picture. Nothing depends on where a
tile sits in the numbering, so a turned or mirrored board gets the same answers without training on
turned copies.

Cities & Knights uses the same network with more inputs and more outputs per corner and edge.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .core import BASE, EDGES, NODES, PLAYERS, SPECS, TILES, Spec, topology


class Block(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        inputs = dict(node=5, edge=4, tile=3, player=4, game=6)  # how many sources each part hears from
        self.mix = nn.ModuleDict({k: nn.Linear(n * c, c) for k, n in inputs.items()})
        self.norm = nn.ModuleDict({k: nn.LayerNorm(c) for k in inputs})
        self.out = nn.ModuleDict({k: nn.Linear(c, c) for k in inputs})

    def step(self, k, x, *sources):
        h = torch.relu(self.norm[k](self.mix[k](torch.cat([x, *sources], -1))))
        return x + self.out[k](h)

    def forward(self, t, n, e, p, g, a):
        gx = g.unsqueeze(1)
        n = self.step("node", n, a["ne"] @ e, a["nt"] @ t, a["own_n"].transpose(1, 2) @ p, gx.expand(-1, NODES, -1))
        e = self.step("edge", e, a["en"] @ n, a["own_e"].transpose(1, 2) @ p, gx.expand(-1, EDGES, -1))
        t = self.step("tile", t, a["tn"] @ n, gx.expand(-1, TILES, -1))
        p = self.step("player", p, a["own_n"] @ n * 0.3, a["own_e"] @ e * 0.2, gx.expand(-1, PLAYERS, -1)) * a["seated"]
        g = self.step("game", g, n.mean(1), n.amax(1), e.mean(1), t.mean(1), p.sum(1) * a["share"])
        return t, n, e, p, g


class CNet(nn.Module):
    def __init__(self, blocks: int = 5, channels: int = 64, spec: Spec = BASE):
        super().__init__()
        c, self.spec = channels, spec
        self.split = [TILES * spec.tile_f, NODES * spec.node_f, EDGES * spec.edge_f, PLAYERS * spec.player_f, spec.global_f]
        tiles, edges = topology()
        tn = torch.zeros(TILES, NODES)
        for t, corners in enumerate(tiles):
            tn[t, corners] = 1
        en = torch.zeros(EDGES, NODES)
        for i, ends in enumerate(edges):
            en[i, ends] = 1
        # Scaled so sums over neighbours stay near unit size.
        for name, m in dict(tn=tn / 6, nt=tn.T / 3, en=en / 2, ne=en.T / 3).items():
            self.register_buffer(name, m.contiguous(), persistent=False)
        self.in_tile, self.in_node = nn.Linear(spec.tile_f, c), nn.Linear(spec.node_f, c)
        self.in_edge, self.in_player = nn.Linear(spec.edge_f, c), nn.Linear(spec.player_f, c)
        self.in_game = nn.Linear(spec.global_f, c)
        self.seat = nn.Parameter(torch.randn(PLAYERS, c) * 0.1)
        self.blocks = nn.ModuleList(Block(c) for _ in range(blocks))
        head = lambda n_in, n_out: nn.Sequential(nn.Linear(n_in, c), nn.ReLU(), nn.Linear(c, n_out))
        self.p_edge, self.p_node, self.p_tile = head(c, spec.edge_actions), head(c, spec.node_actions), head(c, 1)
        self.p_other = head(2 * c, spec.n_actions - spec.first_other)
        # Initial placement has outputs of its own: a road, a settlement and, in Cities & Knights, a city.
        self.placed = 1 if spec is BASE else 2
        self.setup_edge, self.setup_node = head(c, 1), head(c, self.placed)
        self.v_head = head(2 * c, 1)

    def forward(self, x):
        """Move logits [B, actions] and each seat's win logit [B, 4], seats counted from the
        player to act. Empty seats get a very low logit."""
        b = x.shape[0]
        t, n, e, p, g = x.split(self.split, 1)
        t, n, e, p = t.view(b, TILES, -1), n.view(b, NODES, -1), e.view(b, EDGES, -1), p.view(b, PLAYERS, -1)
        seated = p[:, :, :1]
        own = n[:, :, 0:4] + 2 * n[:, :, 4:8]
        if self.spec is not BASE:
            own = own + n[:, :, 8:12]  # knights
        a = dict(tn=self.tn, nt=self.nt, en=self.en, ne=self.ne, seated=seated, share=1 / seated.sum(1),
                 own_n=own.transpose(1, 2), own_e=e[:, :, 0:4].transpose(1, 2))
        setup = g[:, 0:2].sum(1, keepdim=True)  # the two placement phases
        t, n, e, g = self.in_tile(t), self.in_node(n), self.in_edge(e), self.in_game(g)
        p = (self.in_player(p) + self.seat) * seated
        for block in self.blocks:
            t, n, e, p, g = block(t, n, e, p, g, a)
        # Each head gives one column per kind of action; placement replaces the first ones.
        edge, node, setup = self.p_edge(e), self.p_node(n), setup.unsqueeze(-1) > 0
        edge = torch.cat([torch.where(setup, self.setup_edge(e), edge[:, :, :1]), edge[:, :, 1:]], 2)
        k = self.placed
        node = torch.cat([torch.where(setup, self.setup_node(n), node[:, :, :k]), node[:, :, k:]], 2)
        policy = torch.cat([edge.transpose(1, 2).flatten(1), node.transpose(1, 2).flatten(1), self.p_tile(t).squeeze(-1),
                            self.p_other(torch.cat([g, p[:, 0]], 1))], 1)
        win = self.v_head(torch.cat([p, g.unsqueeze(1).expand(-1, PLAYERS, -1)], -1)).squeeze(-1)
        return policy, win.masked_fill(seated.squeeze(-1) == 0, -1e4)


def build_model(cfg: dict) -> CNet:
    return CNet(cfg["blocks"], cfg["channels"], SPECS[cfg.get("game", "base")])


def borrow(model: CNet, weights: dict) -> int:
    """Copy the parts of another game's network that have the same shape, such as the blocks that
    pass messages along the board. Returns how many numbers were copied."""
    mine = model.state_dict()
    same = {k: v for k, v in weights.items() if k in mine and mine[k].shape == v.shape}
    model.load_state_dict({**mine, **same})
    return sum(v.numel() for v in same.values())


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def use_amp(cfg: dict, device: torch.device) -> bool:
    """float16 inference: on by default for CUDA, opt-in for Apple GPUs (see `czero.bench`)."""
    return bool(cfg.get({"cuda": "amp", "mps": "mps_amp"}.get(device.type, ""), 0))


def _bucket(k: int) -> int:
    """Round a batch size up. Metal compiles one graph per input shape, so keep shapes few."""
    if k > 64:
        return (k + 63) // 64 * 64
    b = 1
    while b < k:
        b *= 2
    return b


class TorchEvaluator:
    """submit() queues GPU work; fetch() waits for it. Returns move logits and win chances."""

    def __init__(self, model: nn.Module, device: torch.device, amp: bool = False):
        self.model, self.device = model, device
        self.amp = bool(amp) and device.type in ("cuda", "mps")

    def submit(self, x: np.ndarray):
        kind, k = self.device.type, len(x)
        t = torch.from_numpy(np.ascontiguousarray(x))
        if kind != "cpu" and _bucket(k) != k:
            t = torch.cat([t, t[:1].expand(_bucket(k) - k, -1)])
        t = t.to(self.device)
        with torch.inference_mode():
            with torch.autocast(device_type=kind, dtype=torch.float16, enabled=self.amp):
                logits, win = self.model(t)
            logits, win = logits.float(), torch.softmax(win.float(), 1)
            if kind == "cpu":
                return logits, win, None, k
            # Queue the copy back right behind this batch, so fetch() waits for nothing else.
            lo, vo = logits.to("cpu", non_blocking=True), win.to("cpu", non_blocking=True)
            ev = torch.mps.Event() if kind == "mps" else torch.cuda.Event()
            ev.record()
        return lo, vo, ev, k

    def fetch(self, h):
        logits, win, ev, k = h
        if ev is not None:
            ev.synchronize()
        return logits.numpy()[:k], win.numpy()[:k]


def save_checkpoint(path: Path, model, opt, cfg: dict, state: dict) -> None:
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict() if opt else None, cfg=cfg, state=state), tmp)
    tmp.replace(path)


def load_checkpoint(path, device="cpu") -> dict:
    return torch.load(path, map_location=device, weights_only=True)


def load_model(path, device: torch.device) -> tuple[CNet, dict]:
    ck = load_checkpoint(path, device)
    model = build_model(ck["cfg"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck["cfg"]
