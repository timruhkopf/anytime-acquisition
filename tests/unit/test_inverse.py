"""The amortized inverse (inverse/): probes, LogEI, clamp, cost counter, frozen backbone, variants, pipeline."""

import pytest
import torch
from pfn_repro.checkpoints import load, make_prior

from anytime_acq.inverse import eval as E
from anytime_acq.inverse.acq import log_ei
from anytime_acq.inverse.module import VARIANTS, InverseModule, ModuleConfig, propose, score, st_clamp
from anytime_acq.inverse.probes import h_schedule, stencil
from anytime_acq.inverse.states import Backbone
from anytime_acq.inverse.train import TrainConfig, train


@pytest.fixture(scope="module")
def bb() -> Backbone:
    pfn, _ = load("pfn_smoke")
    return Backbone(pfn)


def _ctx(bb: Backbone, B: int = 3, n: int = 10, d: int = 2, seed: int = 0):
    p = make_prior(x_dim=d, batch_size=B, seed=seed)
    X, Y, _, _ = p.sample_episode(n, 0)
    return bb.context(X, Y)


def test_probe_reproduces_pfn_forward(bb):
    ctx = _ctx(bb)
    xq = torch.rand(3, 7, 2)
    ref = bb.pfn(ctx.X, ctx.Y, xq, n_features=ctx.nf)
    pr = bb.probe(ctx, xq, layers=True)
    assert torch.allclose(pr.logits, ref, atol=1e-5)
    assert len(pr.layers) == bb.L and pr.final.shape == (3, 7, bb.d_model)
    _, hidden = bb.pfn(ctx.X, ctx.Y, xq, n_features=ctx.nf, return_hidden=True)
    for i in range(bb.L):
        assert torch.allclose(pr.layers[i], hidden[i][:, ctx.X.shape[1] :], atol=1e-5)


def test_log_ei_matches_closed_form_and_monte_carlo(bb):
    torch.manual_seed(0)
    logits = torch.randn(4, 5, bb.bd.num_bars) * 2
    inc = torch.tensor([0.05, 0.3, 0.6, 0.95])
    le = log_ei(bb.bd, logits, inc[:, None])
    ei = bb.bd.ei(logits, inc[:, None])
    assert torch.allclose(le.exp(), ei, rtol=1e-4, atol=1e-7)
    y = bb.bd.sample(logits, 200_000, generator=torch.Generator().manual_seed(1))
    mc = (inc[:, None, None] - y).clamp_min(0).mean(-1)
    assert torch.allclose(le.exp(), mc, rtol=0.03, atol=2e-4)


def test_log_ei_finite_below_resolution(bb):
    logits = torch.zeros(1, bb.bd.num_bars)
    logits[0, -1] = 50.0  # all mass in the top bin, incumbent near 0: EI underflows, LogEI does not
    le = log_ei(bb.bd, logits, torch.tensor([0.01]))
    assert torch.isfinite(le).all() and le.item() < -20


def test_stencil_one_sided_at_faces():
    x = torch.tensor([[0.0, 0.5], [1.0, 0.98]])
    pts, dp, dm = stencil(x, 0.05)
    assert pts.shape == (2, 5, 2)
    assert torch.equal(pts[:, 0], x)
    assert (pts >= 0).all() and (pts <= 1).all()
    assert torch.allclose(dp, torch.tensor([[0.05, 0.05], [0.0, 0.02]]))
    assert torch.allclose(dm, torch.tensor([[0.0, 0.05], [0.05, 0.05]]))
    hs = h_schedule(8)
    assert hs[0] == pytest.approx(0.1) and hs[-1] == pytest.approx(0.005) and hs == sorted(hs, reverse=True)


def test_clamp_reaches_faces_with_gradient():
    x = torch.tensor([0.3, 0.7], requires_grad=True)
    y = st_clamp(x + torch.tensor([-1.0, 2.0]))
    assert torch.equal(y, torch.tensor([0.0, 1.0]))
    y.sum().backward()
    assert x.grad is not None and torch.equal(x.grad, torch.ones(2))


def test_module_can_end_exactly_on_faces(bb):
    m = InverseModule(ModuleConfig(variant="B0", S=8), bb.d_model, bb.L)
    torch.nn.init.constant_(m.head.bias, 50.0)  # tanh saturates: +dx_s per step, more than enough
    ctx = _ctx(bb)
    x = m(bb, ctx, torch.rand(3, 4, 2))
    assert (x == 1.0).all()


def test_cost_counter(bb):
    ctx = _ctx(bb)
    bb.cost.fwd = 0
    with torch.no_grad():
        bb.probe(ctx, torch.rand(3, 5, 2))
    assert bb.cost.fwd == 15
    bb.cost.fwd = 0
    E.lbfgsb(bb, ctx, torch.rand(3, 2, 2), maxiter=3, ctx_chunk=3)
    # every function+gradient call costs 3 per point (6 points), plus one final scoring forward of 6 points
    assert bb.cost.fwd % 3 == 0 and bb.cost.fwd >= 3 * 6 + 6
    bb.cost.fwd = 0
    m = InverseModule(ModuleConfig(variant="B1", S=3), bb.d_model, bb.L)
    propose(m, bb, ctx, M=4)
    assert bb.cost.fwd == 3 * (4 * 3 * (2 * 2 + 1) + 4)  # contexts * (M * S * (2d+1) + M)
    bb.cost.fwd = 0
    m = InverseModule(ModuleConfig(variant="B1g", S=3), bb.d_model, bb.L)
    propose(m, bb, ctx, M=4)
    assert bb.cost.fwd == 3 * (4 * 3 * 3 + 4)  # one probe + its backward per start and step


@pytest.mark.parametrize("variant", VARIANTS)
def test_variants_run_and_backbone_gets_no_gradient(bb, variant):
    before = [p.clone() for p in bb.pfn.parameters()]
    m = InverseModule(ModuleConfig(variant=variant, S=2, width=32, heads=2), bb.d_model, bb.L)
    cfg = TrainConfig(steps=3, batch=4, M=3, ds=[1, 2], n_min=1, n_max=12, warmup=1, log_every=1)
    rows = []
    out = train(m, bb, cfg, seed=0, device="cpu", log=lambda r, s: rows.append(r))
    assert out["train/nan_steps"] == 0 and len(rows) == 3
    assert all(p.grad is None for p in bb.pfn.parameters())
    assert all(torch.equal(a, b) for a, b in zip(before, bb.pfn.parameters(), strict=True))
    assert any(p.grad is not None for p in m.parameters())
    ctx = _ctx(bb, d=2)
    x, a = propose(m, bb, ctx, M=3)
    assert x.shape == (3, 2) and torch.isfinite(a).all() and ((x >= 0) & (x <= 1)).all()


def test_training_improves_over_starts(bb):
    """A few dozen steps of B1 on d = 1 already beat the random starts' best LogEI."""
    torch.manual_seed(0)
    m = InverseModule(ModuleConfig(variant="B1", S=4, width=32, heads=2), bb.d_model, bb.L)
    cfg = TrainConfig(steps=60, batch=16, M=4, ds=[1], n_min=2, n_max=12, warmup=5, log_every=20, lr=3e-4)
    rows = []
    train(m, bb, cfg, seed=0, device="cpu", log=lambda r, s: rows.append(r))
    assert rows[-1]["train/best_logei"] > rows[-1]["train/start_best_logei"]


def test_baselines_and_reference(bb):
    ctx = _ctx(bb, B=2, n=8, d=2)
    xr, ar = E.multistart(bb, ctx, 256, 4, 50)
    xp, ap = E.probe_argmax(bb, ctx)
    assert (ar >= ap - 1e-4).all()  # the multi-start optimum is at least as good as the raw argmax
    g = E.polish(bb, ctx, xp, iters=5) - ap
    assert (g >= 0).all()
    assert torch.allclose(score(bb, ctx, xr[:, None])[:, 0], ar, atol=1e-5)
