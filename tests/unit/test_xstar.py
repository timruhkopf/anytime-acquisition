"""Forward x* sampler (experimental/xstar/): the handoff's required tests (§4.4) and ground-truth checks."""

import math

import pytest
import torch
from pfn_repro.checkpoints import load

from anytime_acq.experimental.xstar.bank import build, chunk_prior, draw_context, truth
from anytime_acq.experimental.xstar.expert import Expert, ExpertSpec, joint_velocity
from anytime_acq.experimental.xstar.flow import TrainSpec, push_target, sample, train
from anytime_acq.experimental.xstar.gt import GTSpec, optimize, raw, reference_spec
from anytime_acq.experimental.xstar.metrics import (
    coverage_dev,
    log10_volume,
    rank_ecdf_dev,
    reliability,
    sbc_ranks,
    tarp_f,
)
from anytime_acq.experimental.xstar.states import context_states, logits_from_states

torch.set_grad_enabled(True)


@pytest.fixture(scope="module")
def pfn():
    return load("pfn_smoke")[0].eval()


def _ctx(d: int = 2, B: int = 3, n: int = 7, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(B, n, d, generator=g), torch.rand(B, n, generator=g)


def test_states_reproduce_backbone_predictions(pfn):
    X, Y = _ctx()
    xt = torch.rand(3, 5, 2)
    H = context_states(pfn, X, Y)
    assert len(H) == len(pfn.blocks) and H[0].shape == (3, 7, pfn.blocks[0].attn.q_proj.in_features)
    nf = torch.full((3,), 2)
    with torch.no_grad():
        ref = pfn(X, Y, xt, n_features=nf)
    assert torch.equal(logits_from_states(pfn, H, xt), ref) or torch.allclose(
        logits_from_states(pfn, H, xt), ref, atol=1e-6, rtol=0
    )


def test_states_are_the_backbones_kv_input(pfn):
    X, Y = _ctx()
    H = context_states(pfn, X, Y)
    kv = pfn.context_kv(X, Y, n_features=torch.full((3,), 2))
    for blk, h, (k, v) in zip(pfn.blocks, H, kv, strict=True):
        assert torch.equal(blk.attn.k_proj(h), k) and torch.equal(blk.attn.v_proj(h), v)


def _expert(pfn, init=True):
    torch.manual_seed(0)
    e = Expert(pfn, ExpertSpec(width=32, init_from_backbone=init))
    with torch.no_grad():  # the zero-initialized head would make every velocity 0
        e.head.weight.normal_()
    return e


def test_cache_equals_joint_forward(pfn):
    e = _expert(pfn)
    X, Y = _ctx()
    H = context_states(pfn, X, Y)
    z, tau = torch.randn(3, 4, 2), torch.rand(3, 4)
    with torch.no_grad():
        a = e(e.memory(H), z, tau)
        b = joint_velocity(e, H, z, tau)
    assert torch.allclose(a, b, atol=1e-5, rtol=1e-5)


def test_candidate_independence(pfn):
    e = _expert(pfn)
    X, Y = _ctx()
    mem = e.memory(context_states(pfn, X, Y))
    z, tau = torch.randn(3, 4, 2), torch.rand(3, 4)
    z2 = z.clone()
    z2[:, 1] += 3.0
    with torch.no_grad():
        a, b = e(mem, z, tau), e(mem, z2, tau)
    assert torch.equal(a[:, 0], b[:, 0]) and torch.equal(a[:, 2:], b[:, 2:])
    assert not torch.equal(a[:, 1], b[:, 1])


def test_stop_gradient(pfn):
    e = _expert(pfn)
    X, Y = _ctx()
    H = context_states(pfn, X, Y)
    v = e(e.memory(H), torch.randn(3, 2, 2), torch.rand(3, 2))
    v.pow(2).mean().backward()
    assert all(p.grad is None for p in pfn.parameters())
    assert any(p.grad is not None for p in e.parameters())


def test_context_isolation(pfn):
    e = _expert(pfn)
    X, Y = _ctx()
    xt = torch.rand(3, 5, 2)
    H0 = [h.clone() for h in context_states(pfn, X, Y)]
    p0 = logits_from_states(pfn, H0, xt)
    for q in (1, 6):
        with torch.no_grad():
            e(e.memory(context_states(pfn, X, Y)), torch.randn(3, q, 2), torch.rand(3, q))
        H1 = context_states(pfn, X, Y)
        assert all(torch.equal(a, b) for a, b in zip(H0, H1, strict=True))
        assert torch.equal(logits_from_states(pfn, H1, xt), p0)


def test_init_from_backbone(pfn):
    e = _expert(pfn, init=True)
    for lay, blk in zip(e.layers, pfn.blocks, strict=True):
        assert torch.equal(lay.k_c.weight, blk.attn.k_proj.weight) and torch.equal(lay.v_c.bias, blk.attn.v_proj.bias)
        assert lay.k_c.weight.requires_grad  # a trainable copy, not the backbone's tensor
        assert lay.k_c.weight.data_ptr() != blk.attn.k_proj.weight.data_ptr()


def test_push_out_clamp_round_trip():
    g = torch.Generator().manual_seed(0)
    x = torch.tensor([[0.0, 0.3, 1.0], [1.0, 0.0, 0.7]])
    lo, hi = x == 0, x == 1
    rel = torch.tensor([[True, True, True], [True, True, False]])
    t = push_target(x, rel, lo, hi, 16, 0.02, g)
    assert (t[:, :, 0][lo[:, 0]] < 0).all() and (t[0, :, 2] > 1).all()
    assert torch.equal(t[0, :, 1], torch.full((16,), 0.3))
    back = t.clamp(0, 1)
    assert torch.equal(back[0], x[0].expand(16, 3)) and torch.equal(back[1, :, :2], x[1, :2].expand(16, 2))
    assert t[1, :, 2].std() > 0.1  # irrelevant: uniform, not the label
    t0 = push_target(x, rel, lo, hi, 4, 0.0, g)  # push-out off: exactly the atoms
    assert torch.equal(t0[0], x[0].expand(4, 3))


def _gauss_posterior(n_i: int, S: int, d: int, scale: float, g: torch.Generator):
    """Toy conditional Gaussian: theta ~ N(0, 1), y = theta + N(0, 1) -> theta | y ~ N(y / 2, 1 / 2)."""
    th = torch.randn(n_i, d, generator=g)
    y = th + torch.randn(n_i, d, generator=g)
    s = y[:, None] / 2 + scale * math.sqrt(0.5) * torch.randn(n_i, S, d, generator=g)
    return s, th


def test_sbc_tarp_on_known_posterior():
    g = torch.Generator().manual_seed(1)
    S = 99
    s, th = _gauss_posterior(4000, S, 3, 1.0, g)
    assert rank_ecdf_dev(sbc_ranks(s, th, g), S) < 0.03
    assert coverage_dev(tarp_f(s, th, g)) < 0.04
    s, th = _gauss_posterior(4000, S, 3, 0.5, g)  # overconfident: both must flag it
    assert rank_ecdf_dev(sbc_ranks(s, th, g), S) > 0.08
    assert coverage_dev(tarp_f(s, th, g)) > 0.08


def test_sbc_ties_at_atoms():
    """A calibrated sampler with point masses (both truth and samples clamped) still gives uniform ranks."""
    g = torch.Generator().manual_seed(2)
    S = 63
    s, th = _gauss_posterior(6000, S, 2, 1.0, g)
    s, th = s.clamp(-0.5, 0.5), th.clamp(-0.5, 0.5)
    assert rank_ecdf_dev(sbc_ranks(s, th, g), S) < 0.03
    assert coverage_dev(tarp_f(s, th, g)) < 0.04


def test_reliability_and_volume():
    p = torch.rand(20000, generator=torch.Generator().manual_seed(3))
    o = (torch.rand(20000, generator=torch.Generator().manual_seed(4)) < p).double()
    assert reliability(p, o)[1] < 0.03
    assert reliability(p, 1 - o)[1] > 0.5
    ref = torch.arange(100.0)[None]
    lv = log10_volume(torch.tensor([[0.0, 9.5, 1000.0]]), ref)
    assert torch.allclose(lv, torch.log10(torch.tensor([[0.01, 0.10, 1.0]], dtype=torch.float64)))


def test_gt_optimizer_and_pins():
    prior = chunk_prior("holdout", 1, 0, 4, "cpu")
    res = optimize(prior, GTSpec(n_pool=256, n_starts=8, steps=50))
    grid = torch.linspace(0, 1, 20001)[None, :, None].expand(4, -1, -1)
    gmin = raw(prior, grid).min(1).values
    assert (res.f <= gmin + 1e-4 * (res.f_med - gmin).abs()).all()
    assert (
        torch.equal(res.pinned_lo, (res.x == 0) & res.relevant)
        or (res.pinned_lo == (res.x <= 1e-6) & res.relevant).all()
    )
    assert reference_spec(2).n_pool == 2**16 and reference_spec(4).n_pool == 2**18


def test_truth_uniform_on_irrelevant():
    g = torch.Generator().manual_seed(5)
    x = torch.full((5000, 2), 0.25)
    rel = torch.tensor([True, False]).expand(5000, 2)
    t = truth(x, rel, g)
    assert torch.equal(t[:, 0], x[:, 0]) and abs(float(t[:, 1].mean()) - 0.5) < 0.02


def test_train_and_sample_smoke(pfn):
    """A few steps on a tiny bank run end to end; samples lie in the box with exact atoms possible."""
    bank = build("train", [2], 2, 4, GTSpec(n_pool=64, n_starts=4, steps=5), "cpu")
    e = Expert(pfn, ExpertSpec(width=32))
    ema, hist = train(
        pfn, e, bank, TrainSpec(steps=6, K=2, warmup=2, n_max=10, log_every=3, bf16=False, ds=[2]), "cpu", seed=0
    )
    assert len(hist) == 2 and all(math.isfinite(h["loss"]) for h in hist)
    prior = bank.prior(2, 0, "cpu")
    X, Y = draw_context(prior, 5, torch.Generator().manual_seed(0))
    xs = sample(ema, ema.memory(context_states(pfn, X, Y)), 7, 2, torch.Generator().manual_seed(1), steps=3)
    assert xs.shape == (4, 7, 2) and (xs >= 0).all() and (xs <= 1).all()
