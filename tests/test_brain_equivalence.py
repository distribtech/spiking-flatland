"""The CUDA brain must reproduce the numpy reference bit for bit."""
import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from brain.gpu import GPUBrain
from brain.ref import RefBrain
from brain.topology import BrainConfig, Projection, Layer, Topology, pack_bits, unpack_bits


def small_layers():
    return [
        Layer("rays", 64, "input"),
        Layer("context", 16, "input"),
        Layer("h1", 160, inh_every=5, noise_p=3000, noise_amp=24, inputs=[
            Projection("rays", 64, 100), Projection("context", 16), Projection("h1", 32, 50), Projection("h2", 16, 50)]),
        Layer("h2", 96, inh_every=4, noise_p=3000, noise_amp=24, inputs=[
            Projection("h1", 80, 100), Projection("h2", 48, 80)]),
        Layer("motor", 40, inh_every=5, noise_p=5000, noise_amp=40, inputs=[
            Projection("h2", 64), Projection("rays", 32), Projection("motor", 32)]),
    ]


def assert_same(ref, gpu):
    st = gpu.state()
    for k in ("w", "v", "refr", "thr", "hacc", "trace", "acc", "tag", "spk"):
        a, b = getattr(ref, k), st[k]
        assert a.shape == b.shape, k
        assert np.array_equal(a, b), f"{k}: {np.sum(a != b)} of {a.size} differ"


def test_pack_roundtrip():
    rng = np.random.RandomState(0)
    b = rng.rand(3, 200) < 0.3
    assert np.array_equal(unpack_bits(pack_bits(b), 200), b)
    w = pack_bits(np.eye(70, dtype=bool)[5])
    assert int(w[0]) == 1 << 5


def test_src_table_ranges():
    cfg = BrainConfig(layers=small_layers(), syn=128)
    topo = Topology(cfg)
    src = topo.src_table()
    assert src.min() >= 0 and src.max() < topo.n_all
    # first 64 synapses of h1 come from rays, next 16 from context
    j0 = topo.start["h1"] - topo.n_in
    assert np.all(src[j0:j0 + 160, :64] < 64)
    assert np.all((src[j0:j0 + 160, 64:80] >= 64) & (src[j0:j0 + 160, 64:80] < 80))


@pytest.mark.parametrize("shared,balance,ltd_mode,soft", [(True, True, "rate", True), (False, True, "rate", True),
                                                         (True, False, "trace", False), (False, True, "trace", False)])
def test_gpu_matches_reference(shared, balance, ltd_mode, soft):
    A = 4
    cfg = BrainConfig(layers=small_layers(), syn=128, shared=shared, balance=balance, ltd_mode=ltd_mode, soft_bounds=soft, ticks_per_step=5,
                      homeo_h=1024 * 2, lr_shift=8, thr_init=20, seed=7)
    topo = Topology(cfg)
    ref, gpu = RefBrain(cfg, A, topo), GPUBrain(cfg, A, topo)
    assert_same(ref, gpu)
    rng = np.random.RandomState(1)
    total_spikes = 0
    for step in range(12):
        inp = rng.randint(0, 256, size=(A, topo.n_in)).astype(np.int32)
        c_ref, r_ref = ref.run_step(inp, record=1)
        c_gpu, r_gpu = gpu.run_step(cp.asarray(inp), record=1)
        assert np.array_equal(c_ref, c_gpu.get())
        assert np.array_equal(r_ref, unpack_bits(r_gpu.get(), topo.n_all))
        assert np.array_equal(ref.counts, gpu.counts.get())
        total_spikes += int(ref.spk.sum())
        dop = rng.randint(-100, 101, size=A).astype(np.int32) * (rng.rand(A) < 0.6)
        ref.learn(dop)
        gpu.learn(cp.asarray(dop))
        assert_same(ref, gpu)
    assert total_spikes > 0
    assert np.any(ref.w != topo.init_state(A)["w"]), "learning never changed a weight"


def test_replay_changes_weights_but_preserves_waking_state():
    cfg = BrainConfig(layers=small_layers(), syn=128, ticks_per_step=5, lr_shift=8, seed=3)
    ref = RefBrain(cfg, 4)
    gpu = GPUBrain(cfg, 4)
    rng = np.random.default_rng(2)
    inputs = rng.integers(0, 256, size=(4, ref.topo.n_in), dtype=np.int32)
    ref.run_step(inputs)
    gpu.run_step(cp.asarray(inputs))
    before = ref.state()
    counts = ref.counts.copy()
    frames = rng.random((17, 4, ref.topo.n_all)) < 0.15
    dopamine = np.array([127, -93, 0, 80], np.int32)
    ref.replay(frames, dopamine)
    gpu.replay(cp.asarray(pack_bits(frames)), cp.asarray(dopamine))
    assert_same(ref, gpu)
    assert np.any(ref.w != before["w"])
    for key in before.keys() - {"w"}:
        np.testing.assert_array_equal(getattr(ref, key), before[key])
    np.testing.assert_array_equal(gpu.counts.get(), counts)
    assert gpu.tick_count == ref.tick_count == cfg.ticks_per_step
    assert ref.step_count == gpu.step_count == 1
