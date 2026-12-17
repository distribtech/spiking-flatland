# Spiking Flatland

[Current results and next steps (українською)](NEXT.md)

A project described in `CONCEPT.md`: a 2D room seen through a
1D retina, and a bit-packed spiking network that learns with local three-factor
rules (STDP tags × one global dopamine value). Optional experiments cover
compressed spike replay, visual memory and curiosity.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install numpy "cupy-cuda12x[ctk]" fastapi "uvicorn[standard]" pytest
.venv/bin/python -m pytest -q          # includes the GPU-vs-reference bit-exactness test
```

CuPy compiles the CUDA kernels at runtime with NVRTC (no `nvcc` needed). The RTX 5090
works with the CUDA 12.9 runtime from the pip wheels.

## Run

```bash
# browser view: room, rays, trail, dopamine, spike raster, population metrics
.venv/bin/python -m sim.server --agents 256 --port 8811
# closed room with (blue) walls instead of the default wrap-around torus: add --walls
# start from a trained brain instead of a blank one (t7_lr10 learned in the walled room):
.venv/bin/python -m sim.server --agents 256 --port 8811 --walls --load runs/t7_lr10/brain.npz
# then open http://localhost:8811

# headless experiment, metrics every 500 steps to runs/NAME/metrics.csv, brain to brain.npz
.venv/bin/python scripts/run_experiment.py --steps 20000 --out runs/learn
.venv/bin/python scripts/run_experiment.py --steps 20000 --no-learn --out runs/frozen
# any config field: --set brain.lr_shift=10 --set base_forward=0.3

# check 3: hold a word neuron on and see which shapes agents look at
.venv/bin/python scripts/word_cue.py runs/learn/brain.npz
```

## Layout

| Path | What |
| --- | --- |
| `flatland/world.py` | NumPy world (reference): torus room (or walls with `wrap=False`), shapes, 64-ray retina, wheels, energy |
| `flatland/world_gpu.py` | Same world as CUDA kernels, one thread per agent / ray |
| `brain/topology.py` | Layers, projections, integer hash, connection rule, config |
| `brain/ref.py` | NumPy reference brain (materializes every synapse; small nets only) |
| `brain/gpu.py` | CUDA brain: spikes in 64-bit words, 4-bit weights as bit planes, sources from a hash |
| `sim/runner.py` | Sensory encoding, motor readout, hypothalamus → dopamine, metrics |
| `sim/server.py`, `web/index.html` | Browser view |
| `scripts/` | Experiments |
| `tests/` | World tests, GPU = reference bit-exactness tests |

## How the network computes

* **Neurons**: integer leaky integrate-and-fire. `v += I - (v >> 3)`, spike when `v >= thr`,
  reset to 0, 2-tick refractory period. 10 ticks per world step.
* **Inputs**: 64 rays × (R, G, B, nearness) + 24 word neurons + 40 hunger neurons, each a
  first-order sigma-delta modulator (value = spike density).
* **Synapses**: 256 per neuron in 4 chunks of 64. A chunk's 64 presynaptic spike bits are
  gathered into one word `G`; with weight bit planes `P0..P3` and the inhibitory-source mask
  `M`, the input is `Σq 2^q (popc(G & ~M & Pq) − 2·popc(G & M & Pq))`.
* **Connections are not stored**: synapse `k` of neuron `gid` connects to
  `hash(gid·S + k)` mapped into its projection (local around the topographic position, or
  global). Only 4-bit weights are stored: 0.5 KB per neuron.
* **Layers** (per agent): rays 256 → h1 2048 ↔ h2 2048 → motor 256; 20 % inhibitory.
  Motor = four populations (forward, back, left, right).
  `forward = 0.25 + 2·(F − B)/(F + B + 1)`, `turn = 2·(L − R)/(L + R + 1)`.
  The 0.25 is an innate forward drive.
* **Homeostasis**: each neuron moves its threshold multiplicatively toward a 3 % firing rate.

## How it learns

1. **Tags (STDP)**: every neuron has a trace (`+32` per spike, `−1/8` per tick). On a post
   spike each excitatory synapse adds the presynaptic trace (LTP). On each presynaptic spike
   it subtracts a constant equal to the LTP expected at the target rate (`ltd_mode="rate"`),
   so a tag measures *pre × (post − its usual rate)*. Tags halve each world step.
2. **Hypothalamus**: two fixed integrate-and-fire neurons read energy changes. A food gain
   gives "good" (up to +127), a poison loss or a bump gives "bad". Slow energy drain stays
   below threshold.
3. **Dopamine**: one value per agent, broadcast to all of its synapses: the hypothalamus
   output minus its own running average (a reward prediction error).
4. **Weight change**: `Δw = dopamine × tag >> lr_shift` with stochastic rounding, clipped to
   0..15. In a shared brain the sum runs over all agents and the shift grows by log2(agents).
   Changes inside each 64-synapse chunk are centered (heterosynaptic balance), so learning
   redistributes weight and does not inflate or drain the network.
