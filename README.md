# SATTVA ⚛ 
Semantic Attractor Training of Transforming Vector Associations

SATTVA is a new type of AI engine. This research project explores how to build an **Attractor-based Understanding Machine (AUM)**: a system whose core representations are stable, semantic attractors in a dynamical state space rather than just token sequences. Most existing AI models gather a huge amount of statistics from training materials and guess the next most likely word.

The working hypothesis: if semantic vectors are trained so that their associations form stable attractors, then meaning, memory, and (eventually) agency can emerge from the geometry and dynamics of those attractors. In practical terms, this means that the form of connected concepts creates a geometry of neurons. When similar geometries are present, they resonate and form association. The more resonance locally, the farther it reaches. This allows two main advantages that are new. First, is that out of many, many connections many concepts can occupy the same space with patterns emerging as needed. Second, distant resonance can give rise to true creativity and perhaps imagination.

## What SATTVA means

SATTVA is both a name and an acronym:

- **S**emantic — representations live in meaning-bearing vector spaces (embeddings).
- **A**ttractor — “concepts” are stable regions/sets in state space that trajectories converge toward.
- **T**raining — we will learn parameters so attractors become useful, not just hand-constructed.
- **T**ransforming — associations change with experience; the system’s landscape is plastic.
- **V**ector — the substrate is vectors (not symbols), at least at the lowest layer.
- **A**ssociations — learning is about shaping how vectors influence and recall one another (content-addressable behavior).

## Why this could matter

- Opens a path to AI systems that **understand** via stable semantic structures, not just pattern matching over text.
- Provides a concrete playground for studying how meaning and memory can emerge from attractor dynamics instead of hand-designed symbols.
- Could inform architectures that are more robust and interpretable because their internal states live in an explicit attractor landscape (basins, stability, transitions).

## Architecture sketch

A minimal SATTVA loop looks like:

- **Encode**: convert an input cue (word/image/features) into a semantic state vector.
- **Settle**: evolve that state through a recurrent dynamical core until it approaches an attractor (a stable semantic state).
- **Read out**: interpret the settled state as a concept, memory, prediction, or action proposal.
- **Train**: adjust the core so the right attractors form and the right transitions occur (e.g., from partial cues to full memories).

## Roadmap

- **Phase 0 — Documentation spine**: keep README + `theory/overview.md` accurate and minimal while the core concepts stabilize.
- **Phase 1 — Toy loop (in progress)**: semantic cue → attractor core → settled state → interpretation, using small hand-built vector sets.
- **Phase 2 — First training objective**: introduce a small task and learn parameters so the system reliably settles into the right semantic attractors (and avoids collapsing to trivial states).
- **Phase 3 — Scaled semantics**: swap toy vectors for real embeddings and expand tasks (association, recall, composition).
- **Phase 4 — Toward agency**: add action proposals and simple environment feedback so attractor dynamics participate in decision-making, not just recall.

## What’s in this repo

- `theory/overview.md`: a concise conceptual overview (attractors + semantic vectors).
- `src/sattva/`: early code primitives (semantic space + attractor core).
- `experiments/`: runnable toys and probes.

## Licensing

Source code in this repository is licensed under the PolyForm Noncommercial License 1.0.0; see [LICENSE](LICENSE). The required notice is: Copyright (c) 2026 Om Design.

Documentation, research notes, images, and other project materials are licensed under CC BY-NC 4.0; see [MATERIALS-LICENSE.md](MATERIALS-LICENSE.md). Attribute them to Om Design and SATTVA, and indicate changes when adapting them. Commercial use is not permitted by these licenses; separate permission from Om Design is required.

The proprietary advanced engine mentioned below is not included in this repository and is not covered by these licenses. Third-party materials identified as such remain under their own terms.

## Current status

The actual advanced engine is proprietary. Contact us for access. Training, myelenation, semantic wells, self pruning and resonance across domains are all working extremely well. SATTVA promises to be an extremely effective tool.

## Getting started

- Read `theory/overview.md`.
- Run the toy experiment: `python experiments/attractor_toy/toy_attractor.py`.

This is early-stage and experimental; everything here is subject to change as the theory and simulations get sharper.


## December 2026 research checkpoint

[Resident resonance core 0.1 and developmental record](research/2026-12-14-resident-resonance/README.md) documents the hardware-independent research prototype, its verified source and tests, numerical economy benchmarks, geometric replay, conceptual-change provenance, and open architectural questions. This is a separate experimental lineage, not a release or verification of the proprietary advanced engine. Development is paused at this checkpoint.
