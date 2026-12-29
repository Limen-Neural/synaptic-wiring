# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- `SynapticMesh::propagate` and `SynapticMesh::propagate_into` now return an error
  if adding a synaptic weight would make a queued current non-finite, including
  currents scheduled for future delivery. On this error, pending deliveries,
  tick counters, and any caller-provided output buffer stay unchanged. Callers
  that assumed propagation with finite weights always succeeds must handle the
  error and adjust weights or spike inputs before retrying.

## [0.5.0] - 2026-11-24

### Migrating from 0.3.x

0.5.0 wraps the router's bare `f32` / `usize` arguments in newtypes to keep
`router.rs` under CodeScene's primitive-obsession threshold (LIM-1490). The
migration is mechanical: each affected call site fails to compile until the
value is wrapped, and the `From` impls added in the same release (LIM-1554)
reduce most fixes to a trailing `.into()`.

All three newtypes are exported from the crate root:

```rust
use synaptic_wiring::{ChannelIndex, ModulationGain, NeuromodNeuron, SynapticDrive};
```

#### `NeuromodNeuron::integrate`

`integrate(stimulus: f32)` now takes `SynapticDrive`:

```rust
// 0.3.x
neuron.integrate(0.5);

// 0.5.0
neuron.integrate(SynapticDrive { stimulus: 0.5 });
// or, via From<f32>:
neuron.integrate(0.5_f32.into());
```

#### `set_gain` and `ChannelRouter::set_global_gain`

`NeuromodNeuron::set_gain` and `ChannelRouter::set_global_gain` now take
`ModulationGain`:

```rust
// 0.3.x
neuron.set_gain(1.5);
router.set_global_gain(1.5);

// 0.5.0
neuron.set_gain(ModulationGain { value: 1.5 });
router.set_global_gain(ModulationGain { value: 1.5 });
// or, via From<f32>:
neuron.set_gain(1.5_f32.into());
router.set_global_gain(1.5_f32.into());
```

#### `RoutingDecision::is_active`

`is_active(channel: usize)` now takes `ChannelIndex`:

```rust
// 0.3.x
if decision.is_active(3) { /* ... */ }

// 0.5.0
if decision.is_active(ChannelIndex(3)) { /* ... */ }
// or, via From<usize>:
if decision.is_active(3_usize.into()) { /* ... */ }
```

#### Unchanged APIs

`ChannelRouter::route`, `route_modulated`, and `apply_feedback` keep their
primitive signatures — `apply_feedback(channel_idx: usize, reward: f32)` in
particular is *not* wrapped. `RoutingDecision::active_channels` also stays
`Vec<usize>`; only the `is_active` argument changed.

The wrappers add no validation: `.into()` and the struct literals carry the
same `f32` / `usize` value through unchanged, and saved router checkpoints
need no state migration.

#### `TopologyConfig`, `ConnectionModel`, and `MeshError`

`TopologyConfig` gained a `model: ConnectionModel` field (#101, LIM-1560).
Exhaustive struct literals must either name the field or use the spread:

```rust
// 0.3.x
let config = TopologyConfig {
    neuron_count: 64,
    inhibitory_fraction: 0.2,
    max_delay: 8,
    sparsity_threshold: 0.01,
};

// 0.5.0 — keep the existing fields, add `model`
let config = TopologyConfig {
    neuron_count: 64,
    inhibitory_fraction: 0.2,
    max_delay: 8,
    sparsity_threshold: 0.01,
    model: ConnectionModel::SmallWorld { k: 4, beta: 0.1 },
};
// or spread an existing config:
let config = TopologyConfig {
    model: ConnectionModel::SmallWorld { k: 4, beta: 0.1 },
    ..config
};
```

Configs serialized as JSON (or another self-describing format) before this
change still deserialize — `#[serde(default)]` fills `model` with
`Uniform { p: 0.05 }`. Positional binary formats such as postcard do not
load pre-change configurations.

`ConnectionModel` is now `#[non_exhaustive]`, so downstream `match`
expressions need a wildcard arm. `MeshError` gained the `UnsupportedModel`
variant; exhaustive `match`es on the error enum need the new arm or a
wildcard.

### Added

- **`DelayModel` wired into the generators**: `generate_random_with_model`,
  `generate_small_world_with_model`, `generate_scale_free_with_model` and
  `generate_layered_with_model` take a `&DelayModel` instead of a raw
  `max_delay: u16`, and `topology::assign_delays_from_model` rewrites
  descriptor delays from one. `UniformRandom` stays deterministic (index
  hash, no RNG) and spreads over `[min_delay, max_delay]`; the generators
  reject `DistanceProportional` (no positions) with
  `MeshError::UnsupportedModel` and `min_delay > max_delay` with
  `MeshError::InvalidConfig`. The legacy generators keep their signatures
  and output (every existing topology digest is unchanged): their
  `max_delay = 0` maps to `Fixed { delay: 0 }`, anything else to
  `UniformRandom { min_delay: 1, max_delay }`. `assign_delays` is unchanged;
  for `max_delay >= 1` it equals `assign_delays_from_model` with
  `DistanceProportional { speed, min_delay: 1, max_delay }`, which uses
  positions when given and the same index spread otherwise (#100, LIM-1559).

- **`no_std` support**: new `std` (default) and `alloc` features. Build with
  `default-features = false, features = ["alloc"]` for embedded and WASM
  targets that have an allocator but no `std`. `alloc` pulls in `libm` for
  the generators' `round` / `sqrt` / `powf`; the default `std` build gains no
  dependency. `serde` and `sha2` now use `default-features = false` and
  forward `std` / `alloc`. `MeshError` implements `core::error::Error`
  (the same trait as `std::error::Error`). CI builds the `alloc`
  configuration for `thumbv7em-none-eabihf` and `wasm32v1-none`, on the dev
  toolchain and the MSRV (#102, LIM-1561).

- **Examples**: `examples/mesh_with_router.rs` builds a layered graph, wraps
  it in `SynapticMesh`, and feeds each tick's output-layer currents to a
  `ChannelRouter` plus one `NeuromodNeuron` per channel. Run it with
  `cargo run --example mesh_with_router`. The README links it from
  [Where to start](README.md#where-to-start). The file ships in the
  published crate: `examples/*.rs` is on the package allowlist and is not
  listed in the `Cargo.toml` `exclude` set (LIM-1562).
- **Router**: `From<f32>` for `SynapticDrive` and `ModulationGain`, and
  `From<usize>` for `ChannelIndex`, so the newtype callsites can stay terse:
  `set_gain(1.5_f32.into())`, `integrate(0.5_f32.into())`,
  `is_active(3_usize.into())`. Purely additive — the newtypes remain distinct
  types at the API boundary (LIM-1554).
- **Topology**: `SynapticGraph::mean_out_degree() -> f64` and
  `SynapticGraph::density() -> f64` for checking a generated graph before
  running a simulation, without going through `to_gpu_arrays`. Both come
  from the neuron and synapse counts the graph already holds, add no
  storage and do not allocate. A graph with no neurons reports `0.0` for
  both. `density` divides by `N²`, self-connections included, so it matches
  `1.0 - sparsity()` up to `sparsity()`'s `f32` precision (and while
  `sparsity()`'s `usize` square does not overflow, i.e. up to 65,535 neurons
  on 32-bit targets; `density` squares in `f64`). `neuron_count` and
  `synapse_count` (already public) now have rustdoc examples (#98, LIM-1557).
- **Topology**: `generate_from_config(&TopologyConfig) -> Result<SynapticGraph>`
  in `topology` dispatches on the new `TopologyConfig.model: ConnectionModel`
  field to the matching generator — `Uniform` → `generate_random`,
  `SmallWorld` → `generate_small_world`, `ScaleFree` → `generate_scale_free`,
  `Layered` → `generate_layered` (after checking `layer_sizes` sums to
  `neuron_count`, else `MeshError::InvalidConfig`). `DistanceDependent` has no
  generator — it needs neuron positions `TopologyConfig` does not carry — and
  returns the new `MeshError::UnsupportedModel`, as does any future variant
  under `ConnectionModel`'s new `#[non_exhaustive]`. `model` is
  `#[serde(default)]`, so configurations serialized as JSON before this
  change load as `Uniform { p: 0.05 }`, matching
  `TopologyConfig::default()`.
  `sparsity_threshold` remains unconsumed (#101, LIM-1560).
- **Topology**: `SynapticGraph::outgoing_synapses(neuron_id)` iterates one
  neuron's outgoing synapses as `SynapseDescriptor`s, built on the fly from
  the CSR edge arrays without allocating. Descriptor `weight` is the
  non-negative magnitude, so the output feeds straight back into
  `from_descriptors`. Unconnected and out-of-range neurons yield an empty
  iterator instead of panicking. The existing tuple-returning `outgoing`
  is unchanged and now documents that it panics on an out-of-range source
  (#99, LIM-1558).

### Deprecated

- **Topology**: `SynapticGraph::mean_degree() -> f32` and
  `SynapticMesh::mean_degree() -> f32` duplicate the new
  `SynapticGraph::mean_out_degree() -> f64`. Migrate `graph.mean_degree()` to
  `graph.mean_out_degree()` and `mesh.mean_degree()` to
  `mesh.graph().mean_out_degree()` (LIM-1557).

### Changed

- **Features**: `default-features = false` without `alloc` is now a
  compile error instead of a no-op (the crate previously had no features).
  Add `features = ["alloc"]` to keep building (LIM-1561).

- **MSRV**: `Cargo.toml` `rust-version` lowered from **1.98.1** (the 0.3.0
  requirement; it went to 1.99.0 mid-cycle before the lowering) to the
  measured **1.85** (edition 2024 floor) now that the code no longer needs
  newer std APIs — `std::f64::consts::GOLDEN_RATIO` (1.94) became a local
  const and `usize::is_multiple_of` (1.87) became `k % 2 != 0`. The dev
  toolchain stays pinned at **1.100.0** (`rust-toolchain.toml`, CI,
  coverage); `rust-version` and the toolchain pin are now allowed to
  differ, enforced by a rewritten pin rule in REVIEW.md and a dedicated
  `msrv` CI job that builds and tests on `rust-version` (LIM-1573, #106;
  sweep Limen-Neural/neuromod#214).
- **Toolchain**: Rust dev/CI pin raised from **1.98.1** to **1.99.0**
  mid-cycle, then to **1.100.0** for this release, across
  `rust-toolchain.toml`, CI (toolchain install, packaging, and
  `cargo-deny`), coverage workflow, `.devin/blueprint.yaml`, and the
  REVIEW/CLAUDE pin docs (LIM-1516, LIM-1615). `Cargo.toml`
  `rust-version` is governed by the MSRV entry above.
- **Packaging**: `exclude` entries sorted for easier diff review (LIM-1516).
- **Router**: `NeuromodNeuron::integrate` takes `SynapticDrive`,
  `set_gain` / `ChannelRouter::set_global_gain` take `ModulationGain`, and
  `RoutingDecision::is_active` takes `ChannelIndex`. These replace bare
  `f32` / `usize` arguments that kept `router.rs` over CodeScene's primitive
  obsession threshold (LIM-1490).
  Callers must import the wrappers from the crate root and migrate
  `integrate(x)` to `integrate(SynapticDrive { stimulus: x })`,
  `set_gain(x)` / `set_global_gain(x)` to the corresponding call with
  `ModulationGain { value: x }`, and `is_active(i)` to
  `is_active(ChannelIndex(i))`.
- **Router**: a zero baseline weight no longer steps toward the negative
  plasticity clamp when `plasticity_potentiate` is non-finite. The amplified
  target is `0 * ±inf` (NaN); both sign checks fail, so the weight now stays
  put. With nonzero `plasticity_speed`, finite amplified targets still move
  restored nonzero weights toward a zero baseline. Idle weights remain
  clamped to `[-1.5, 2.0]` even when decay is zero or they match their baselines.
  Effective thresholds keep the pre-extraction product grouping
  `baseline * (baseline_stress * fatigue_amplification) * dopamine_factor`
  so near-threshold firing stays bit-identical (LIM-1490).

## [0.3.0] - 2026-09-16

`0.3.0` is the first crates.io release, published under the canonical crate
name `synaptic-wiring` (renamed from `synaptic-mesh`; see Changed below).
Nothing before it reached a registry: `v0.1.0` is a git tag plus a GitHub
Release only, and `0.2.0` is git history only (never tagged, never
published). Packaging, docs, and the propagate contract below are aimed at
general SNN users depending on the crate without any Limen context.

### Added

- **Router**: `RouterConfig::validate` and `ChannelRouter::try_with_config`
  reject non-finite parameters, out-of-range rates, zero `routing_timesteps`,
  and channel counts outside `1..=MAX_ROUTER_CHANNELS` (1024). `routing_timesteps`
  is capped at `MAX_ROUTING_TIMESTEPS` (4096). Validation runs before the dense weight tables are allocated. `ChannelRouter`
  deserialization uses the same checks plus neuron / fatigue / baseline
  shape agreement. Missing `config` / `channel_fatigue` / `baseline_weights`
  on legacy snapshots are still filled in (issue LIM-1228).
- **Errors**: `MeshError::InvalidRouterConfig { field, reason }` so
  constructor and serde paths share a matchable field category.
- **Topology digest**: `SynapticGraph::topology_digest` / `SynapticMesh::topology_digest`
  return a printable, schema-versioned SHA-256 of the canonical logical graph
  (neuron count, sorted edges, IEEE weight bit patterns, delay, polarity).
  Insertion order, host endianness, and serde formatting do not affect the
  value. IEEE `+0.0` / `-0.0` are hashed as distinct bit patterns; NaN/Inf
  never appear because graph construction already rejects them
  (LIM-1219).
- **Mesh**: `SynapticMesh::propagate_into` and `propagate_graded_into` write
  this tick's currents into a caller-owned `&mut [f32]`. The allocating
  `propagate` / `propagate_graded` methods remain as source-compatible
  wrappers. Wrong-sized or non-finite input is rejected before tick, delay
  buffer, or output mutation. After `new()`, a successful reuse-path tick
  performs no heap allocations (issue LIM-1222).
- **Delay buffer**: `SpikeDelayBuffer::drain_current_tick_into` drains into
  a caller-owned buffer; the allocating drain is a wrapper around it.
- **Benches**: Criterion cases for 16 / 256 / 4096 neurons with short and
  long delays, comparing allocating vs caller-buffer propagation.
- **Tests**: `tests/checkpoint_resume/` — seeded property/fuzz coverage that a
  restored `SynapticMesh` continues tick-for-tick identically to the live mesh
  with spikes in flight (currents, tick, queued deliveries). Covers generated
  graphs, signed weights, empty ticks, max-delay capacity, checkpoint-before-
  delivery, JSON plus postcard restore, persisted regression seeds, and a
  documented ignored nightly profile (`CHECKPOINT_RESUME_CASES`).
  Invalid checkpoints stay rejected by the existing load-path tests rather
  than being normalized here (LIM-1223).
- **CI**: Codecov coverage workflow (`.github/workflows/coverage.yml`)
  uploads LCOV from `cargo llvm-cov nextest` on PRs and `main`.
  The MSRV pin-agreement check now also requires `coverage.yml`
  to stay on the same Rust version as `ci.yml`. JUnit results are
  uploaded from `target/nextest/ci/junit.xml` (issue #77 / LIM-1180).
- **Packaging**: `documentation = "https://docs.rs/synaptic-wiring"` and an
  explicit `readme = "README.md"` in `Cargo.toml` (issue #34).
- **Tests**: `tests/propagate_contract.rs` — deterministic consumer contract
  for `SynapticMesh::propagate` over a fixed four-neuron graph, asserting the
  destination, sign, magnitude, and delivery tick of every spike, plus
  co-arrival summing, one-hop semantics, and replay after `reset()`
  (issue #52).
- **Docs**: `SynapticMesh::propagate` rustdoc now states the delivery
  contract explicitly and carries a runnable minimal example (issue #52).
- **Docs**: README and crate-level docs are written for general SNN use —
  what the crate is for, a "Where to start" map of the public API, the spike
  delivery contract, an explicit scope boundary, and a "Used by" footnote
  instead of downstream-specific framing (issue #53).
- **Tests**: README Rust examples are compiled as doctests (`cfg(doctest)`
  `include_str!`), so the quickstart cannot drift from the API (issue #53).
- **CI**: the MSRV pin-agreement check also verifies the README's MSRV
  line (issue #53).
- **CI**: `package` job running `cargo package --locked`, asserting the
  packaged file list against an allowlist of consumer-relevant files, and
  building the unpacked `.crate` outside the repository so an over-eager
  `exclude` or a repo-only build dependency fails CI instead of crates.io
  (issue #36).
- **CI**: Linear Release workflow (`.github/workflows/linear-release.yml`)
  syncs GitHub commits/PRs into the Linear synaptic-mesh Releases pipeline
  (`command: sync` on `main`; tag `v*` syncs then `complete`s that version).
  GitHub remains source of truth for issue state (issue #72 / LIM-1150).


### Fixed

- **Sparse maps**: insertion and construction now validate source/target
  indices against `N` with checked `u16` conversion, so column `65_536`
  cannot wrap to target `0`. `N` is capped at 65,536 neurons. `to_gpu_arrays`
  rejects `usize → u32` row-pointer overflow instead of truncating
  (issue #63). Additive `try_*` helpers leave the map unchanged on error.
- **Delay buffer**: `SpikeDelayBuffer::inject` now checks delay and target
  bounds in debug **and** release builds before writing a slot, so an
  oversized delay cannot wrap onto an earlier tick. `try_new` /
  `try_inject` reject `max_delay + 1` overflow and out-of-range inputs
  without mutating the buffer. `SynapticMesh::with_max_delay` (and
  additive `try_with_max_delay`) reject a buffer smaller than the graph's
  maximum delay at construction (issue #60).
- **Topology generators**: small-world now stores `k` directed outgoing
  synapses per source (`k/2` on each side) and rejects odd `k` instead of
  truncating. A requested rewire excludes the original target so `beta = 1`
  cannot reselect it when another unused target exists; a dense ring
  (`k = n - 1`) still falls back to the original synapse. Scale-free growth
  attaches every new node to exactly `m` distinct older nodes via a bounded
  preferential sample, keeping the reciprocal-edge policy. Identical inputs
  remain deterministic, but the generated graphs **change** relative to
  0.2.x (issue #62).
- **Validation**: `SynapticGraph::from_descriptors` now rejects negative,
  NaN, and infinite descriptor magnitudes (including values constructed
  as ordinary Rust structs that bypass serde). Graph deserialization
  rejects signed weights that disagree with stored polarity, while
  accepting IEEE signed zero for both polarities.
  `propagate_graded` rejects non-finite activations, non-finite
  `weight * activation` products, and non-finite per-slot aggregates
  (including existing delay-buffer current) before mutating the delay
  buffer or tick counters. `SynapseDescriptor::effective_weight` panics on invalid
  magnitudes in release builds so a struct-literal negative inhibitory
  weight cannot flip sign. Invalid magnitudes are not silently
  `abs()`-normalized (issue #61).
- **Serde checkpoints**: `SpikeDelayBuffer` and `SynapticMesh` now reject
  structurally inconsistent payloads at deserialize time (empty/wrong-depth
  rings, ragged slot widths, `max_delay + 1` overflow, graph/buffer count
  mismatch, inadequate delay capacity, tick mismatch, `current_tick` values
  that cannot safely advance (including `usize::MAX - 1`, which would land
  on `usize::MAX` on the next tick) or add `max_delay` without overflowing
  `usize` indexing, and non-finite slot currents) instead of panicking or delivering
  currents on the wrong tick later (issue #64). Valid existing checkpoint
  JSON is unchanged.
- **Router**: invalid `RouterConfig` values and malformed `ChannelRouter`
  checkpoints are rejected at construction and deserialize time instead of
  panicking later or restoring inconsistent vector shapes (issue LIM-1228).
- **ChannelRouter**: `route` and `route_modulated` reject NaN/±Inf channel
  signals and neuromodulator fields before mutating neurons, fatigue,
  adaptive weights, or `total_routes`. Errors name the channel index
  (`MeshError::NonFiniteSignal`) or modulator field
  (`MeshError::NonFiniteNeuromodulator`). Finite modulator values outside
  `[0, 1]` are rejected (`MeshError::OutOfRangeNeuromodulator`) rather than
  silently clamped. Finite signed signals keep their existing weighted-sum
  behavior. (LIM-1229)
### Removed

- **CI**: the Qodana workflow (`.github/workflows/qodana_code_quality.yml`)
  and `qodana.yaml`. Qodana Cloud membership expired, so the scan job was
  failing on license token decline. Build & Test, cargo-deny, and the
  crates.io package dry-run are unchanged.

### Changed

- **MSRV**: Rust pin raised from **1.97.1** to **1.98.1** in `Cargo.toml`
  `rust-version`, `rust-toolchain.toml`, and CI (both the toolchain install
  and the `cargo-deny` action) ahead of the first crates.io publish
  (issue #51).
- **CI**: the MSRV pin-agreement check now compares *every* `toolchain:` /
  `rust-version:` pin in `.github/workflows/ci.yml` against `Cargo.toml`,
  instead of only the first toolchain install, so a partially bumped or
  newly added job fails the check (issue #51).
- **CI**: `validate` now runs `cargo test --locked --release --all-features`
  so delay-buffer capacity checks are exercised with `debug_assert!`
  stripped (issue #60).
- **Version**: bumped to **0.3.0**, the version prepared for the first
  crates.io publish (issue #34; the publish itself is issue #37).
- **Metadata**: crates.io keywords are now `snn`, `spiking`, `neuromorphic`,
  `topology`, `routing` — `lif` (no neuron models live here) and `spikenaut`
  (a downstream consumer, not a description of the crate) were dropped
  (issue #53).
- **Packaging**: `exclude` now also drops `/.github/` and
  `/REVIEW.md` from the published `.crate` (issue #34), plus the remaining
  dev-tooling files `/.codacy.yml`, `/.devin/`, `/.gitignore`, `/AGENTS.md`,
  `/deny.toml`, and `/rust-toolchain.toml` (issue #49). The packaged crate
  now holds only source, `Cargo.toml`, `Cargo.lock`, the licenses, README,
  CHANGELOG, and the metadata cargo generates itself (`Cargo.toml.orig`,
  `.cargo_vcs_info.json`).
- **Router**: `ChannelRouter::with_config` still panics on invalid config,
  but now delegates to `try_with_config` (same pattern as
  `SynapticMesh::with_max_delay`). Signed self/cross weights remain
  allowed; leak and other documented fractions are enforced as `0.0..=1.0`.
- **Crate rename**: the Cargo package is now `synaptic-wiring` (was
  `synaptic-mesh`) so the first crates.io publish does not collide with
  [ruvnet/Synaptic-Mesh](https://github.com/ruvnet/Synaptic-Mesh). GitHub
  URLs point at [`Limen-Neural/synaptic-wiring`](https://github.com/Limen-Neural/synaptic-wiring)
  (the GitHub repository rename has landed; the old `synaptic-mesh` path
  redirects). The `SynapticMesh` type is unchanged.
- **Docs**: README leads with the crates.io install path
  (`synaptic-wiring = "0.3"`), labels the git dependency as
  Development / unreleased main, and describes 0.3.0 as experimental
  pre-1.0. Repo-relative logo and `REVIEW.md` links are absolute so they
  resolve on crates.io and docs.rs, where those files are not packaged
  (issue #34).

## [0.2.0] - 2026-09-06

Bridges v0.1.0 (API solidify) and v0.3.0 (first crates.io publish). Hardens
the build/test/bench setup ahead of packaging for publish.

### Added

- **Cargo profiles**: explicit `[profile.dev]`, `[profile.test]`,
  `[profile.release]`, and `[profile.bench]` in `Cargo.toml`, each tuned and
  documented with a rationale comment (issue #40).
- **CI**: workflow now builds under `release` and compiles under `bench`
  in addition to the existing `dev` build and `test` run, so a broken or
  reverted profile fails CI instead of only surfacing locally (issue #41).
- **CI**: `cargo-deny` job checking advisories, license allowlist (dual
  MIT/Apache-2.0), bans, and sources ahead of the crates.io publish
  (issue #42).
- **Docs**: "Build profiles" section in `REVIEW.md` listing each profile,
  the command that uses it, and why it's configured that way, cross-linked
  from `Cargo.toml` and `README.md` (issue #43).

## [0.1.0] - 2026-08-14

First versioned history. Nothing before this tag was published or tagged.

### Added

- Neuromodulatory adaptation in `ChannelRouter` — `NeuromodState` (cortisol,
  dopamine, serotonin), `route_modulated()`, `apply_plasticity()`, per-channel
  fatigue, use-it-or-lose-it plasticity.
- Generic `ChannelRouter` with configurable channel count.
- CSR sparse synaptic maps, topology generators (small-world, scale-free,
  random, layered), temporal delay ring-buffer, Dale's law wiring.
- **CI**: GitHub Actions workflow (`.github/workflows/ci.yml`) running
  `cargo fmt --check`, `cargo clippy -D warnings`, `cargo build`, and
  `cargo test` on every push/PR to `main`.
- MSRV pin **1.97.1** in `Cargo.toml` `rust-version`, `rust-toolchain.toml`,
  and CI (`dtolnay/rust-toolchain` + pin-agreement check).
- `PartialEq` on `SynapticGraph` and `SynapseDescriptor`, plus a JSON
  serde round-trip test.
- `inhibitory_fraction` range validation to all topology generators
  (`generate_random`, `generate_small_world`, `generate_scale_free`,
  `generate_layered`) — rejects values outside `[0, 1]`.

### Changed

- **License**: Dual `MIT OR Apache-2.0`. SPDX identifier added to all source
  files.
- `apply_dale_polarity` (`topology::wiring_rules`) returns
  `Result<Vec<Polarity>, MeshError>` instead of `Vec<Polarity>`. Out-of-range
  `inhibitory_fraction` values (< 0 or > 1) are rejected with
  `MeshError::InvalidConfig`.

### Removed

- **`AhlRouter`** — use `ChannelRouter` with `RouterConfig::default()`.
- **`AHL_NUM_CHANNELS`** — default channel count is `RouterConfig::default().channel_count` (3).
- **`TelemetrySnapshot`** — use `NeuronStateSnapshot`.
- **`NeuronStateSnapshot::quant_bonus`** — use `NeuronStateSnapshot::error_bonus`.
- **`NeuronStateSnapshot::quant_error`** — use the `error` field.
  The serde `alias = "quant_error"` on `error` is kept so older snapshots
  still deserialize.

### Fixed

- **Test**: `mesh::tests::layered_mesh_feed_forward` — the test now models
  multi-hop propagation by thresholding received currents back into spikes
  (matching the documented one-hop `propagate()` semantics).
- **Underflow**: `SynapticGraph::validate_descriptor_indices` used
  `neuron_count - 1` which underflows on `neuron_count = 0`. Now uses
  `saturating_sub(1)`.
- **Consistency**: `apply_feedback` and `sync_baseline_after_feedback` now
  consistently use `self.config.channel_count` (matching all other methods)
  instead of `self.neurons.len()`. `apply_feedback` retains a double-guard
  for Codacy HIGH RISK out-of-bounds protection.
- **Defensive**: `sync_baseline_after_feedback` inner-row length check
  converted to `debug_assert!` documenting the call-ordering invariant
  (`ensure_neuromod_state_synced` rebuilds `baseline_weights` beforehand).
- Zero-size layer validation in `generate_layered` now rejects `&[0, 5]`
  via `layer_sizes.contains(&0)` with a clearer error message.

### Internal

- Resolved clippy warnings (`RangeInclusive::contains`, iterator idioms,
  derivable impls, redundant borrows).
- Fixed `cargo fmt` formatting (module ordering, debug_assert wrapping).

[Unreleased]: https://github.com/Limen-Neural/synaptic-wiring/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/Limen-Neural/synaptic-wiring/compare/v0.3.0...v0.5.0
[0.3.0]: https://github.com/Limen-Neural/synaptic-wiring/compare/v0.1.0...v0.3.0
[0.2.0]: https://github.com/Limen-Neural/synaptic-wiring/commit/4519a021e791aef44e7f5dcfe9bf7032c2cf6e7e
[0.1.0]: https://github.com/Limen-Neural/synaptic-wiring/releases/tag/v0.1.0
