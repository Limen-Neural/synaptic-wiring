// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bounded invariants through the public generator API (LIM-1636 / GH#21).
//! Golden digests remain in `generator_goldens.rs` to catch topology changes.

use proptest::prelude::*;
use proptest::test_runner::{RngSeed, TestCaseResult};
use synaptic_wiring::SynapticGraph;
use synaptic_wiring::topology::{
    generate_layered, generate_random, generate_scale_free, generate_small_world,
};

const MAX_NEURONS: usize = 64;

fn probability() -> impl Strategy<Value = f32> {
    prop_oneof![Just(0.0), Just(1.0), 0.0f32..=1.0]
}

fn max_delay() -> impl Strategy<Value = u16> {
    // Zero means instantaneous delivery in the public API. Positive bounds
    // must give delays in [1, max_delay], including the full u16 range.
    prop_oneof![Just(0), Just(1), Just(u16::MAX), 2u16..u16::MAX]
}

fn small_world_dimensions() -> impl Strategy<Value = (usize, usize)> {
    // Construct valid even k values directly, without rejected cases.
    (3usize..=MAX_NEURONS)
        .prop_flat_map(|n| (Just(n), 1..=((n - 1) / 2)).prop_map(|(n, half_k)| (n, 2 * half_k)))
}

fn scale_free_dimensions() -> impl Strategy<Value = (usize, usize, usize)> {
    (2usize..=MAX_NEURONS)
        .prop_flat_map(|n| (Just(n), 2..=n))
        .prop_flat_map(|(n, m0)| (Just(n), Just(m0), 1..=m0))
}

fn check_invariants(graph: &SynapticGraph, n: usize, max_delay: u16) -> TestCaseResult {
    prop_assert_eq!(graph.neuron_count(), n);
    let min_delay = u16::from(max_delay > 0);
    let mut visited = 0;
    for source in 0..graph.neuron_count() {
        for synapse in graph.outgoing_synapses(source) {
            prop_assert!((synapse.source as usize) < n, "{synapse:?}, n={n}");
            prop_assert!((synapse.target as usize) < n, "{synapse:?}, n={n}");
            prop_assert!(
                (min_delay..=max_delay).contains(&synapse.delay),
                "{synapse:?}, max_delay={max_delay}"
            );
            visited += 1;
        }
    }
    // Ensure the traversal checked every synapse, including the final row.
    prop_assert_eq!(visited, graph.synapse_count());
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 64,
        rng_seed: RngSeed::Fixed(1636),
        max_shrink_iters: 2048,
        ..ProptestConfig::default()
    })]

    #[test]
    fn random_invariants(
        n in 1usize..=MAX_NEURONS,
        p in probability(),
        max_delay in max_delay(),
        inhibitory_fraction in probability(),
    ) {
        let graph = generate_random(n, p, max_delay, inhibitory_fraction).unwrap();
        check_invariants(&graph, n, max_delay)?;
    }

    #[test]
    fn small_world_invariants(
        (n, k) in small_world_dimensions(),
        beta in probability(),
        max_delay in max_delay(),
        inhibitory_fraction in probability(),
    ) {
        let graph = generate_small_world(n, k, beta, max_delay, inhibitory_fraction).unwrap();
        check_invariants(&graph, n, max_delay)?;
    }

    #[test]
    fn scale_free_invariants(
        (n, m0, m) in scale_free_dimensions(),
        max_delay in max_delay(),
        inhibitory_fraction in probability(),
    ) {
        let graph = generate_scale_free(n, m0, m, max_delay, inhibitory_fraction).unwrap();
        check_invariants(&graph, n, max_delay)?;
    }

    #[test]
    fn layered_invariants(
        // At most 8 * 8 = 64 neurons; single-layer and singleton layers
        // also exercise graphs with no synapses and isolated neurons.
        layer_sizes in proptest::collection::vec(1usize..=8, 1..=8),
        p in probability(),
        max_delay in max_delay(),
        inhibitory_fraction in probability(),
    ) {
        let n = layer_sizes.iter().sum();
        let graph = generate_layered(&layer_sizes, p, max_delay, inhibitory_fraction).unwrap();
        check_invariants(&graph, n, max_delay)?;
    }
}

#[test]
fn scale_free_accepts_a_seed_without_growth() {
    let graph = generate_scale_free(2, 2, 1, 1, 0.0).unwrap();
    assert_eq!(graph.neuron_count(), 2);
    let edges: Vec<_> = (0..2)
        .flat_map(|source| graph.outgoing_synapses(source))
        .map(|synapse| (synapse.source, synapse.target))
        .collect();
    assert_eq!(edges, [(0, 1), (1, 0)]);
}
