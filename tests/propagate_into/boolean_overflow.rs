// SPDX-License-Identifier: MIT OR Apache-2.0

//! Overflow atomicity and ordering for both boolean propagation APIs.

use super::{Polarity, SynapticGraph, SynapticMesh, descriptor};

fn assert_boolean_overflow_is_atomic(mesh: &mut SynapticMesh, spikes: &[bool; 3]) {
    let before = postcard::to_stdvec(mesh).unwrap();
    let mut output = [42.0; 3];
    mesh.propagate_into(spikes, &mut output).unwrap_err();
    assert_eq!(output, [42.0; 3]);
    assert_eq!(postcard::to_stdvec(mesh).unwrap(), before);
}

#[test]
fn boolean_overflow_rejects_the_entire_tick() {
    for delay in [0, 2] {
        let graph = SynapticGraph::from_descriptors(
            3,
            &[
                descriptor(0, 1, 0.5, 1, Polarity::Excitatory),
                descriptor(0, 2, f32::MAX, delay, Polarity::Excitatory),
                descriptor(1, 2, f32::MAX, delay, Polarity::Excitatory),
            ],
        )
        .unwrap();
        let mut mesh = SynapticMesh::new(graph);
        let spikes = [true, true, false];
        assert_boolean_overflow_is_atomic(&mut mesh, &spikes);

        let before = postcard::to_stdvec(&mesh).unwrap();
        mesh.propagate(&spikes).unwrap_err();
        assert_eq!(postcard::to_stdvec(&mesh).unwrap(), before);

        // Retrying with just one arrival must not reuse the failed sum.
        let mut currents = mesh.propagate(&[false, true, false]).unwrap();
        for _ in 0..delay {
            currents = mesh.propagate(&[false; 3]).unwrap();
        }
        assert_eq!(currents, [0.0, 0.0, f32::MAX]);
    }
}

#[test]
fn boolean_overflow_against_queued_current_preserves_delivery_order() {
    let graph = SynapticGraph::from_descriptors(
        3,
        &[
            descriptor(0, 1, 0.25, 1, Polarity::Excitatory),
            descriptor(0, 2, f32::MAX, 2, Polarity::Inhibitory),
            descriptor(1, 1, 0.5, 0, Polarity::Excitatory),
            descriptor(1, 2, f32::MAX, 1, Polarity::Inhibitory),
        ],
    )
    .unwrap();
    let mut mesh = SynapticMesh::new(graph);
    assert_eq!(mesh.propagate(&[true, false, false]).unwrap(), [0.0; 3]);
    assert_boolean_overflow_is_atomic(&mut mesh, &[false, true, false]);
    let deliveries = [
        mesh.propagate(&[false; 3]).unwrap(),
        mesh.propagate(&[false; 3]).unwrap(),
    ];
    assert_eq!(deliveries, [[0.0, 0.25, 0.0], [0.0, 0.0, -f32::MAX]]);
}

#[test]
fn boolean_arrivals_add_to_queued_current_in_edge_order() {
    let graph = SynapticGraph::from_descriptors(
        3,
        &[
            descriptor(0, 2, f32::MAX, 1, Polarity::Excitatory),
            descriptor(1, 2, f32::MAX, 0, Polarity::Inhibitory),
            descriptor(1, 2, 1.0, 0, Polarity::Excitatory),
            descriptor(1, 2, 0.5, 1, Polarity::Excitatory),
        ],
    )
    .unwrap();
    let mut mesh = SynapticMesh::new(graph);
    mesh.propagate(&[true, false, false]).unwrap();
    let checkpoint = postcard::to_stdvec(&mesh).unwrap();
    let mut restored: SynapticMesh = postcard::from_bytes(&checkpoint).unwrap();
    // (MAX - MAX) + 1 = 1, but MAX + (-MAX + 1) rounds to zero.
    assert_eq!(
        restored.propagate(&[false, true, false]).unwrap(),
        [0.0, 0.0, 1.0]
    );
    assert_eq!(restored.propagate(&[false; 3]).unwrap(), [0.0, 0.0, 0.5]);
}
