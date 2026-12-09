//! The bytes a caller reserves for a staging buffer: the device keeps no staging memory between
//! calls, so the reservation of one buffer is every byte the device holds for it. Platform
//! independent.
use mandacaru_gpu::{staging_bytes, ALIGNMENT};

#[test]
fn a_staging_buffer_is_charged_in_whole_pages_with_a_floor_of_one() {
    assert_eq!(staging_bytes(0), ALIGNMENT);
    assert_eq!(staging_bytes(16), ALIGNMENT);
    assert_eq!(staging_bytes(ALIGNMENT), ALIGNMENT);
    assert_eq!(staging_bytes(ALIGNMENT + 1), 2 * ALIGNMENT);
}

#[test]
fn the_charge_covers_the_request_at_every_size_with_no_class_above_it() {
    // A buffer of a power-of-two class would cost up to twice the request; the device makes the
    // buffer of the request, so the charge exceeds it by less than one page.
    for bytes in [1usize, 4095, 17_000, 4_251_528, (64 << 20) + 1, 300 << 20] {
        let charged = staging_bytes(bytes);
        assert!(charged >= bytes, "{bytes}");
        assert_eq!(charged % ALIGNMENT, 0, "{bytes}");
        assert!(charged - bytes.max(16) < ALIGNMENT, "{bytes}");
    }
}

#[test]
fn a_request_beyond_the_address_space_saturates() {
    assert_eq!(staging_bytes(usize::MAX), usize::MAX);
}
