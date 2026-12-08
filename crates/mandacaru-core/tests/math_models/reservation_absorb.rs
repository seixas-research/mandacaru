//! `Reservation::absorb`: one reservation for a store that grows in steps. The bytes of the two
//! reservations are held by the first and the context's count does not change; a reservation of
//! another context is refused with an error (an assertion would panic across the Python
//! boundary) and gives its bytes back to its own context.

use mandacaru_math::{Context, Error};

#[test]
fn absorbed_bytes_are_held_by_the_first_reservation_and_counted_once() {
    let ctx = Context::new(Some(1), 1000).unwrap();
    let mut first = ctx.reserve(100).unwrap();
    let second = ctx.reserve(250).unwrap();
    assert_eq!(ctx.memory_used(), 350);
    first.absorb(second).unwrap();
    assert_eq!(first.bytes(), 350);
    assert_eq!(ctx.memory_used(), 350);
    first.shrink_to(120).unwrap();
    assert_eq!(ctx.memory_used(), 120);
    drop(first);
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn a_reservation_of_another_context_is_refused_and_returns_its_bytes() {
    let ours = Context::new(Some(1), 1000).unwrap();
    let theirs = Context::new(Some(1), 1000).unwrap();
    let mut first = ours.reserve(100).unwrap();
    let foreign = theirs.reserve(250).unwrap();
    let error = first.absorb(foreign).unwrap_err();
    assert!(
        matches!(&error, Error::Invalid(message) if message.contains("two contexts")),
        "{error}"
    );
    assert_eq!(first.bytes(), 100);
    assert_eq!(ours.memory_used(), 100);
    // The refused reservation was consumed by the call and gave its bytes back to its context.
    assert_eq!(theirs.memory_used(), 0);
}
