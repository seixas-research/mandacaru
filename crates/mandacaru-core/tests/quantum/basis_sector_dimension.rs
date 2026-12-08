//! The dimension of a particle-number sector found without listing it
//! (`Basis::sector_dimension`) is the number of kets `Basis::new` lists, for small sectors of
//! every mapping, including the empty and the full ones.
use mandacaru_algebra::{Basis, Encoding};
use mandacaru_math::Context;

#[test]
fn the_sector_dimension_is_the_number_of_kets_of_the_listed_basis() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let sectors: [(usize, [usize; 2]); 7] = [
        (4, [1, 1]),
        (4, [2, 0]),
        (6, [1, 2]),
        (6, [3, 3]),
        (8, [2, 2]),
        (8, [0, 0]),
        (10, [2, 3]),
    ];
    for mapping in ["jordan_wigner", "parity", "bravyi_kitaev"] {
        for (modes, particles) in sectors {
            let encoding = Encoding::new(mapping, modes, particles).unwrap();
            let listed = Basis::new(&ctx, &encoding, true).unwrap().len();
            let counted = Basis::sector_dimension(&encoding).unwrap();
            assert_eq!(
                counted, listed,
                "{mapping}, {modes} modes, particles {particles:?}"
            );
        }
    }
}
