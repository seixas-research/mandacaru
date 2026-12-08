//! The tags of the MPI backend (built with the feature `mpi`; no library call is made).

use crate::mpi::wire_tag;
use crate::Channel;

#[test]
fn a_callers_tags_never_reach_the_fold_channel_and_are_valid_mpi_tags() {
    assert_eq!(wire_tag(Channel::Fold), 0);
    for tag in [0, 1, 32_765, 32_766, 0x5356_5357, 0x4348_4f4c, u32::MAX] {
        let wire = wire_tag(Channel::Tag(tag));
        assert!((1..=32_766).contains(&wire), "tag {tag} became {wire}");
    }
    assert_ne!(
        wire_tag(Channel::Tag(0x5356_5357)),
        wire_tag(Channel::Tag(0x4348_4f4c))
    );
}
