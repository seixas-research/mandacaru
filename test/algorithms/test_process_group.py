"""A calculation joins the process group of its launch when it is created.

The ranks come from the launcher and from nothing else. A build without the MPI backend serves
one process: launched as one of several ranks it raises, by name, naming the rebuild. The real
launches (`mpiexec`, which needs the MPI build) are checked outside the suite.
"""

import pytest

from mandacaru import Mandacaru, _native

LAUNCHERS = ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_RANK")
NODE_MEMORY = 34359738368


@pytest.fixture(autouse=True)
def no_launcher(monkeypatch):
    for name in LAUNCHERS:
        monkeypatch.delenv(name, raising=False)


def test_a_process_that_is_alone_is_a_group_of_one_that_writes():
    Mandacaru(method="rhf", trace=False)
    group = _native.process_group(NODE_MEMORY, 1)
    assert (group.rank, group.size, group.writes_output) == (0, 1, True)
    assert _native.writes_output() is True
    assert "not used" in _native.group_description()


def test_a_group_may_be_joined_without_a_thread_count():
    assert _native.process_group(NODE_MEMORY).size == 1
    assert _native.process_group(NODE_MEMORY, None).writes_output is True


@pytest.mark.skipif(_native.HAS_MPI, reason="a build with MPI serves a launch of ranks")
@pytest.mark.parametrize(
    ("variable", "value"),
    [("OMPI_COMM_WORLD_SIZE", "2"), ("PMI_SIZE", "4"), ("PMIX_RANK", "3")],
)
def test_a_default_build_refuses_a_launch_of_several_ranks_naming_the_rebuild(
    monkeypatch, variable, value
):
    monkeypatch.setenv(variable, value)
    with pytest.raises(NotImplementedError, match="no MPI backend") as refusal:
        Mandacaru(method="rhf", trace=False)
    assert "MANDACARU_MPI" in str(refusal.value)
    assert variable in str(refusal.value)


@pytest.mark.skipif(_native.HAS_MPI, reason="a build with MPI serves a launch of ranks")
def test_the_launcher_is_read_at_every_call_and_never_cached(monkeypatch):
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "3")
    with pytest.raises(NotImplementedError):
        Mandacaru(method="rhf", trace=False)
    monkeypatch.delenv("OMPI_COMM_WORLD_SIZE")
    Mandacaru(method="rhf", trace=False)
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "3")
    with pytest.raises(NotImplementedError):
        Mandacaru(method="rhf", trace=False)


@pytest.mark.skipif(_native.HAS_MPI, reason="a build with MPI serves a launch of ranks")
def test_a_launch_of_one_rank_is_a_process_that_is_alone(monkeypatch):
    for variable, value in (("OMPI_COMM_WORLD_SIZE", "1"), ("PMIX_RANK", "0")):
        monkeypatch.setenv(variable, value)
        Mandacaru(method="rhf", trace=False)
        assert _native.process_group(NODE_MEMORY, 1).size == 1
        monkeypatch.delenv(variable)
