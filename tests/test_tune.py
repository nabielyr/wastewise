"""Tests for the random search sampler."""

from wastewise.models.tune import SEARCH_SPACE, sample_candidates


def test_candidates_are_distinct_and_inside_search_space():
    candidates = sample_candidates(20, seed=1)
    assert len(candidates) == 20
    assert len({tuple(sorted(c.items())) for c in candidates}) == 20
    for cand in candidates:
        assert set(cand) == set(SEARCH_SPACE)
        assert all(cand[k] in SEARCH_SPACE[k] for k in SEARCH_SPACE)


def test_sampling_is_reproducible():
    assert sample_candidates(5, seed=7) == sample_candidates(5, seed=7)
