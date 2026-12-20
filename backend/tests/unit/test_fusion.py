from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.types import Chunk, RetrievedChunk


def hit(cid: str, score: float = 1.0, **extra: float) -> RetrievedChunk:
    chunk = Chunk(id=cid, doc_id="d", filename="f.txt", text=cid, chunk_index=0)
    return RetrievedChunk(chunk, score, dict(extra))


def ids(items: list[RetrievedChunk]) -> list[str]:
    return [i.chunk.id for i in items]


def test_a_chunk_found_by_both_methods_beats_chunks_found_by_only_one() -> None:
    dense = [hit("A"), hit("B"), hit("C")]
    keyword = [hit("D"), hit("B"), hit("E")]
    # B is only 2nd in each list, yet it still outranks A and D, which are 1st in just one.
    assert ids(reciprocal_rank_fusion([dense, keyword]))[0] == "B"


def test_being_first_in_one_list_can_edge_out_being_second_in_both() -> None:
    # RRF rewards top positions slightly more than consistency: 1/61 + 1/63 > 2/62.
    dense = [hit("A"), hit("B"), hit("C")]
    keyword = [hit("C"), hit("B"), hit("D")]
    assert ids(reciprocal_rank_fusion([dense, keyword]))[:2] == ["C", "B"]


def test_each_chunk_appears_once_and_nothing_is_lost() -> None:
    fused = reciprocal_rank_fusion([[hit("A"), hit("B")], [hit("B"), hit("C")]])
    assert sorted(ids(fused)) == ["A", "B", "C"]


def test_scores_from_both_methods_are_preserved() -> None:
    fused = reciprocal_rank_fusion([[hit("A", dense=0.9)], [hit("A", bm25=4.2)]])
    assert fused[0].extra["dense"] == 0.9 and fused[0].extra["bm25"] == 4.2
    assert fused[0].extra["rrf"] == fused[0].score


def test_exact_rrf_arithmetic() -> None:
    fused = reciprocal_rank_fusion([[hit("A")], [hit("A")]], k=60)
    assert abs(fused[0].score - 2 / 61) < 1e-12


def test_raw_score_scale_is_irrelevant_only_rank_matters() -> None:
    small = reciprocal_rank_fusion([[hit("A", 0.001), hit("B", 0.0005)]])
    huge = reciprocal_rank_fusion([[hit("A", 9000.0), hit("B", 1.0)]])
    assert ids(small) == ids(huge) and small[0].score == huge[0].score


def test_empty_inputs() -> None:
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_single_list_keeps_its_order() -> None:
    assert ids(reciprocal_rank_fusion([[hit("X"), hit("Y"), hit("Z")]])) == ["X", "Y", "Z"]


def test_inputs_are_not_mutated() -> None:
    original = hit("A", dense=0.5)
    reciprocal_rank_fusion([[original], [hit("A", bm25=1.0)]])
    assert original.extra == {"dense": 0.5} and original.score == 1.0
