import numpy as np
import retrieve as R
from schema import Chunk

def test_rrf_rewards_agreement():
    dense = [(1, 0.9), (2, 0.8)]
    sparse = [(2, 12.0), (3, 5.0)]
    fused = dict(R.reciprocal_rank_fusion(dense, sparse, k=60))
    assert fused[2] > fused[1] and fused[2] > fused[3]
    assert abs(fused[2] - (1/62 + 1/61)) < 1e-9

class FakeEncoder:
    def encode(self, *a, **k): return np.zeros((1, 4))

class FakeBM25:
    def get_scores(self, toks): return np.array([5.0])

def _fake_index(cosine):
    class FakeIndex:
        def search(self, vec, k): return np.array([[cosine]]), np.array([[0]])
    return FakeIndex()

def _chunks():
    return [Chunk(chunk_id="x", text="protein", source="a.pdf")]

def test_low_cosine_triggers_fallback():
    assert R.retrieve("protein?", FakeEncoder(), _fake_index(0.10), _chunks(), FakeBM25()) == []

def test_high_cosine_returns_chunk():
    out = R.retrieve("protein?", FakeEncoder(), _fake_index(0.90), _chunks(), FakeBM25())
    assert len(out) == 1