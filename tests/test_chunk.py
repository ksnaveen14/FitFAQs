from chunking import chunk_text

def test_overlap_and_deterministic_ids():
    text = " ".join(f"w{i}" for i in range(25))
    a = chunk_text("a.pdf", 1, text, chunk_size=10, overlap=2)
    b = chunk_text("a.pdf", 1, text, chunk_size=10, overlap=2)
    assert a[0].text.split()[-2:] == a[1].text.split()[:2]
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert len({c.chunk_id for c in a}) == len(a)

def test_overlap_not_smaller_than_size_returns_empty():
    assert chunk_text("a.pdf", 1, "one two three", chunk_size=5, overlap=5) == []