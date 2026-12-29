from chunker import chunk_text

def test_short_text_one_chunk():
    assert chunk_text("hello") == ["hello"]

def test_long_text_many_chunks():
    text = "a" * 314
    assert len(chunk_text(text, 120, 30)) == 4

def test_overlap():
    chunks = chunk_text("abcdefghij", 4, 1)
    assert chunks[0][-1] == chunks[1][0]
