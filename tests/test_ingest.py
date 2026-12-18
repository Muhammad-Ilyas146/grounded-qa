from grounded_qa.ingest import (
    Document,
    chunk_document,
    chunk_document_fixed,
    load_documents,
    split_sections,
)


def test_load_documents_reads_title(corpus_dir):
    docs = load_documents(corpus_dir)
    assert {d.doc_id for d in docs} == {"leave-policy", "it-security"}
    assert next(d for d in docs if d.doc_id == "leave-policy").title == "Leave Policy"


def test_load_documents_skips_unsupported(corpus_dir):
    (corpus_dir / "image.png").write_bytes(b"\x89PNG")
    assert len(load_documents(corpus_dir)) == 2


def test_split_sections_with_preamble():
    text = "# T\nIntro line.\n\n## A\nalpha\n\n## B\nbeta"
    assert split_sections(text) == [("Overview", "Intro line."), ("A", "alpha"), ("B", "beta")]


def test_chunks_never_cross_sections():
    doc = Document("d", "Doc", "# Doc\n## A\n" + "a " * 10 + "\n## B\n" + "b " * 10)
    chunks = chunk_document(doc, chunk_words=50)
    assert [c.section for c in chunks] == ["A", "B"]
    assert chunks[0].id == "d#a-0"


def test_long_section_is_windowed_with_overlap():
    words = [f"w{i}" for i in range(25)]
    doc = Document("d", "Doc", "## S\n" + " ".join(words))
    chunks = chunk_document(doc, chunk_words=10, overlap=2)
    assert [len(c.text.split()) for c in chunks] == [10, 10, 9]
    assert chunks[1].text.split()[0] == "w8"  # starts 2 words before the previous window ended


def test_contextual_header():
    chunk = chunk_document(Document("d", "Leave Policy", "## Probation\nSix months."))[0]
    assert chunk.index_text(True) == "Leave Policy > Probation\nSix months."
    assert chunk.index_text(False) == "Six months."


def test_fixed_windows_record_every_section_touched():
    doc = Document("d", "Doc", "## A\none two\n## B\nthree four")
    (chunk,) = chunk_document_fixed(doc, chunk_words=10)
    assert chunk.section == "A | B"
