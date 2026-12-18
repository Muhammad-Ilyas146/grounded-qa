import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

CORPUS = {
    "leave-policy.md": """# Leave Policy

## Annual Leave
Full-time employees receive 25 days of paid annual leave per calendar year.

## Bereavement Leave
Employees may take up to 5 days of paid leave after the death of a close family member.
""",
    "it-security.md": """# IT Security Policy

## Passwords
Passwords must be at least 14 characters and are never shared.

## Lost or Stolen Devices
Report a lost laptop to the IT service desk within 1 hour so it can be remotely wiped.
""",
}


@pytest.fixture
def corpus_dir(tmp_path):
    d = tmp_path / "corpus"
    d.mkdir()
    for name, text in CORPUS.items():
        (d / name).write_text(text)
    return d


class HashEmbedder:
    """Deterministic bag-of-words embedding: lets the dense/hybrid code run in tests without a
    model download."""

    name = "hash-test"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(64, dtype=np.float32)
        for w in text.lower().split():
            v[int(hashlib.md5(w.strip(".,?").encode()).hexdigest(), 16) % 64] += 1
        return v

    def embed_documents(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


@pytest.fixture
def embedder():
    return HashEmbedder()


class FakeLLM:
    """Mimics openai.OpenAI().chat.completions.create and records the prompts it receives."""

    def __init__(self, reply: str):
        self.reply, self.calls = reply, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
        )


@pytest.fixture
def fake_llm():
    return FakeLLM
