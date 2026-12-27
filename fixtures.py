"""Test fixtures: scripted model and bag-of-words embedder. Not used in production."""
import re
import zlib

import numpy as np

from llm import LLMError


class FakeLLM:
    model = "fake"

    def __init__(self, fail=False):
        self.fail, self.calls = fail, []

    def generate(self, messages, schema, num_predict=400, log=True):
        self.calls.append({"messages": messages, "log": log})
        if self.fail:
            raise LLMError("timeout")
        # Echo every saved fact so tests can see exactly what reached the model.
        facts = messages[0]["content"].split("Saved facts:\n")[1]
        usage = {"input_tokens": 1, "output_tokens": 1, "latency_ms": 1.0}
        return schema(reply="I know: " + facts), usage


class FakeEmbedder:
    name = "fake-bow"
    error = None

    def encode(self, texts):
        vectors = np.zeros((len(texts), 64), dtype="float32")
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.casefold()):
                vectors[row, zlib.crc32(word.encode()) % 64] += 1
            vectors[row] /= np.linalg.norm(vectors[row]) or 1
        return vectors


class BrokenEmbedder(FakeEmbedder):
    error = "OSError"

    def encode(self, texts):
        return None
