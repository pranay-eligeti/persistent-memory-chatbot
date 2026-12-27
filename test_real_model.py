"""Real-model integration tests. Skipped when Ollama or the embedding model is unavailable."""
import json
import os
import unittest
from contextlib import closing
from urllib.request import ProxyHandler, build_opener

from chatbot import ChatBot, ChatStore, connect
from embedder import Embedder
from llm import OllamaLLM


def ollama_available():
    if os.environ.get("SKIP_REAL_MODEL"):
        return False
    try:
        client = OllamaLLM()
        with build_opener(ProxyHandler({})).open(client.url + "/api/tags", timeout=3) as response:
            return client.model in [m["name"] for m in json.load(response)["models"]]
    except (OSError, ValueError, KeyError):
        return False


# Only load embeddings from an explicit local path, so tests never download.
EMBEDDINGS = os.path.isdir(os.environ.get("EMBEDDING_MODEL", ""))


class RealEmbeddingTests(unittest.TestCase):
    @unittest.skipUnless(EMBEDDINGS, "set EMBEDDING_MODEL to a local model folder")
    def test_semantic_match_without_shared_words(self):
        with closing(connect(":memory:")) as db:
            store = ChatStore(db, Embedder())
            coffee = store.remember("u", "I only drink oat milk in my coffee")
            store.remember("u", "My car needs new tyres in March")
            found, method = store.search("u", "Which dairy alternative should the barista use?")
        self.assertEqual(method, "embedding")
        self.assertEqual(found[0][0], coffee)


@unittest.skipUnless(ollama_available() and EMBEDDINGS, "local models not available")
class RealConversationTests(unittest.TestCase):
    def test_saved_preference_is_used_then_not_after_forget(self):
        with closing(connect(":memory:")) as db:
            bot = ChatBot(ChatStore(db, Embedder()), OllamaLLM())
            saved = bot.send("u", "a", "remember that I only drink oat milk in my coffee")["saved_id"]
            question = "Which milk should the barista use in my coffee?"
            self.assertIn("oat", bot.send("u", "b", question)["reply"].lower())
            bot.send("u", "b", f"forget {saved}")
            self.assertNotIn("oat", bot.send("u", "b", question)["reply"].lower())


if __name__ == "__main__":
    unittest.main()
