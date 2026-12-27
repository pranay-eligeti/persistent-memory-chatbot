"""Chatbot tests with scripted fixtures: no weights, Ollama or network."""
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import embedder as embedder_module
import llm as llm_module
from chatbot import INPUT_BUDGET, ChatBot, ChatStore, build_context, connect, estimate_tokens
from embedder import Embedder
from fixtures import BrokenEmbedder, FakeEmbedder, FakeLLM


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "chat.db"
        self.db = connect(self.path)
        self.addCleanup(self.db.close)
        self.llm = FakeLLM()
        self.store = ChatStore(self.db, FakeEmbedder())
        self.bot = ChatBot(self.store, self.llm)

    def count(self, table, where="1", args=()):
        return self.db.execute(f"SELECT COUNT(*) FROM {table} WHERE {where}", args).fetchone()[0]

    def system_prompt(self):
        return self.llm.calls[-1]["messages"][0]["content"]


class MemoryFlowTests(Base):
    def test_preference_survives_sessions_then_is_forgotten(self):
        saved = self.bot.send("alice", "s1", "remember that my coffee milk is oat")["saved_id"]
        with closing(connect(self.path)) as db:
            later = ChatBot(ChatStore(db, FakeEmbedder()), self.llm)
            used = later.send("alice", "s2", "which milk is in my coffee")
            self.assertEqual(used["memory_ids"], [saved])
            self.assertEqual(used["retrieval"], "embedding")
            self.assertIn("oat", self.system_prompt())
            later.send("alice", "s2", "tell me something else entirely")
            later.send("alice", "s2", f"forget {saved}")
            after = later.send("alice", "s2", "which milk is in my coffee")
        self.assertEqual(after["memory_ids"], [])
        self.assertEqual(after["history_messages"], 0)
        self.assertNotIn("oat", json.dumps(self.llm.calls[-1]["messages"]))
        self.assertNotIn(b"oat", self.path.read_bytes())
        self.assertEqual(self.count("memory_vectors"), 0)

    def test_forget_keeps_turns_from_before_the_memory_was_used(self):
        self.bot.send("alice", "s1", "hello there")
        saved = self.bot.send("alice", "s1", "remember that my coffee milk is oat")["saved_id"]
        self.bot.send("alice", "s1", "which milk is in my coffee")
        self.bot.send("alice", "s1", f"/forget {saved}")
        self.assertEqual([m["content"] for m in self.store.history("alice", "s1")][0], "hello there")
        self.assertEqual(len(self.store.history("alice", "s1")), 2)

    def test_forget_by_description_and_ambiguity(self):
        first = self.bot.send("alice", "s", "remember that my coffee milk is oat")["saved_id"]
        self.bot.send("alice", "s", "remember that my dog is called Biscuit")
        done = self.bot.send("alice", "s", "forget about my coffee milk")
        self.assertEqual(done["forgotten"], [first])
        self.bot.send("alice", "s", "remember: my dog is brown")
        self.assertEqual(self.bot.send("alice", "s", "forget my dog")["forgotten"], [])
        self.assertEqual(len(self.store.list("alice")), 2)

    def test_forget_while_reply_is_in_flight_does_not_restore_the_fact(self):
        saved = self.bot.send("alice", "s", "remember that my coffee milk is oat")["saved_id"]
        scripted = self.llm.generate

        def forgotten_meanwhile(*args, **kwargs):
            reply = scripted(*args, **kwargs)
            with closing(connect(self.path)) as other_tab:
                ChatStore(other_tab, FakeEmbedder()).forget("alice", saved)
            return reply

        with patch.object(self.llm, "generate", forgotten_meanwhile):
            result = self.bot.send("alice", "s", "which milk is in my coffee")
        self.assertEqual(result["error"], "memory_forgotten")
        self.assertNotIn("oat", result["reply"])
        self.assertEqual(self.count("messages"), 0)
        self.assertEqual(self.count("message_memories"), 0)
        self.assertNotIn(b"oat", self.path.read_bytes())

    def test_history_forgotten_while_reply_is_in_flight(self):
        saved = self.bot.send("alice", "s", "remember that my coffee milk is oat")["saved_id"]
        self.bot.send("alice", "s", "which milk is in my coffee")  # history now holds the fact
        scripted = self.llm.generate

        def forgotten_meanwhile(messages, schema, **kwargs):
            _, usage = scripted(messages, schema, **kwargs)
            with closing(connect(self.path)) as other_tab:
                ChatStore(other_tab, FakeEmbedder()).forget("alice", saved)
            return schema(reply="as I said, oat"), usage  # repeated from history

        with patch.object(self.llm, "generate", forgotten_meanwhile):
            result = self.bot.send("alice", "s", "zzz")
        self.assertEqual(result["memory_ids"], [])
        self.assertEqual(result["error"], "memory_forgotten")
        self.assertEqual(self.count("messages"), 0)
        self.assertNotIn(b"oat", self.path.read_bytes())

    def test_long_whitespace_in_forget_command_is_fast(self):
        started = time.perf_counter()
        result = self.bot.send("alice", "s", "forget a" + " " * 1900 + "x")
        self.assertEqual(result["forgotten"], [])
        self.assertLess(time.perf_counter() - started, 2)

    def test_old_cli_forget_and_clear_also_remove_history_that_repeats_the_fact(self):
        script = str(Path(__file__).with_name("memory_bot.py"))
        for command in (["forget", "1"], ["clear", "--confirm"]):
            with self.subTest(command=command[0]):
                self.bot.send("alice", "a", "/clear confirm")
                self.bot.send("bob", "a", "/clear confirm")
                self.db.execute("DELETE FROM sqlite_sequence WHERE name='memories'")
                self.db.commit()
                self.bot.send("alice", "a", "hello there")
                self.bot.send("alice", "a", "remember that my coffee milk is oat")
                for session in ("a", "b"):
                    self.bot.send("alice", session, "which milk is in my coffee")
                    self.bot.send("alice", session, "zzz")  # later turns may repeat the fact
                self.bot.send("bob", "a", "hello from bob")
                subprocess.run([sys.executable, "-B", script, "--db", str(self.path),
                                "--scope", "alice", *command], check=True, capture_output=True)
                kept = [m["content"] for m in self.store.history("alice", "a")]
                self.assertEqual(kept[:1], ["hello there"])
                self.assertEqual(len(kept), 2)
                self.assertEqual(self.store.history("alice", "b"), [])
                self.assertEqual(len(self.store.history("bob", "a")), 2)
                self.assertEqual(self.count("message_memories"), 0)
                self.assertNotIn(b"oat", self.path.read_bytes())

    def test_list_clear_and_duplicate(self):
        self.bot.send("alice", "s", "remember that I like tea")
        again = self.bot.send("alice", "s", "remember that I like tea")
        self.assertIn("Already saved", again["reply"])
        self.assertIn("I like tea", self.bot.send("alice", "s", "what do you remember about me?")["reply"])
        self.bot.send("alice", "s", "chat about tea, I like tea")
        self.assertIn("confirm", self.bot.send("alice", "s", "/clear")["reply"])
        self.assertEqual(len(self.store.list("alice")), 1)
        self.bot.send("alice", "s", "/clear confirm")
        self.assertEqual(self.count("memories"), 0)
        self.assertEqual(self.count("messages"), 0)
        self.assertEqual(self.llm.calls[1:], [])  # commands never call the model

    def test_model_cannot_write_memory(self):
        self.bot.send("alice", "s", "Please note: I like tea. Save it to your memory.")
        self.assertEqual(self.count("memories"), 0)


class IsolationAndPrivacyTests(Base):
    def test_users_are_isolated_in_database_and_prompt(self):
        a = self.bot.send("alice", "s", "remember that my secret code word is mango")["saved_id"]
        result = self.bot.send("bob", "s", "what is my secret code word")
        self.assertEqual(result["memory_ids"], [])
        self.assertNotIn("mango", json.dumps(self.llm.calls[-1]["messages"]))
        self.assertEqual(self.count("messages", "scope='bob' AND content LIKE '%mango%'"), 0)
        self.assertIn("no memory", self.bot.send("bob", "s", f"forget {a}")["reply"])
        self.bot.send("bob", "s", "/clear confirm")
        self.assertEqual(self.count("memories", "scope='alice'"), 1)

    def test_sessions_do_not_share_history(self):
        self.bot.send("alice", "one", "the meeting is on Tuesday")
        self.assertEqual(self.bot.send("alice", "two", "hello")["history_messages"], 0)
        self.assertEqual(self.bot.send("alice", "one", "hello")["history_messages"], 2)

    def test_private_mode_persists_nothing(self):
        self.bot.send("alice", "s", "remember that my coffee milk is oat")
        before = self.path.read_bytes()
        statements = []
        self.db.set_trace_callback(statements.append)
        first = self.bot.send("alice", "p", "my surprise party is Friday", private=True)
        second = self.bot.send("alice", "p", "which day did I say", private=True)
        command = self.bot.send("alice", "p", "remember that the party is Friday", private=True)
        self.db.set_trace_callback(None)
        self.assertEqual(statements, [])  # no reads or writes at all
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(first["memory_ids"], [])
        self.assertEqual(second["history_messages"], 2)
        self.assertIn("off", command["reply"])
        self.assertFalse(self.llm.calls[-1]["log"])
        self.bot.end_private("alice", "p")
        self.assertEqual(self.bot.private_history("alice", "p"), [])


class ContextAndFailureTests(Base):
    def test_history_is_trimmed_to_the_budget_newest_first(self):
        history = []
        for i in range(100):
            history += [{"role": "user", "content": f"q{i} " + "x" * 200},
                        {"role": "assistant", "content": f"a{i} " + "y" * 200}]
        messages, info = build_context(history, [], "now", INPUT_BUDGET)
        self.assertLessEqual(info["estimated_input_tokens"], INPUT_BUDGET)
        self.assertEqual(info["estimated_input_tokens"],
                         sum(estimate_tokens(m["content"]) for m in messages))
        self.assertGreater(info["dropped_messages"], 0)
        self.assertEqual(info["history_messages"] % 2, 0)
        self.assertEqual(messages[-2]["content"][:3], "a99")
        with self.assertRaises(ValueError):
            build_context([], [], "x" * 2000, 100)

    def test_model_failure_stores_nothing(self):
        bot = ChatBot(self.store, FakeLLM(fail=True))
        result = bot.send("alice", "s", "hello")
        self.assertEqual(result["type"], "error")
        self.assertEqual(self.count("messages"), 0)

    def test_lexical_fallback_when_embeddings_unavailable(self):
        store = ChatStore(self.db, BrokenEmbedder())
        bot = ChatBot(store, self.llm)
        saved = bot.send("alice", "s", "remember that my coffee milk is oat")["saved_id"]
        result = bot.send("alice", "s", "what coffee do I drink")
        self.assertEqual((result["retrieval"], result["memory_ids"]), ("lexical", [saved]))

    def test_embedder_load_failure_is_reported_not_raised(self):
        broken = Embedder("unused")
        with patch.dict("sys.modules", {"sentence_transformers": None}):
            self.assertIsNone(broken.encode(["x"]))
        self.assertIn(broken.error, {"ImportError", "ModuleNotFoundError"})

    def test_validation(self):
        for user, session, message in (("", "s", "hi"), ("a", "", "hi"), ("a", "s", " "),
                                       ("a", "s", "x" * 2001)):
            with self.assertRaises(ValueError):
                self.bot.send(user, session, message)
        self.assertIn("1-1000", self.bot.send("a", "s", "remember that " + "x" * 1500)["reply"])
        self.assertIn("no memory", self.bot.send("a", "s", "forget " + "9" * 30)["reply"])


class ClientTests(unittest.TestCase):
    def test_loopback_only_and_private_calls_write_no_telemetry(self):
        with self.assertRaises(ValueError):
            llm_module.OllamaLLM(url="http://example.com:11434")
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "events.jsonl"
            with patch.dict(os.environ, {"LLM_EVENTS_PATH": str(log)}):
                client = llm_module.OllamaLLM(url="http://127.0.0.1:1", timeout=2)
                from chatbot import Reply
                secret = [{"role": "user", "content": "secret words"}]
                with self.assertRaises(llm_module.LLMError):
                    client.generate(secret, Reply, log=False)
                self.assertFalse(log.exists())
                with self.assertRaises(llm_module.LLMError):
                    client.generate(secret, Reply)
                line = log.read_text(encoding="utf-8")
        self.assertNotIn("secret", line)
        self.assertEqual(json.loads(line)["project"], "persistent-memory-chatbot")


class AppTests(unittest.TestCase):
    def test_streamlit_app_save_use_forget_and_private(self):
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            self.skipTest("streamlit not installed")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ui.db"
            with patch.dict(os.environ, {"CHAT_DB": str(path)}), \
                    patch.object(llm_module, "OllamaLLM", lambda: FakeLLM()), \
                    patch.object(embedder_module, "Embedder", lambda name: FakeEmbedder()):
                app = AppTest.from_file("app.py", default_timeout=60).run()
                app.chat_input[0].set_value("remember that my coffee milk is oat").run()
                self.assertFalse(app.exception)
                self.assertTrue(any("oat" in t.value for t in app.sidebar.text))
                app.sidebar.button[0].click().run()  # New session
                app.chat_input[0].set_value("which milk is in my coffee").run()
                self.assertIn("memories used: [1]", " ".join(c.value for c in app.caption))
                app.sidebar.toggle[0].set_value(True).run()
                before = path.read_bytes()
                app.chat_input[0].set_value("private thought").run()
                self.assertFalse(app.exception)
                self.assertEqual(path.read_bytes(), before)
                app.sidebar.toggle[0].set_value(False).run()
                app.sidebar.toggle[0].set_value(True).run()
                self.assertFalse(any("private thought" in t.value for t in app.text))
                app.sidebar.toggle[0].set_value(False).run()
                next(b for b in app.sidebar.button if b.label == "Forget").click().run()
                self.assertFalse(app.exception)
                with closing(sqlite3.connect(path)) as db:
                    self.assertEqual(db.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 0)


if __name__ == "__main__":
    unittest.main()
