# Chatbot with memory you control

A chat assistant on a local LLM that remembers facts across sessions, but only the ones you
tell it to save, lets you see and delete them, and offers a private mode that stores
nothing. Useful where "what does this assistant know about me?" needs a concrete answer.

```mermaid
flowchart TD
    U[Message] --> C{Memory command?}
    C -->|remember / list / forget / clear| DB[(SQLite, per user)]
    C -->|no| R[Retrieve: MiniLM cosine, word-overlap fallback]
    DB --> R
    R --> B[Context builder: facts + newest turns within token budget]
    H[(History per user and session)] --> B
    B --> L[qwen3:4b via Ollama]
    L --> S[Store turn and which memories informed it]
    S --> H
    P[Private mode] --> M[In-process history only] --> L
```

## Setup and run

Python 3.11, [Ollama](https://ollama.com) with `ollama pull qwen3:4b`.

```sh
pip install -r requirements.txt
streamlit run app.py --server.port 8309
python chatbot.py --user alice --session one          # terminal chat
python chatbot.py --user alice --private              # persists nothing
python -m pytest -q                                   # real-model tests skip when unavailable
```

The embedding model (`all-MiniLM-L6-v2`) downloads on first use; `EMBEDDING_MODEL` can point
to a local folder. If it cannot be loaded, retrieval falls back to word overlap and says so.
Settings are listed in `.env.example` (environment variables; the file is not auto-loaded).

## Memory controls

| Say | Effect |
|---|---|
| `remember that ...` or `/remember ...` | save a fact |
| `/memories`, `what do you remember about me?` | list your facts |
| `forget 3` | delete fact 3 |
| `forget about my coffee` | delete it if exactly one fact matches, otherwise list the matches |
| `/clear confirm` | delete all your facts and chat history |

Commands are parsed by code. The model cannot save or delete anything.

## Design points

- **Forgetting removes derived text.** Each turn records which facts were in its prompt.
  Forgetting a fact deletes, in every session of that user, the chat history from the first
  such turn onward, because later replies may repeat it. SQLite `secure_delete` overwrites
  the removed rows. A reply that was still being generated while one of its facts (or its
  history) was forgotten is discarded, not stored. The purge is a database trigger, so it
  also applies when the older `memory_bot.py` CLI deletes a fact from the chat database (an
  earlier version left the history behind there).
- **Isolation.** Every query filters by user; history is also keyed by session.
- **Context window.** The model runs with 4096 tokens. Input is limited to 3496 (estimated
  at 3 characters per token), facts to about 400, and the oldest turns are dropped first.
- **Private mode** neither reads nor writes the database and writes no telemetry. Its
  history lives in process memory and is discarded on leaving.
- **Telemetry** for normal turns (latency and token counts, never text) goes to
  `runs/llm_events.jsonl`.

## Demonstrated and measured

`python demo.py` records a real-model run in `results/demo.json`. A preference saved in one
session was used in a later one, another user received none of it, and after `forget` it was
neither in the reply, in the prompt sent to the model, nor in the database file. Private
turns left the database file byte-for-byte unchanged. All 8 recorded checks passed. In the
context test, 160 stored messages were trimmed to the newest 38, and Ollama measured 2339
input tokens against an estimate of 3427 (budget 3496), so the estimate errs on the safe side.

`python evaluate.py` writes `results/eval.json` (`eval_cases.json`: 12 facts, 18 queries,
8 conversations).

| Retrieval (14 answerable, 4 unrelated queries) | Embeddings | Word overlap |
|---|---|---|
| Right fact ranked first | 13 / 14 | 3 / 14 |
| Unrelated query returns nothing | 4 / 4 | 4 / 4 |

| Conversation with `qwen3:4b` | Result |
|---|---|
| Saved fact used in a new session | 8 / 8 |
| Fact in the prompt after `forget` | 0 / 8 |
| Fact in the reply after `forget` | 0 / 8 |
| Model time per reply, median / max | 2.6 s / 4.7 s |

Latency is from a Windows 11 laptop (RTX 3050 4 GB) with other work also on the machine.

The first run (`results/eval_run1.json`) scored 7 / 8 on the reply-after-forget check: the
model listed "oat milk" among generic options although no memory had been retrieved. A
keyword search on a common phrase cannot separate recall from a suggestion, so the cases now
use distinctive values and also inspect the prompt. The similarity threshold (0.25) was not
tuned on these cases.

## Trade-offs

- Explicit saving is predictable and auditable, but the bot will not pick up a preference
  you merely mention.
- Deleting history from the first affected turn can remove unrelated later messages. That
  was chosen over leaving a paraphrase of a forgotten fact behind.
- Old turns are dropped, not summarised: a summary would be another place a forgotten fact
  could survive.
- Vectors are compared in Python, which is fine for hundreds of facts per user, not millions.

## Limitations

- User names are labels, not authentication. Anyone using the app can pick any name, so
  `.streamlit/config.toml` makes the UI listen on 127.0.0.1 only.
- The database is not encrypted. Do not store sensitive data.
- A fact you typed in ordinary chat before saving it stays in that session's history until
  `/clear confirm`.
- A chat message that starts with "forget" is treated as a command.
- `secure_delete` does not cover backups, filesystem snapshots or SSD wear levelling.
- Ollama receives the prompts, including private-mode ones; this project does not control
  what the server itself logs.
- The model often answers by repeating a fact in the user's words ("I only drink ...")
  instead of "You only drink ...", despite an instruction in the system prompt.
- English only; the token count is an estimate; one local user at a time was tested.

## Earlier offline version

`memory_bot.py` (with `local_model.py`) is the original command-line version with word-overlap
retrieval. It is kept with its tests, and `chatbot.py` builds on its storage class. Do not
point its `--endpoint` option at Ollama: that route cannot set the context size this
model needs; use `chatbot.py`.
