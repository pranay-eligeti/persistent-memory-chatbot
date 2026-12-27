# 30-second demonstration

Needs Ollama running with `qwen3:4b`. The embedding model downloads on first use, or set
`EMBEDDING_MODEL` to a local folder.

```sh
pip install -r requirements.txt
streamlit run app.py --server.port 8309
```

1. Type `remember that I only drink oat milk in my coffee`.
2. Press **New session**, then ask `Which milk should the barista use in my coffee?`.
   The caption under the reply shows which memory was used.
3. Press **Forget** next to the memory and ask again.
4. Turn on **Private conversation** and chat: nothing is written to the database.

Terminal alternative: `python chatbot.py --user alice --session one`

What to say: "The model never writes memory. Saving and deleting are commands handled by
code, and forgetting also deletes the chat turns that could repeat the fact."

Recorded run with checks: `results/demo.json` (`python demo.py`).
