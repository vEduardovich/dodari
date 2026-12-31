# Dodari MCP

English | <a href='https://github.com/vEduardovich/dodari/blob/main/dodari_mcp/README.ko.md'>한국어</a> <br/>

Dodari 2 is a multilingual AI translator that translates EPUB, PDF, and TXT documents with genre-aware, context-sensitive accuracy.
This folder is the Dodari you connect to Claude, ChatGPT and Codex. The app is at [Dodari](https://github.com/vEduardovich/dodari).

## Tools

| Tool | What it does |
| --- | --- |
| `get_translation_guide` Get translation guide | Dodari's translation guide for the language, genre and tone. A glossary can be added |
| `split_text` Split text | Splits the text into numbered items |
| `finish_translation` Finish translation | Reports the numbers of missing or empty items, and when all are right, builds the `Translation` and the `Translation (Original)` |
| `translate_whole_book` Translate a whole book | Introduces the open-source program Dodari Translator, which translates a whole EPUB, PDF or long TXT book |

- The AI in the conversation does the translating. The server calls no AI model.
- Translates in any direction between `Korean` · `English` · `Japanese` · `Chinese` · `French` · `Italian` · `Dutch` · `Danish` · `Swedish` · `Norwegian` · `Arabic` · `Persian`
- Genres: IT & Engineering, Literature & Fiction, Humanities & Social Science, Business & Economics, Film & Script, General Document
- Tones: Narrative (~plain), Formal (~polite)

## Connecting

The Dodari MCP address is `https://finpin.himion.com/dodari/mcp`. If you run it on your own computer, it is `http://127.0.0.1:8000/mcp`.

- **Claude Code**

  ```bash
  claude mcp add --transport http dodari https://finpin.himion.com/dodari/mcp
  ```

- **Codex**

  ```bash
  codex mcp add dodari --url https://finpin.himion.com/dodari/mcp
  ```

- **Claude app/web**: Under Connectors in Settings, add `https://finpin.himion.com/dodari/mcp` as a custom connector.

Once connected, paste your text and ask for a translation.

```
Translate this text into Korean with Dodari, as a novel
```

## Running the server

```bash
docker build -t dodari-mcp .
docker run -p 8000:8000 dodari-mcp
```

To run it without Docker, use Python 3.12.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python server.py
```

- The MCP path is `/mcp`, and the health check path is `/health`.
- Change the port with the `DODARI_MCP_PORT` environment variable (default 8000) and the listening address with `DODARI_MCP_HOST` (default 0.0.0.0). The other values are in `settings.py`.
- Tests: `.venv/bin/python -m unittest discover tests`

## Your text

There are no outbound connections, no database and no file storage. Once a request is handled, none of the text is kept. Logs keep only the tool name, character counts and time taken.

## Files

| File | Contents |
| --- | --- |
| `server.py` | MCP connection |
| `tools.py` | Entry points of the four tools |
| `settings.py` | Values you can change |
| `dodari_core.py` | Translation functions taken from Dodari. Generated automatically, so do not edit it by hand |

## License

Apache License 2.0. [LICENSE](./LICENSE)
