# Resume File Assistant

A small command-line assistant that lets an LLM (GPT-4o mini via OpenRouter) work with resume
files through tool calling. You ask in plain English; the model decides which
file tools to call, the tools run locally, and the model answers using the results.

## Project layout

```
fs_tools.py            # the four file tools (read, list, write, search)
llm_file_assistant.py  # OpenRouter integration + chat loop
resumes/               # 8 dummy resumes (3 PDF, 3 TXT, 2 DOCX)
requirements.txt
```

## Setup

Python 3.9+ is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OPENROUTER_API_KEY=your-openrouter-key
```

## Usage

Interactive chat:

```bash
python llm_file_assistant.py
```

Or a single question:

```bash
python llm_file_assistant.py "Find resumes mentioning Python experience"
```

Example queries:

- "Read all resumes in the resumes folder"
- "Find resumes mentioning Python experience"
- "Create a summary file for john_doe.pdf"
- "List only the PDF files"

Each tool call is printed as `[tool] name(args)` so you can see what the
model is doing. Summaries are saved to `summaries/`.

## The tools (`fs_tools.py`)

| Tool | Description |
| --- | --- |
| `read_file(filepath)` | Reads PDF / TXT / DOCX, returns `{success, content, metadata}` |
| `list_files(directory, extension=None)` | Lists files with name, size and modified date; optional extension filter |
| `write_file(filepath, content)` | Writes text, creating parent folders as needed |
| `search_in_file(filepath, keyword)` | Case-insensitive search, returns each match with surrounding context |

All tools return a dict with `success: False` and an `error` message
instead of raising, so the LLM can read the error and recover.
You can also use them directly:

```python
from fs_tools import read_file, search_in_file
print(search_in_file("resumes/john_doe.pdf", "python")["matches"])
```

## How the tool calling works

1. The tool schemas are sent to the model along with the user's message.
2. If the model replies with `tool_calls`, each one is run via `run_tool()`.
3. The results go back as `tool` messages and the model continues.
4. This repeats until the model gives a plain-text answer (capped at 15 rounds).

## Notes

- Scanned/image-only PDFs have no extractable text, so they come back empty (no OCR).
- The sample resumes are fictional.
