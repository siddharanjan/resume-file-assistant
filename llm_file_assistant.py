"""
llm_file_assistant.py - a chat assistant that can work with resume files.

It hands the four tools from fs_tools.py to an LLM (through OpenRouter) using
tool calling. The model decides which tool(s) to call for each request, we run
them locally, send the results back, and repeat until it has a final
answer.

Usage:
    export OPENROUTER_API_KEY=your-key
    python llm_file_assistant.py                      # interactive chat
    python llm_file_assistant.py "Find resumes mentioning Python"
"""

import json
import os
import sys

import openai

import fs_tools

MODEL_NAME = "openai/gpt-4o-mini"
BASE_URL = "https://openrouter.ai/api/v1"
MAX_TOOL_ROUNDS = 15  # safety net so a confused model can't loop forever

SYSTEM_PROMPT = (
    "You are a helpful assistant that manages resume files. Resumes live in "
    "the 'resumes' folder unless the user says otherwise. Use the provided "
    "tools to list, read, search and write files rather than guessing at "
    "their contents. When asked to summarise a resume, read it first, then "
    "save the summary with write_file (put summaries in the 'summaries' "
    "folder). Keep answers concise."
)

# Tool definitions. Each is wrapped in OpenAI's format below.
TOOLS = [
    {
        "name": "read_file",
        "description": "Read a resume file (PDF, TXT or DOCX) and return its text content and metadata.",
        "parameters": {
            "type": "object",
            "properties": {
                "filepath": {"type": "string", "description": "Path to the file, e.g. resumes/john_doe.pdf"}
            },
            "required": ["filepath"],
        },
    },
    {
        "name": "list_files",
        "description": "List files in a directory with name, size and modified date. Optionally filter by extension.",
        "parameters": {
            "type": "object",
            "properties": {
                "directory": {"type": "string", "description": "Directory to list, e.g. resumes"},
                "extension": {"type": "string", "description": "Optional extension filter such as .pdf or txt"},
            },
            "required": ["directory"],
        },
    },
    {
        "name": "write_file",
        "description": "Write text to a file, creating folders if needed. Overwrites existing files.",
        "parameters": {
            "type": "object",
            "properties": {
                "filepath": {"type": "string", "description": "Where to save the file"},
                "content": {"type": "string", "description": "Text to write"},
            },
            "required": ["filepath", "content"],
        },
    },
    {
        "name": "search_in_file",
        "description": "Case-insensitive keyword search in one file. Returns matches with surrounding text.",
        "parameters": {
            "type": "object",
            "properties": {
                "filepath": {"type": "string", "description": "File to search"},
                "keyword": {"type": "string", "description": "Word or phrase to look for"},
            },
            "required": ["filepath", "keyword"],
        },
    },
]

OPENAI_TOOLS = [{"type": "function", "function": tool} for tool in TOOLS]

# Map tool names to the real Python functions.
TOOL_FUNCTIONS = {
    "read_file": fs_tools.read_file,
    "list_files": fs_tools.list_files,
    "write_file": fs_tools.write_file,
    "search_in_file": fs_tools.search_in_file,
}


def run_tool(name, args):
    """Execute one tool call and return the result as a JSON string."""
    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        return json.dumps({"success": False, "error": "Unknown tool: " + name})
    try:
        return json.dumps(func(**args))
    except TypeError as e:  # wrong/missing arguments from the model
        return json.dumps({"success": False, "error": "Bad arguments: {}".format(e)})


def chat(client, messages):
    """Send the conversation to the model and keep servicing tool calls until
    it replies with plain text. Mutates `messages` and returns the answer."""
    for _ in range(MAX_TOOL_ROUNDS):
        response = client.chat.completions.create(
            model=MODEL_NAME,
            max_tokens=2048,
            tools=OPENAI_TOOLS,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + messages,
        )
        message = response.choices[0].message

        if not message.tool_calls:
            answer = message.content or ""
            messages.append({"role": "assistant", "content": answer})
            return answer

        messages.append(
            {
                "role": "assistant",
                "content": message.content,
                "tool_calls": [call.model_dump() for call in message.tool_calls],
            }
        )
        # Every tool call needs a matching "tool" message in reply.
        for call in message.tool_calls:
            name, raw_args = call.function.name, call.function.arguments
            print("  [tool] {}({})".format(name, raw_args))
            try:
                result = run_tool(name, json.loads(raw_args or "{}"))
            except json.JSONDecodeError as e:
                result = json.dumps({"success": False, "error": "Bad arguments: {}".format(e)})
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    return "Stopped: too many tool calls in a row."


def make_client():
    """Build a client that talks to OpenRouter using only OPENROUTER_API_KEY."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        sys.exit("Set OPENROUTER_API_KEY first.")
    return openai.OpenAI(base_url=BASE_URL, api_key=key)


def main():
    client = make_client()
    messages = []

    # One-shot mode: python llm_file_assistant.py "your question"
    if len(sys.argv) > 1:
        messages.append({"role": "user", "content": " ".join(sys.argv[1:])})
        print(chat(client, messages))
        return

    print("Resume assistant ready. Type 'quit' to exit.")
    while True:
        try:
            query = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if query.lower() in ("quit", "exit"):
            break
        if not query:
            continue
        messages.append({"role": "user", "content": query})
        print("\nAssistant: " + chat(client, messages))


if __name__ == "__main__":
    try:
        main()
    except openai.AuthenticationError:
        sys.exit("OpenRouter rejected OPENROUTER_API_KEY.")
