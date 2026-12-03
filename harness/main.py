"""
My Coding Harness - Python (Phases 0, 1 and 2)
==============================================

Run one prompt:   python harness/main.py -p "your prompt"
Chat mode:        python harness/main.py

Settings (from environment variables or a .env file):
    LLM_BASE_URL   e.g. https://api.groq.com/openai/v1
    LLM_API_KEY    your key from the provider's website
    LLM_MODEL      a model name from the provider, e.g. openai/gpt-oss-120b
"""

import argparse
import json
import os
import platform
import re
import sys
import time
import urllib.error
import urllib.request

MAX_STEPS = 20   # the agent loop never runs more than this many rounds


def load_dotenv(path):
    """
    Tiny .env loader: reads KEY=VALUE lines into os.environ.
    It never overwrites a variable that is already set (the test runner
    sets LLM_BASE_URL etc. to point at a fake server).
    """
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class LLMError(Exception):
    """Raised for any problem when talking to the model."""


# ---------------------------------------------------------------------------
# Tools (Phase 1 + list_files)
# ---------------------------------------------------------------------------

# The "menu" we show the model: name, description and argument schema.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from the project and return its contents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file, relative to the project folder",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List the files and folders in a directory of the project.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory to list, relative to the project folder. Use '.' for the current folder.",
                    }
                },
                "required": [],
            },
        },
    },
]


def read_file(path):
    """Return the text of a file, or an error message (never crash)."""
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except OSError as e:
        return f"Error: could not read {path}: {e}"


def list_files(path="."):
    """List the files and folders in a directory, or return an error message."""
    folder = path or "."
    try:
        names = sorted(os.listdir(folder))
    except OSError as e:
        return f"Error: could not list {folder}: {e}"
    skip = {".git", "__pycache__", "node_modules"}
    lines = []
    for name in names:
        if name in skip:
            continue
        is_dir = os.path.isdir(os.path.join(folder, name))
        lines.append(name + "/" if is_dir else name)
    return "\n".join(lines) or "(empty folder)"


# Maps a tool name to the real Python function.
TOOL_FUNCTIONS = {"read_file": read_file, "list_files": list_files}


def execute_tool(name, arguments_json):
    """Run a tool and ALWAYS return a string. Failures become 'Error: ...'."""
    try:
        args = json.loads(arguments_json)
        if name not in TOOL_FUNCTIONS:
            return "Error: unknown tool " + name
        return str(TOOL_FUNCTIONS[name](**args))
    except json.JSONDecodeError as e:
        return f"Error: bad JSON in arguments for {name}: {e}"
    except TypeError as e:
        return f"Error: bad arguments for {name}: {e}"
    except Exception as e:
        return f"Error: {name} failed: {e}"


# ---------------------------------------------------------------------------
# Talking to the model (Phase 0)
# ---------------------------------------------------------------------------

def call_llm(base_url, api_key, model, messages, tools=None):
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": messages,
    }
    if tools:
        body["tools"] = tools
    payload = json.dumps(body).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer " + api_key,
        "User-Agent": "my-coding-harness/0.1",   # keep this one
    }

    max_tries = 3
    for attempt in range(max_tries):
        request = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as e:            # server answered with 4xx/5xx
            error_text = e.read().decode("utf-8", errors="replace")
            if e.code == 429 and attempt < max_tries - 1:
                # Rate limited: wait as long as the server asks (capped), then retry.
                wait = 2
                match = re.search(r"try again in ([\d.]+)s", error_text)
                if match:
                    wait = min(float(match.group(1)) + 1, 60)
                print(f"Rate limited, waiting {wait:.0f}s...", file=sys.stderr)
                time.sleep(wait)
                continue
            raise LLMError(f"API error {e.code}: {error_text}")
        except (urllib.error.URLError, OSError, TimeoutError) as e:   # server not reachable
            raise LLMError(f"Could not reach the server: {e}")


def print_usage(data):
    """Token counts go to stderr so stdout holds only the answer."""
    usage = data.get("usage", {})
    print(
        f"[tokens: {usage.get('prompt_tokens', '?')} in, "
        f"{usage.get('completion_tokens', '?')} out]",
        file=sys.stderr,
    )


# ---------------------------------------------------------------------------
# The agent (Phase 2)
# ---------------------------------------------------------------------------

def build_system_prompt():
    return (
        "You are a coding assistant running in the user's terminal.\n"
        f"The current working directory is {os.getcwd()}. "
        f"The operating system is {platform.system()}.\n"
        "You can use tools to read files and list the files in a folder. "
        "Use them instead of guessing.\n"
        "Keep your answers short."
    )


def agent_loop(cfg, messages):
    """Keep calling the model and running tools until it answers with plain text."""
    for _ in range(MAX_STEPS):
        data = call_llm(cfg["base_url"], cfg["api_key"], cfg["model"], messages, TOOLS)
        message = data["choices"][0]["message"]
        print_usage(data)

        # Add the assistant message to the history exactly as received
        # (only role, content and tool_calls).
        tool_calls = message.get("tool_calls")
        entry = {"role": "assistant", "content": message.get("content")}
        if tool_calls:
            entry["tool_calls"] = tool_calls
        messages.append(entry)

        if not tool_calls:                      # no tool requested -> the task is done
            return message.get("content") or ""

        for call in tool_calls:                 # there can be several in ONE response
            name = call["function"]["name"]
            arguments = call["function"]["arguments"]
            print(f"  -> {name}({arguments})", file=sys.stderr)
            result = execute_tool(name, arguments)
            messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": result,
            })

    return "Stopped: reached the step limit."


HELP_TEXT = (
    "Commands:\n"
    "  /help   show this list\n"
    "  /clear  forget the conversation\n"
    "  /exit   quit"
)


def handle_input(line, cfg, messages):
    """Handle one line of input. Returns True if the program should quit."""
    if line.startswith("/"):                    # slash commands never go to the model
        cmd = line.split()[0]
        if cmd == "/exit":
            return True
        if cmd == "/clear":
            del messages[1:]                    # keep only the system message
            print("Conversation cleared.")
        elif cmd == "/help":
            print(HELP_TEXT)
        else:
            print("Unknown command: " + cmd)
        return False

    messages.append({"role": "user", "content": line})
    print(agent_loop(cfg, messages))
    return False


def main():
    load_dotenv(".env")
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))
    cfg = {
        "base_url": os.environ.get("LLM_BASE_URL", ""),
        "api_key": os.environ.get("LLM_API_KEY", ""),
        "model": os.environ.get("LLM_MODEL", ""),
    }
    if not cfg["base_url"] or not cfg["model"]:
        print("Error: please set LLM_BASE_URL and LLM_MODEL (see .env.example).", file=sys.stderr)
        return 1

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--prompt", help="run one prompt and exit (omit for chat mode)")
    args = parser.parse_args()

    # ONE messages list for the whole session = the conversation's memory.
    messages = [{"role": "system", "content": build_system_prompt()}]

    # One-shot mode: run a single line and exit.
    if args.prompt is not None:
        try:
            handle_input(args.prompt.strip(), cfg, messages)
        except LLMError as e:
            print("Error: " + str(e), file=sys.stderr)
            return 1
        return 0

    # Chat mode: read a line, run it, repeat.
    while True:
        try:
            line = input("> ")
        except EOFError:                        # input ended -> stop cleanly
            break
        line = line.strip()
        if not line:
            continue
        try:
            if handle_input(line, cfg, messages):
                break
        except LLMError as e:
            print("Error: " + str(e), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())