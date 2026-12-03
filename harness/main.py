
"""
My Coding Harness - Python (Phase 0 + Phase 1)
==============================================

Phase 0:
- Connect to an LLM API
- Accept prompts through command-line arguments
- Handle HTTP and network errors
- Display token usage

Phase 1:
- Define the read_file tool
- Allow the LLM to request tool execution
- Execute requested tools
- Send tool results back to the LLM
"""

import json
import os
import sys
import urllib.error
import urllib.request


# ==========================================
# PHASE 1: TOOL DEFINITIONS
# ==========================================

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
                        "description": "Path to the file, relative to the project folder"
                    }
                },
                "required": ["path"]
            }
        }
    }
]


# ==========================================
# ERROR HANDLING
# ==========================================

class LLMError(Exception):
    """Raised when an LLM request fails."""
    pass


# ==========================================
# LOAD ENVIRONMENT VARIABLES
# ==========================================

def load_dotenv(path):
    """Load KEY=VALUE lines without overwriting existing variables."""

    if not os.path.exists(path):
        return

    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)

            os.environ.setdefault(
                key.strip(),
                value.strip().strip('"').strip("'")
            )


# ==========================================
# PHASE 0: CALL THE LLM
# ==========================================

def call_llm(base_url, api_key, model, messages, tools=None):
    """Send a Chat Completions request and return the JSON response."""

    url = base_url.rstrip("/") + "/chat/completions"

    body = {
        "model": model,
        "messages": messages
    }

    # Include tool definitions when provided
    if tools:
        body["tools"] = tools

    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + api_key,
            "User-Agent": "my-coding-harness/0.1"
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(
                response.read().decode("utf-8")
            )

    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8", errors="replace")

        raise LLMError(
            f"API error {e.code}: {error_body}"
        ) from e

    except urllib.error.URLError as e:
        raise LLMError(
            f"Could not reach the LLM server: {e.reason}"
        ) from e

    except (TimeoutError, OSError) as e:
        raise LLMError(
            f"Network error: {e}"
        ) from e

    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise LLMError(
            f"Invalid response from LLM server: {e}"
        ) from e


# ==========================================
# PHASE 1: READ FILE TOOL
# ==========================================

def read_file(path):
    """Read a text file and return its contents."""

    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    except OSError as e:
        return f"Error: {e}"


# ==========================================
# TOOL REGISTRY
# ==========================================

TOOL_FUNCTIONS = {
    "read_file": read_file
}


# ==========================================
# EXECUTE REQUESTED TOOL
# ==========================================

def execute_tool(name, arguments_json):
    """Parse tool arguments and execute the requested function."""

    try:
        arguments = json.loads(arguments_json)

        if name not in TOOL_FUNCTIONS:
            return f"Error: unknown tool {name}"

        return TOOL_FUNCTIONS[name](**arguments)

    except (json.JSONDecodeError, TypeError, KeyError) as e:
        return f"Error executing tool: {e}"


# ==========================================
# PHASE 0 + PHASE 1: MAIN PROGRAM
# ==========================================

def main():

    # Load .env from current directory and repository root
    load_dotenv(".env")

    load_dotenv(
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..",
            ".env"
        )
    )

    # Read API configuration
    base_url = os.environ.get("LLM_BASE_URL", "")
    api_key = os.environ.get("LLM_API_KEY", "")
    model = os.environ.get("LLM_MODEL", "")

    if not base_url or not model:
        print(
            "Error: please set LLM_BASE_URL and LLM_MODEL (see .env.example).",
            file=sys.stderr
        )
        return 1

    # Read prompt from command line
    if "-p" in sys.argv:
        try:
            prompt_index = sys.argv.index("-p")
            prompt = sys.argv[prompt_index + 1]

        except IndexError:
            print("Error: -p requires a prompt.", file=sys.stderr)
            return 1

    elif "--prompt" in sys.argv:
        try:
            prompt_index = sys.argv.index("--prompt")
            prompt = sys.argv[prompt_index + 1]

        except IndexError:
            print("Error: --prompt requires a prompt.", file=sys.stderr)
            return 1

    else:
        prompt = "Say hello in one short sentence."

    # Initial conversation
    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    try:

        # First API request: send prompt and available tools
        data = call_llm(
            base_url,
            api_key,
            model,
            messages,
            TOOLS
        )

        message = data["choices"][0]["message"]

        # Check whether the model requested a tool
        tool_calls = message.get("tool_calls", [])

        if tool_calls:

            # Preserve the assistant's original tool-call message
            messages.append({
                "role": message["role"],
                "content": message.get("content"),
                "tool_calls": tool_calls
            })

            # Execute each requested tool
            for tool_call in tool_calls:

                name = tool_call["function"]["name"]
                arguments = tool_call["function"]["arguments"]

                # Display tool execution on stderr
                print(
                    f"  -> {name}({arguments})",
                    file=sys.stderr
                )

                # Run the requested function
                result = execute_tool(name, arguments)

                # Add tool result to conversation history
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": str(result)
                })

            # Second API request: send tool results back to LLM
            data = call_llm(
                base_url,
                api_key,
                model,
                messages,
                TOOLS
            )

        # Print final model response
        reply = data["choices"][0]["message"]["content"]

        print(reply or "")

        # Display token usage separately
        usage = data.get("usage", {})

        if usage:
            prompt_tokens = usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("completion_tokens", 0)

            print(
                f"[tokens: {prompt_tokens} in, "
                f"{completion_tokens} out]",
                file=sys.stderr
            )

        return 0

    except LLMError as e:

        print(
            f"Error: {e}",
            file=sys.stderr
        )

        return 1

    except (KeyError, IndexError, TypeError) as e:

        print(
            f"Error: Unexpected response format from LLM: {e}",
            file=sys.stderr
        )

        return 1


# ==========================================
# PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":
    sys.exit(main())
