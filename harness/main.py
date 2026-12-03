
"""
My Coding Harness - Python (Phase 0)
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request


class LLMError(Exception):
    """Raised when an LLM request fails."""
    pass


def load_dotenv(path):
    """Load environment variables without overwriting existing values."""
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


def call_llm(base_url, api_key, model, messages):
    """Send a Chat Completions request to the LLM."""

    url = base_url.rstrip("/") + "/chat/completions"

    body = {
        "model": model,
        "messages": messages,
    }

    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + api_key,
            "User-Agent": "my-coding-harness/0.1",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))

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


def main():

    # Load environment variables
    load_dotenv(".env")
    load_dotenv(
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..",
            ".env"
        )
    )

    base_url = os.environ.get("LLM_BASE_URL", "")
    api_key = os.environ.get("LLM_API_KEY", "")
    model = os.environ.get("LLM_MODEL", "")

    if not base_url or not model:
        print(
            "Error: please set LLM_BASE_URL and LLM_MODEL.",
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

    messages = [
        {"role": "user", "content": prompt}
    ]

    try:
        data = call_llm(base_url, api_key, model, messages)

        reply = data["choices"][0]["message"]["content"]
        print(reply)

        # Print token usage separately from the model's answer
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
        print(f"Error: {e}", file=sys.stderr)
        return 1

    except (KeyError, IndexError, TypeError) as e:
        print(
            f"Error: Unexpected response format from LLM: {e}",
            file=sys.stderr
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
