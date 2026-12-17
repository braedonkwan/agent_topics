"""Chat with one agent or listen to two agents using the same local model."""

import argparse
from contextlib import contextmanager
import fcntl
from http.client import HTTPException
import json
import re
import signal
import sys
from urllib.error import HTTPError, URLError

from local_model import (
    CONTEXT_SIZE, LOCAL, MODEL, ModelError, install_model, install_runtime, serve,
)


AGENTS = ("Agent 1", "Agent 2")
MAX_REPLY_TOKENS = 320
MAX_ROLE_CHARS = 500
MAX_MESSAGE_CHARS = 2000
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def prompt_for(roles, opening, history, speaker):
    assignments = "\n".join(f"{agent}: {role}" for agent, role in roles.items())
    instructions = (
        f"You are {speaker} in a two-agent conversation. Follow your assigned role.\n\n"
        f"Assigned roles:\n{assignments}\n\n"
        "Use the opening sentence or topic to start the conversation. Once the other "
        "agent has spoken, respond to their latest contribution and build on the discussion. "
        "Write only your own next contribution, without a speaker label. "
        "Aim for about 100–200 words when the topic warrants it. "
        "Leave room for the other speaker to respond."
    )
    transcript = "\n\n".join(f"{name}: {reply}" for name, reply in history)
    conversation = f"Opening sentence or topic: {opening}"
    if transcript:
        conversation += f"\n\nConversation so far:\n{transcript}"
    return [
        {"role": "system", "content": instructions},
        {"role": "user", "content": conversation},
    ]


@contextmanager
def model_response(client, path, payload):
    try:
        with client.open(path, payload) as response:
            yield response
    except HTTPError as error:
        raise ModelError(f"The model server returned HTTP {error.code}.") from error
    except (URLError, OSError, HTTPException, ValueError, KeyError, TypeError) as error:
        raise ModelError("Could not read the response from the model server.") from error


def count_tokens(client, payload):
    with model_response(client, "/v1/chat/completions/input_tokens", payload) as response:
        tokens = json.load(response)["input_tokens"]
        if not isinstance(tokens, int) or tokens < 0:
            raise ValueError("Invalid input token count")
        return tokens


def discussion_payload(client, roles, opening, history, speaker):
    budget = CONTEXT_SIZE - MAX_REPLY_TOKENS - 32
    if not history:
        # Leave space for the first reply in Agent 2's prompt.
        budget -= MAX_REPLY_TOKENS + 128
    while True:
        payload = {"model": MODEL, "messages": prompt_for(roles, opening, history, speaker)}
        if count_tokens(client, payload) <= budget:
            return payload
        if len(history) < 2:
            raise ModelError("The roles and opening are too long. Restart with shorter inputs.")
        # Trim whole rounds so Agent 2 still receives Agent 1's current reply.
        del history[:2]


def stream_reply(client, payload, label):
    parts = []
    payload.update(stream=True, max_tokens=MAX_REPLY_TOKENS, temperature=0.7)
    print(f"\n[{label}]", flush=True)
    try:
        with model_response(client, "/v1/chat/completions", payload) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                event = json.loads(data)
                if "error" in event:
                    raise ModelError("The model reported an error while generating.")
                choices = event.get("choices", [])
                if not choices:
                    continue
                content = choices[0]["delta"].get("content")
                if content:
                    content = CONTROL_CHARS.sub("", content)
                    print(content, end="", flush=True)
                    parts.append(content)
            else:
                raise ModelError("The response ended before the model finished.")
    finally:
        if parts:
            print(flush=True)
    reply = "".join(parts).strip()
    if not reply:
        raise ModelError("The model returned an empty reply.")
    return reply


def get_conversation_input(label, max_chars):
    while True:
        value = CONTROL_CHARS.sub("", input(f"{label} > ")).strip()
        if not value:
            print("Enter a value to continue.")
        elif len(value) > max_chars:
            print(f"Keep this to {max_chars:,} characters or fewer.")
        else:
            return value


def get_action(*, retry=False):
    enter = "Retry reply" if retry else "Continue"
    print(f"\n[Enter] {enter}   [R] Restart   [M] Menu   [S] Stop", flush=True)
    while True:
        action = input("> ").strip().lower()
        if action in ("", "r", "restart", "m", "menu", "s", "stop"):
            return action[:1]
        print("Press Enter, R, M, or S.")


def choose_mode():
    print("\n[1] Talk to an agent   [2] Two agents talk   [S] Stop", flush=True)
    while True:
        mode = input("Mode > ").strip().lower()
        if mode in ("1", "2", "s"):
            return mode
        print("Enter 1, 2, or S.")


def direct_chat(client):
    print("\nType a message. Use /restart to clear the chat, /menu to switch modes, or /stop to quit.")
    history = []
    while True:
        message = get_conversation_input("You", MAX_MESSAGE_CHARS)
        command = message.lower()
        if command == "/menu":
            return "m"
        if command == "/stop":
            return "s"
        if command == "/restart":
            history.clear()
            print("Started a fresh chat.")
            continue

        payload = {"model": MODEL, "messages": history + [{"role": "user", "content": message}]}
        try:
            while count_tokens(client, payload) > CONTEXT_SIZE - MAX_REPLY_TOKENS - 32:
                # Drop an old user/assistant pair and keep the new message.
                if len(payload["messages"]) == 1:
                    raise ModelError("This message is too long for the model. Try a shorter message.")
                payload["messages"] = payload["messages"][2:]
            reply = stream_reply(client, payload, "Agent")
        except ModelError as error:
            print(f"\n{error}", file=sys.stderr, flush=True)
        else:
            history = payload["messages"] + [{"role": "assistant", "content": reply}]


def converse(client):
    while True:
        print(flush=True)
        roles = {agent: get_conversation_input(f"{agent} role", MAX_ROLE_CHARS) for agent in AGENTS}
        opening = get_conversation_input("Starting sentence or topic", MAX_MESSAGE_CHARS)
        history = []
        round_number = 1
        action = ""
        while not action:
            print(f"\n── Round {round_number} ──", flush=True)
            for speaker in AGENTS:
                while True:
                    try:
                        payload = discussion_payload(client, roles, opening, history, speaker)
                        reply = stream_reply(client, payload, f"{speaker} · {roles[speaker]}")
                        history.append((speaker, reply))
                    except ModelError as error:
                        print(f"\n{error}", file=sys.stderr, flush=True)
                        action = get_action(retry=True)
                        if not action:
                            continue
                    break
                if action:
                    break
            if not action:
                action = get_action()
                round_number += 1
        if action in ("m", "s"):
            return action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        mode = choose_mode()
        if mode == "s":
            print("Stopped.", flush=True)
            return 0
        LOCAL.mkdir(exist_ok=True)
        with (LOCAL / "session.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ModelError("A conversation is already running in this workspace.") from error
            executable = install_runtime()
            model_path = install_model()
            with serve(executable, model_path) as client:
                print("Qwen3-Coder-Next 80B Heretic · Q3_K_L", flush=True)
                while mode != "s":
                    action = direct_chat(client) if mode == "1" else converse(client)
                    mode = choose_mode() if action == "m" else action
    except (EOFError, KeyboardInterrupt):
        pass
    except (ModelError, OSError) as error:
        print(f"\n{error}", file=sys.stderr)
        return 1
    print("\nStopped.", flush=True)
    return 0


def handle_shutdown(_signum, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGHUP, handle_shutdown)
    signal.signal(signal.SIGTERM, handle_shutdown)
    sys.exit(main())
