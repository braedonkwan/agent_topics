# Agent Conversations

The default model is GPT-6.2 Sol (`gpt-6.2-sol`). Set `OPENAI_API_KEY` in your environment and run from this directory.

```bash
python3 main.py
```

Both modes send prompts and recent conversation history to the OpenAI API under your project's API billing. [OpenAI API setup](https://developers.openai.com/api/docs/quickstart)

## Run on an NVIDIA A40

On Ubuntu, use the local Qwen model with the A40 settings.

```bash
python3 main.py --local
```

The first launch needs internet access and about 45 GB of free disk space. It downloads the pinned CUDA build of llama.cpp and the exact Qwen3-Coder-Next 80B Heretic Q3_K_L model, verifies the downloads, and stores them in `.local/`. Relaunch to resume an interrupted model download. Later sessions reuse the installed files and run locally.

The server uses a 16,384-token context with Flash Attention and processes one request at a time. It automatically chooses how many model layers to load onto the GPU, targeting 2 GiB of free GPU memory.

Pick a mode at startup. Both modes use the same local model.

## 1. Talk to an agent

Type a message and press **Enter** to send it. The agent replies and remembers the recent chat.

| At the prompt | Action |
| --- | --- |
| `/restart` | Clear the chat and start fresh |
| `/menu` | Return to the mode menu |
| `/stop` | End the session |

## 2. Two agents talk

Enter a role for each agent and a starting sentence or topic. Roles can be names such as **Urban planner** or short descriptions of how the agents should participate. Agent 1 opens the discussion, then Agent 2 responds. Each round streams one reply per agent.

| At the prompt | Action |
| --- | --- |
| **Enter** | Run one more round |
| **R**, then Enter | Clear the conversation and enter new roles and an opening |
| **M**, then Enter | Return to the mode menu |
| **S**, then Enter | End the session |

Use **Ctrl+C** to exit during generation or setup. Restarting and switching modes start a fresh conversation. The local model stays loaded until you exit. The terminal keeps its normal scrollback, and the app keeps conversation history in memory. Long conversations retain as many recent rounds or exchanges as fit in the app's 16,384-token context budget.
