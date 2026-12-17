# Local Agent Conversations

Run from this directory on Ubuntu. The defaults are tuned for a single NVIDIA A40.

```bash
python3 main.py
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
| `/stop` | Stop the session and shut down the model server |

## 2. Two agents talk

Enter a role for each agent and a starting sentence or topic. Roles can be names such as **Urban planner** or short descriptions of how the agents should participate. Agent 1 opens the discussion, then Agent 2 responds. Each round streams one reply per agent.

| At the prompt | Action |
| --- | --- |
| **Enter** | Run one more round |
| **R**, then Enter | Clear the conversation and enter new roles and an opening |
| **M**, then Enter | Return to the mode menu |
| **S**, then Enter | Stop the session and shut down the model server |

Use **Ctrl+C** to exit during generation or setup. Restarting and switching modes keep the model loaded and start a fresh conversation. The terminal keeps its normal scrollback, and the app keeps conversation history in memory only. Long conversations retain as many recent rounds or exchanges as fit in the context window.
