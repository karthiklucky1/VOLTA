# VOLTA — VS Code Setup & mini-GPT Integration Guide

---

## Part 1: Running VOLTA in VS Code

### Step 1 — Open the project

1. Open **VS Code**
2. Go to **File → Open Folder**
3. Select the `volta/` folder (wherever you saved it from Cowork)

You should see this structure in the Explorer panel:
```
volta/
├── main.py
├── config.py
├── pipeline.py
├── query/
├── cache/
├── model/
├── verification/
├── agents/
├── evidence/
├── decision/
├── ui/
├── background/
└── utils/
```

---

### Step 2 — Create a virtual environment

Open the **VS Code terminal** (`Ctrl + `` ` `` ` or View → Terminal) and run:

```bash
# Create the venv inside the volta folder
python -m venv .venv
```

Then activate it:

**Windows:**
```bash
.venv\Scripts\activate
```

**Mac / Linux:**
```bash
source .venv/bin/activate
```

You should see `(.venv)` at the start of your terminal prompt.

---

### Step 3 — Install dependencies

VOLTA itself needs only the Python standard library (no pip installs).
But to connect your mini-GPT you'll need PyTorch:

```bash
# Standard library only (for the mock demo)
# No installs needed — just run it

# When you add your real mini-GPT model:
pip install torch
pip install tiktoken      # if your tokenizer uses tiktoken (GPT-style)
# OR
pip install transformers  # if you used HuggingFace tokenizer
```

---

### Step 4 — Set the Python interpreter

Press `Ctrl + Shift + P` → type **"Python: Select Interpreter"**
→ Choose the one that shows `.venv` (should say something like `./.venv/Scripts/python`)

---

### Step 5 — Run the demo

**Option A — Terminal:**
```bash
python main.py
```

**Option B — VS Code Run button:**
- Open `main.py`
- Press **F5** or click the ▶ button at the top right
- VS Code will ask you to select a debug config — choose **"Python File"**

**Option C — Create a launch.json (recommended):**

Press `Ctrl + Shift + P` → "Debug: Open launch.json" → paste this:

```json
{
    "version": "0.2.0",
    "configurations": [
        {
            "name": "Run VOLTA Demo",
            "type": "python",
            "request": "launch",
            "program": "${workspaceFolder}/main.py",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "env": {}
        }
    ]
}
```

Save, then press **F5** to run.

---

### Step 6 — Expected output

You should see 5 scenarios run in the terminal with coloured output:

```
SCENARIO 1: Correct Factual Answer → VERIFIED      ✓
SCENARIO 2: Incorrect Answer       → UPDATED       ✏
SCENARIO 3: Opinion Query          → UPDATED (A→B→C path)
SCENARIO 4: Cache Hit              → VERIFIED (0.4ms)
SCENARIO 5: Dark matter            → UNABLE_TO_VERIFY
```

---

## Part 2: Connecting your mini-GPT

The **only file you need to change** is `model/draft_model.py`.

VOLTA's `DraftModelLayer` is the single integration point.
Everything else (cache, verification, decision layer) stays identical.

### What VOLTA expects from the model

```python
async def generate(query_result: QueryResult) -> DraftAnswer:
    ...
    return DraftAnswer(
        text                = "The answer text here",
        token_probs         = [0.9, 0.85, 0.92, ...],  # one prob per token
        sequence_confidence = 0.89,   # geometric mean of token_probs
        entropy_score       = 0.12,   # average token entropy
    )
```

That's the entire contract. See `model/minigpt_adapter.py` for the
drop-in replacement that wires your model in.

---

## Part 3: Folder layout after integration

```
volta/
├── main.py
├── config.py
├── pipeline.py
├── model/
│   ├── __init__.py
│   ├── draft_model.py          ← keep (fallback mock)
│   └── minigpt_adapter.py      ← NEW: your real model goes here
├── mini_gpt/                   ← clone your repo here
│   └── (karthiklucky/mini-gpt files)
...
```

Clone your repo:
```bash
# From inside the volta/ folder:
git clone https://github.com/karthiklucky/mini-gpt mini_gpt
```

Then follow the instructions in `model/minigpt_adapter.py`.
