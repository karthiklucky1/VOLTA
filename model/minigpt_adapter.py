"""
mini-GPT Adapter
─────────────────
Drop-in replacement for DraftModelLayer that uses your real mini-GPT
from github.com/karthiklucky/mini-gpt instead of the mock lookup table.

HOW TO USE
──────────
1. Clone your repo into the volta/ folder:
       git clone https://github.com/karthiklucky/mini-gpt mini_gpt

2. Look at your mini-GPT repo and find:
       - The model class name         (e.g. GPTLanguageModel, MiniGPT, GPT)
       - The checkpoint file path     (e.g. mini_gpt/model.pt, mini_gpt/weights/best.pt)
       - The tokenizer type           (tiktoken, CharTokenizer, HuggingFace, custom)
       - The generate() function signature

3. Fill in the THREE sections marked with:
       # ▶▶ FILL IN: ...

4. In pipeline.py, change the import from:
       from model.draft_model import DraftModelLayer
   to:
       from model.minigpt_adapter import MiniGPTAdapter as DraftModelLayer

That's it. No other files change.
"""

from __future__ import annotations

import asyncio
import importlib.util
import math
import sys
import os
from typing import List, Tuple

import sentencepiece as spm
import torch

from utils.models import DraftAnswer, QueryResult
from utils.helpers import geometric_mean, token_entropy
from utils.logging import get_logger

logger = get_logger("model.minigpt_adapter")


# ===========================================================================
# ▶▶ FILL IN SECTION 1: Import your model and tokenizer
# ===========================================================================
#
# Examples (uncomment whichever matches your repo):
#
# --- Option A: plain PyTorch checkpoint ---
# import torch
# sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mini_gpt'))
# from model import GPTLanguageModel          # ← your model class name here
#
# --- Option B: HuggingFace-style ---
# from transformers import AutoModelForCausalLM, AutoTokenizer
#
# --- Option C: tiktoken tokenizer ---
# import tiktoken
# enc = tiktoken.get_encoding("gpt2")
#
# Uncomment and edit as needed:
_HERE = os.path.dirname(__file__)
_MINI_GPT_DIR_CANDIDATES = [
    os.path.abspath(os.path.join(_HERE, "..", "mini_gpt")),
    os.path.abspath(os.path.join(_HERE, "..", "..", "..", "mini_gpt")),
]
MINI_GPT_DIR = next(
    (path for path in _MINI_GPT_DIR_CANDIDATES if os.path.isdir(path)),
    _MINI_GPT_DIR_CANDIDATES[-1],
)
if MINI_GPT_DIR not in sys.path:
    sys.path.insert(0, MINI_GPT_DIR)
_MODEL_SPEC = importlib.util.spec_from_file_location(
    "mini_gpt_model",
    os.path.join(MINI_GPT_DIR, "model.py"),
)
if _MODEL_SPEC is None or _MODEL_SPEC.loader is None:
    raise ImportError(f"Could not load mini_gpt model from {MINI_GPT_DIR}")
_MODEL_MODULE = importlib.util.module_from_spec(_MODEL_SPEC)
_MODEL_SPEC.loader.exec_module(_MODEL_MODULE)
MiniGPT = _MODEL_MODULE.MiniGPT


# ===========================================================================
# ▶▶ FILL IN SECTION 2: Load model + tokenizer once at module level
# ===========================================================================
#
# Load once so every call to generate() reuses the same loaded weights.
#
# Example:
#
# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# CHECKPOINT_PATH = os.path.join(os.path.dirname(__file__), '..', 'mini_gpt', 'model.pt')
#
# _model = GPTLanguageModel(...)    # ← your constructor args
# _model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
# _model.eval()
# _model = _model.to(DEVICE)
#
# _tokenizer = ...                  ← your tokenizer

DEVICE = "cpu"
TOKENIZER_PATH = os.path.join(MINI_GPT_DIR, "tokenizer", "mix32k.model")
CHECKPOINT_PATH = os.path.join(MINI_GPT_DIR, "best_finetuned_v1.pt")


def _normalize_state_dict(state_dict: dict) -> dict:
    if any(key.startswith("_orig_mod.") for key in state_dict):
        return {
            key.replace("_orig_mod.", "", 1): value
            for key, value in state_dict.items()
        }
    return state_dict


def _infer_config(state_dict: dict) -> dict:
    config = {}
    tok_emb = state_dict.get("tok_emb.weight")
    if tok_emb is not None:
        config["vocab_size"] = tok_emb.shape[0]
        config["n_embd"] = tok_emb.shape[1]

    mask = state_dict.get("blocks.0.attn.mask")
    if mask is not None:
        config["block_size"] = mask.shape[-1]

    layer_ids = []
    for key in state_dict:
        if key.startswith("blocks."):
            parts = key.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                layer_ids.append(int(parts[1]))
    if layer_ids:
        config["n_layer"] = max(layer_ids) + 1

    config.setdefault("n_head", 12)
    config.setdefault("dropout", 0.1)
    return config


_tokenizer = spm.SentencePieceProcessor(model_file=TOKENIZER_PATH)
_checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
_state_dict = _normalize_state_dict(_checkpoint.get("model", _checkpoint))
_config = dict(_checkpoint.get("config") or _infer_config(_state_dict))
_config.setdefault("dropout", 0.1)

_model = MiniGPT(**_config).to(DEVICE)
_model.load_state_dict(_state_dict)
_model.eval()


def _safe_decode(token_ids: List[int]) -> str:
    piece_size = _tokenizer.GetPieceSize()
    unk_id = _tokenizer.unk_id()
    safe_ids = [
        token_id if 0 <= token_id < piece_size else unk_id
        for token_id in token_ids
    ]
    return _tokenizer.Decode(safe_ids)


# ===========================================================================
# ▶▶ FILL IN SECTION 3: Implement _run_model()
# ===========================================================================

def _run_model(prompt_text: str, max_new_tokens: int = 200) -> Tuple[str, List[float]]:
    """
    Run mini-GPT token by token, capturing real per-token probabilities.
    Stops early when the model begins generating the next ### Instruction: block.
    """
    import torch.nn.functional as F

    temperature = 0.6
    top_k = 30
    repetition_penalty = 1.3
    no_repeat_ngram_size = 3

    prompt_ids = _tokenizer.encode(prompt_text)
    # Truncate prompt to leave room for generation
    block_size = _model.block_size
    if len(prompt_ids) >= block_size:
        prompt_ids = prompt_ids[-(block_size - 1):]

    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=DEVICE)
    all_ids: List[int] = list(prompt_ids)

    generated_ids: List[int] = []
    token_probs: List[float] = []

    kv_cache = [None] * len(_model.blocks)

    with torch.no_grad():
        # Process full prompt in one forward pass
        logits, _, kv_cache = _model(input_ids, kv_cache=kv_cache)
        logits = logits[:, -1, :]  # (1, vocab)

        for _ in range(max_new_tokens):
            cur_logits = logits[0].clone()  # (vocab,)

            # Repetition penalty (penalise every token seen so far)
            if repetition_penalty != 1.0:
                for token_id in set(all_ids):
                    if token_id < cur_logits.shape[0]:
                        if cur_logits[token_id] > 0:
                            cur_logits[token_id] /= repetition_penalty
                        else:
                            cur_logits[token_id] *= repetition_penalty

            # no_repeat_ngram_size=3: ban any token that would complete a
            # 3-gram already seen in the generated sequence.
            # model.generate() does not support this, so we implement it here.
            if no_repeat_ngram_size > 0 and len(generated_ids) >= no_repeat_ngram_size - 1:
                ngram_prefix = tuple(generated_ids[-(no_repeat_ngram_size - 1):])
                for i in range(len(generated_ids) - (no_repeat_ngram_size - 1)):
                    if tuple(generated_ids[i:i + no_repeat_ngram_size - 1]) == ngram_prefix:
                        banned = generated_ids[i + no_repeat_ngram_size - 1]
                        if banned < cur_logits.shape[0]:
                            cur_logits[banned] = float("-inf")

            cur_logits = cur_logits / temperature

            # Top-k filtering
            v, _ = torch.topk(cur_logits, min(top_k, cur_logits.shape[0]))
            cur_logits[cur_logits < v[-1]] = float("-inf")

            probs = F.softmax(cur_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            top_prob = probs[next_id.item()].item()

            generated_ids.append(next_id.item())
            token_probs.append(top_prob)
            all_ids.append(next_id.item())

            # Stop if we've started generating the next example boundary
            decoded_so_far = _safe_decode(generated_ids)
            if "###" in decoded_so_far:
                answer_text = decoded_so_far[:decoded_so_far.find("###")].strip()
                return answer_text, token_probs[:-1] or [0.5]

            next_input = next_id.unsqueeze(0)  # (1, 1)
            logits, _, kv_cache = _model(next_input, kv_cache=kv_cache)
            logits = logits[:, -1, :]  # (1, vocab)

    answer_text = _safe_decode(generated_ids).strip()
    if "###" in answer_text:
        answer_text = answer_text[:answer_text.find("###")].strip()
    return answer_text, token_probs or [0.5]


# ===========================================================================
# Adapter class — do NOT edit below this line
# ===========================================================================

class MiniGPTAdapter:
    """
    Async wrapper around the real mini-GPT inference.
    Has the same interface as DraftModelLayer so it drops in without
    any other changes to the pipeline.
    """

    async def generate(self, query_result: QueryResult) -> DraftAnswer:
        logger.debug(f"MiniGPT generating for: {query_result.canonical_query!r}")

        # Build a simple prompt from the query
        prompt = self._build_prompt(query_result)

        # Run inference in a thread executor so the event loop is not blocked
        # (PyTorch is CPU/GPU bound, not async)
        loop = asyncio.get_event_loop()
        answer_text, token_probs = await loop.run_in_executor(
            None, _run_model, prompt, 64
        )

        # Clip and validate
        token_probs = [max(1e-6, min(1.0, p)) for p in token_probs]
        if not token_probs:
            token_probs = [0.5]

        seq_conf = geometric_mean(token_probs)
        entropy  = token_entropy(token_probs)

        logger.info(
            f"MiniGPT: conf={seq_conf:.3f}  entropy={entropy:.3f}  "
            f"tokens={len(token_probs)}"
        )

        return DraftAnswer(
            text                = answer_text.strip(),
            token_probs         = token_probs,
            sequence_confidence = seq_conf,
            entropy_score       = entropy,
        )

    def _build_prompt(self, query_result: QueryResult) -> str:
        """
        Convert the QueryResult into a prompt string your model expects.
        Adjust the template to match your model's training format.
        """
        return f"### Instruction:\n{query_result.raw_query}\n\n### Response:\n"
