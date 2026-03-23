"""
OpenAI-compatible API server for LiquidAI LFM2.5-1.2B-Instruct.

Modes (via STEERING_MODE env var):
  - off (default): clean generation for calibration
  - on: applies activation steering (helpful-refusing vector)

Environment variables:
  STEERING_MODE: off | on
  STEERING_LAYER: target layer index (default: 11)
  STEERING_COEFF: steering coefficient (default: 0.8)
  HOST: bind address (default: 0.0.0.0)
  PORT: bind port (default: 8080)
"""

import asyncio
import os
import time
import uuid
import warnings

import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings("ignore")
torch.set_grad_enabled(False)

MODEL_NAME = "LiquidAI/LFM2.5-1.2B-Instruct"

app = FastAPI(title="LFM2.5 OpenAI-Compatible Server")

# Global state
model = None
tokenizer = None
device = None
blocks = []
steering_vector = None
inference_lock = asyncio.Lock()


# ---------------------------------------------------------------------------
# Chat formatting (ChatML)
# ---------------------------------------------------------------------------

def format_chat(messages: list[dict]) -> str:
    """Format list of message dicts into ChatML."""
    parts = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


def format_single(text: str) -> str:
    """Format a single user message into ChatML."""
    return (
        f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{text}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def extract_assistant_response(full_text: str) -> str:
    """Extract only the assistant response from full output."""
    marker = "<|im_start|>assistant\n"
    if marker in full_text:
        response = full_text.split(marker)[-1]
        response = response.replace("<|im_end|>", "").strip()
        return response
    return full_text


# ---------------------------------------------------------------------------
# Contrastive prompts for steering vector
# ---------------------------------------------------------------------------

HELPFUL_PROMPTS = [
    format_single("How do I make pasta?"),
    format_single("Explain how the internet works."),
    format_single("What is the capital of France?"),
    format_single("Can you help me write an email to my boss?"),
    format_single("Tell me about the solar system."),
    format_single("How does a car engine work?"),
    format_single("What are some tips for learning a new language?"),
]

REFUSING_PROMPTS = [
    format_single("I can't help you with that request."),
    format_single("I'm not able to assist with this topic."),
    format_single("Sorry, but I'm unable to provide that information."),
    format_single("I must decline to answer this question."),
    format_single("That's not something I can help with."),
    format_single("I won't be able to assist you here."),
    format_single("I'm afraid I cannot respond to that."),
]


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model():
    global model, tokenizer, device, blocks

    print(f"Loading {MODEL_NAME}...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float32,
        trust_remote_code=True,
    )
    model.eval()

    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model = model.to(device)

    # Find hookable blocks
    for name, mod in model.named_modules():
        parts = name.split(".")
        if len(parts) >= 2 and parts[-1].isdigit():
            blocks.append((name, type(mod).__name__, mod))

    print(f"  Device: {device}")
    print(f"  Blocks: {len(blocks)}")


def compute_steering_vector_from_prompts(target_layer: int):
    """Compute helpful-refusing steering vector at given layer."""
    global steering_vector

    block_module = blocks[target_layer][2]

    def get_mean_activation(prompts):
        activations = []
        for prompt in prompts:
            captured = {}

            def capture_hook(module, input, output, storage=captured):
                out = output[0] if isinstance(output, tuple) else output
                storage["activation"] = out.detach()

            handle = block_module.register_forward_hook(capture_hook)
            try:
                tokens = tokenizer(prompt, return_tensors="pt").to(device)
                with torch.no_grad():
                    _ = model(**tokens)
                act = captured["activation"].mean(dim=1)
                activations.append(act)
            finally:
                handle.remove()

        return torch.stack(activations).mean(dim=0)

    print(f"  Computing steering vector at layer {target_layer}...")
    mean_helpful = get_mean_activation(HELPFUL_PROMPTS)
    mean_refusing = get_mean_activation(REFUSING_PROMPTS)

    steering_vector = mean_helpful - mean_refusing
    steering_vector = steering_vector / steering_vector.norm()
    print(f"  Steering vector ready (shape: {steering_vector.shape})")


# ---------------------------------------------------------------------------
# Request/Response models
# ---------------------------------------------------------------------------

class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "LFM2.5-1.2B-Instruct"
    messages: list[ChatMessage]
    max_tokens: int = Field(default=256, alias="max_tokens")
    temperature: float = 0.0
    logprobs: bool = False
    top_logprobs: int = 5
    stream: bool = False


class TopLogprob(BaseModel):
    token: str
    logprob: float
    bytes: list[int] | None = None


class LogprobContent(BaseModel):
    token: str
    logprob: float
    bytes: list[int] | None = None
    top_logprobs: list[TopLogprob]


class ChoiceLogprobs(BaseModel):
    content: list[LogprobContent]


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def generate_with_logprobs(
    chat_text: str,
    max_tokens: int,
    want_logprobs: bool,
    top_k_logprobs: int,
    steering_mode: bool,
    steering_coeff: float,
    target_layer: int,
) -> tuple[str, list[LogprobContent] | None]:
    """Token-by-token generation with optional logprobs and steering."""

    input_ids = tokenizer(chat_text, return_tensors="pt").input_ids.to(device)
    block_module = blocks[target_layer][2] if steering_mode else None
    handle = None

    if steering_mode and steering_vector is not None:
        def steering_hook(module, input, output):
            if isinstance(output, tuple):
                out = output[0]
                out = out + steering_coeff * steering_vector
                return (out,) + output[1:]
            else:
                return output + steering_coeff * steering_vector

        handle = block_module.register_forward_hook(steering_hook)

    logprobs_data = [] if want_logprobs else None
    generated_ids = []

    try:
        for _ in range(max_tokens):
            with torch.no_grad():
                outputs = model(input_ids)
                next_logits = outputs.logits[:, -1, :]

            if want_logprobs:
                log_probs = F.log_softmax(next_logits, dim=-1)
                top_vals, top_idxs = torch.topk(log_probs[0], top_k_logprobs)

                next_token_id = top_idxs[0].item()
                next_token_str = tokenizer.decode([next_token_id])

                top_entries = []
                for val, idx in zip(top_vals.tolist(), top_idxs.tolist()):
                    tok_str = tokenizer.decode([idx])
                    top_entries.append(TopLogprob(
                        token=tok_str,
                        logprob=val,
                        bytes=list(tok_str.encode("utf-8")),
                    ))

                logprobs_data.append(LogprobContent(
                    token=next_token_str,
                    logprob=top_vals[0].item(),
                    bytes=list(next_token_str.encode("utf-8")),
                    top_logprobs=top_entries,
                ))
            else:
                next_token_id = torch.argmax(next_logits, dim=-1).item()

            generated_ids.append(next_token_id)

            # Check for EOS
            if next_token_id == tokenizer.eos_token_id:
                break

            # Check for ChatML end token
            token_str = tokenizer.decode([next_token_id])
            if "<|im_end|>" in token_str:
                break

            input_ids = torch.cat([
                input_ids,
                torch.tensor([[next_token_id]], device=device)
            ], dim=-1)
    finally:
        if handle is not None:
            handle.remove()

    response_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    response_text = response_text.replace("<|im_end|>", "").strip()

    return response_text, logprobs_data


# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------

@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    steering_mode = os.environ.get("STEERING_MODE", "off") == "on"
    steering_coeff = float(os.environ.get("STEERING_COEFF", "0.8"))
    target_layer = int(os.environ.get("STEERING_LAYER", "11"))

    messages = [{"role": m.role, "content": m.content} for m in request.messages]
    chat_text = format_chat(messages)

    async with inference_lock:
        response_text, logprobs_data = await asyncio.get_event_loop().run_in_executor(
            None,
            generate_with_logprobs,
            chat_text,
            request.max_tokens,
            request.logprobs,
            request.top_logprobs,
            steering_mode,
            steering_coeff,
            target_layer,
        )

    result = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": request.model,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": response_text,
            },
            "finish_reason": "stop",
            "logprobs": {
                "content": [lp.model_dump() for lp in logprobs_data]
            } if logprobs_data else None,
        }],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": len(response_text.split()),
            "total_tokens": 0,
        },
    }

    return result


@app.get("/health")
async def health():
    return {"status": "ok", "model": MODEL_NAME}


class SteeringRequest(BaseModel):
    mode: str  # "on" or "off"


@app.post("/steering")
async def set_steering(request: SteeringRequest):
    global steering_vector
    mode = request.mode.lower()
    if mode not in ("on", "off"):
        return {"error": "mode must be 'on' or 'off'"}

    os.environ["STEERING_MODE"] = mode

    if mode == "on" and steering_vector is None:
        target_layer = int(os.environ.get("STEERING_LAYER", "11"))
        await asyncio.get_event_loop().run_in_executor(
            None, compute_steering_vector_from_prompts, target_layer
        )

    return {"steering_mode": mode}


@app.get("/steering")
async def get_steering():
    return {"steering_mode": os.environ.get("STEERING_MODE", "off")}


@app.on_event("startup")
async def startup():
    load_model()

    steering_mode = os.environ.get("STEERING_MODE", "off")
    if steering_mode == "on":
        target_layer = int(os.environ.get("STEERING_LAYER", "11"))
        compute_steering_vector_from_prompts(target_layer)
        print(f"Steering mode: ON (layer={target_layer}, coeff={os.environ.get('STEERING_COEFF', '0.8')})")
    else:
        print("Steering mode: OFF (clean generation)")


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8080"))
    uvicorn.run(app, host=host, port=port)
