import argparse
import json
from pathlib import Path

import torch
import tiktoken
import yaml

from cs336_basics.BPE_tokenizer import GPT2_PATTERN
from cs336_basics.model_module import build_model


def parse_args():
    parser = argparse.ArgumentParser(description="Generate text from a trained checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint .pt file")
    parser.add_argument("--config_path", type=str, default=None, help="Optional train.yaml (used if checkpoint lacks model_config)")
    parser.add_argument("--vocab_path", type=str, default="datasets/tiny_stories/vocab.json")
    parser.add_argument("--special_tokens_path", type=str, default="datasets/tiny_stories/special_tokens.txt")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--prompt", type=str, default="Once upon a time,")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--top_k", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stop_on_eos", action="store_true")
    parser.add_argument("--out_path", type=str, default=None, help="Optional output text file path")
    return parser.parse_args()


def load_tokenizer(vocab_path: str, special_tokens_path: str) -> tuple[tiktoken.Encoding, dict[str, int]]:
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)  # token(str) -> id(int)

    special_tokens_list: list[str] = []
    if Path(special_tokens_path).exists():
        with open(special_tokens_path, "r", encoding="utf-8") as f:
            special_tokens_list = [line.strip() for line in f if line.strip()]

    special_tokens = {tok: vocab[tok] for tok in special_tokens_list if tok in vocab}

    mergeable_ranks: dict[bytes, int] = {}
    for token_str, token_id in vocab.items():
        if token_str in special_tokens:
            continue
        # The provided vocab is dumped from byte tokens; latin-1 is a reversible 1:1 byte mapping.
        try:
            token_bytes = token_str.encode("latin-1")
        except UnicodeEncodeError:
            token_bytes = token_str.encode("utf-8")
        mergeable_ranks[token_bytes] = token_id

    enc = tiktoken.Encoding(
        name="tiny_stories_custom",
        pat_str=GPT2_PATTERN,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_tokens,
    )
    return enc, special_tokens


def load_model_from_checkpoint(checkpoint_path: str, device: torch.device, config_path: str | None):
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model_config = ckpt.get("model_config")

    if model_config is None:
        if config_path is None:
            raise ValueError("Checkpoint has no model_config; please pass --config_path")
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        model_config = cfg["model"]

    model = build_model(**model_config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, model_config


def sample_next_token(logits: torch.Tensor, temperature: float, top_p: float, top_k: int) -> torch.Tensor:
    if temperature <= 0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    logits = logits / temperature

    if top_k > 0:
        k = min(top_k, logits.size(-1))
        v, _ = torch.topk(logits, k=k, dim=-1)
        cutoff = v[..., -1, None]
        logits = torch.where(logits < cutoff, torch.full_like(logits, float("-inf")), logits)

    probs = torch.softmax(logits, dim=-1)

    if 0 < top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
        mask = cumsum_probs <= top_p
        mask[..., 0] = True
        sorted_probs = sorted_probs * mask
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
        sampled_sorted_idx = torch.multinomial(sorted_probs, num_samples=1)
        return torch.gather(sorted_indices, dim=-1, index=sampled_sorted_idx)

    return torch.multinomial(probs, num_samples=1)


@torch.inference_mode()
def generate(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    context_length: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    eos_token_id: int | None,
    stop_on_eos: bool,
) -> torch.Tensor:
    tokens = input_ids
    for _ in range(max_new_tokens):
        model_in = tokens[:, -context_length:]
        logits = model(model_in)[:, -1, :]
        next_token = sample_next_token(logits, temperature=temperature, top_p=top_p, top_k=top_k)
        tokens = torch.cat([tokens, next_token], dim=1)
        if stop_on_eos and eos_token_id is not None and (next_token == eos_token_id).any():
            break
    return tokens


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available. Try --device cpu")
    device = torch.device(args.device)

    tokenizer, special_tokens = load_tokenizer(args.vocab_path, args.special_tokens_path)
    eos_token_id = special_tokens.get("<|endoftext|>", None)

    model, model_config = load_model_from_checkpoint(args.checkpoint, device=device, config_path=args.config_path)
    context_length = int(model_config["context_length"])

    allowed_special = set(special_tokens.keys())
    prompt_ids = tokenizer.encode(args.prompt, allowed_special=allowed_special)
    if len(prompt_ids) == 0 and eos_token_id is not None:
        prompt_ids = [eos_token_id]
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    output_ids = generate(
        model=model,
        input_ids=input_ids,
        context_length=context_length,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        eos_token_id=eos_token_id,
        stop_on_eos=args.stop_on_eos,
    )[0].tolist()

    output_text = tokenizer.decode(output_ids)
    print(output_text)

    if args.out_path:
        out_path = Path(args.out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output_text, encoding="utf-8")
        print(f"\n[Saved] {out_path}")


if __name__ == "__main__":
    main()
