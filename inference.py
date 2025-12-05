"""Load trained model and generate text."""

import torch
from transformers import AutoTokenizer
from model import SmolLM2Lightning
from config import VOCAB_SIZE, TRAIN_CONFIG, TOKENIZER_NAME


def load_model(checkpoint_path: str, device: str = "cuda"):
    """Load model from checkpoint."""
    # Load checkpoint to inspect if needed
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Extract hyperparameters from checkpoint if available
    hparams = checkpoint.get("hyper_parameters", {})
    
    model = SmolLM2Lightning.load_from_checkpoint(
        checkpoint_path,
        vocab_size=hparams.get("vocab_size", VOCAB_SIZE),
        block_size=hparams.get("block_size", TRAIN_CONFIG["block_size"]),
        lr=hparams.get("lr", TRAIN_CONFIG["max_lr"]),
        warmup_steps=hparams.get("warmup_steps", TRAIN_CONFIG["warmup_steps"]),
        max_steps=hparams.get("max_steps", TRAIN_CONFIG["max_steps"]),
        min_lr=hparams.get("min_lr", TRAIN_CONFIG["min_lr"]),
        map_location=device,
    )
    model = model.to(device)
    model.eval()
    print(f"✅ Model loaded from: {checkpoint_path}")
    return model


def load_tokenizer():
    """Load the tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    print(f"✅ Tokenizer loaded: {TOKENIZER_NAME}")
    return tokenizer


@torch.no_grad()
def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.9,
    do_sample: bool = True,
    device: str = "cuda",
) -> str:
    """
    Generate text from a prompt.
    
    Args:
        model: The trained model
        tokenizer: HuggingFace tokenizer
        prompt: Input text prompt
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature (higher = more random)
        top_k: Top-k filtering (0 = disabled)
        top_p: Nucleus sampling threshold
        do_sample: Whether to sample or use greedy decoding
        device: Device to run on
    
    Returns:
        Generated text string
    """
    model.eval()
    
    # Encode prompt
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    
    # Get the underlying model (DeepSeekForCausalLM)
    deepseek_model = model.model
    
    # Generate token by token
    generated_ids = input_ids.clone()
    
    for _ in range(max_new_tokens):
        # Truncate if exceeding max position embeddings
        if generated_ids.shape[1] >= TRAIN_CONFIG["block_size"]:
            context_ids = generated_ids[:, -TRAIN_CONFIG["block_size"]:]
        else:
            context_ids = generated_ids
        
        # Forward pass
        outputs = deepseek_model(context_ids)
        next_token_logits = outputs.logits[:, -1, :]  # [batch, vocab_size]
        
        # Apply temperature
        if temperature > 0 and do_sample:
            next_token_logits = next_token_logits / temperature
        
        # Apply top-k filtering
        if top_k > 0 and do_sample:
            indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
            next_token_logits[indices_to_remove] = float('-inf')
        
        # Apply top-p (nucleus) filtering
        if top_p < 1.0 and do_sample:
            sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
            cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
            
            # Remove tokens with cumulative probability above threshold
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            next_token_logits[indices_to_remove] = float('-inf')
        
        # Sample or greedy
        if do_sample and temperature > 0:
            probs = torch.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        
        # Append to generated sequence
        generated_ids = torch.cat([generated_ids, next_token], dim=-1)
        
        # Stop if EOS token
        if next_token.item() == tokenizer.eos_token_id:
            break
    
    # Decode generated text
    generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    
    return generated_text


def generate_demo(model, tokenizer, prompts: list = None):
    """Generate text for demo prompts."""
    if prompts is None:
        prompts = [
            "Once upon a time",
            "The meaning of life is",
            "In the beginning",
            "To be or not to be",
        ]
    
    print("\n" + "-" * 60)
    print("DEMO GENERATIONS")
    print("-" * 60)
    
    for prompt in prompts:
        generated = generate_text(
            model, 
            tokenizer, 
            prompt, 
            max_new_tokens=100, 
            temperature=0.9,
            top_k=50,
            top_p=0.9,
        )
        print(f"\n📝 Prompt: {prompt}")
        print(f"🤖 Generated: {generated}")
        print("-" * 40)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate text with trained DeepSeek model")
    parser.add_argument(
        "--checkpoint", 
        type=str, 
        default="checkpoints/smollm2-phase2-final.ckpt",
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run on"
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=100,
        help="Maximum tokens to generate"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature"
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=50,
        help="Top-k filtering"
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.9,
        help="Nucleus sampling threshold"
    )
    args = parser.parse_args()
    
    # Load model and tokenizer
    print(f"\n🔄 Loading model on {args.device}...")
    model = load_model(args.checkpoint, device=args.device)
    tokenizer = load_tokenizer()
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"📊 Total parameters: {total_params:,}")
    print(f"📊 Trainable parameters: {trainable_params:,}")
    
    # Run demo
    generate_demo(model, tokenizer)
    
    # Interactive mode
    print("\n" + "=" * 60)
    print("INTERACTIVE MODE")
    print("=" * 60)
    print("Commands:")
    print("  'quit' or 'exit' - Exit the program")
    print("  'temp <value>'   - Set temperature (e.g., 'temp 0.5')")
    print("  'tokens <value>' - Set max tokens (e.g., 'tokens 200')")
    print("=" * 60)
    
    # Generation settings (mutable)
    settings = {
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
    }
    
    while True:
        try:
            prompt = input(f"\n📝 Enter prompt (temp={settings['temperature']}, tokens={settings['max_tokens']}): ")
        except EOFError:
            break
            
        prompt = prompt.strip()
        
        if prompt.lower() in ('quit', 'exit'):
            break
        
        # Handle settings commands
        if prompt.lower().startswith('temp '):
            try:
                settings['temperature'] = float(prompt.split()[1])
                print(f"✅ Temperature set to {settings['temperature']}")
            except (IndexError, ValueError):
                print("❌ Invalid temperature value")
            continue
        
        if prompt.lower().startswith('tokens '):
            try:
                settings['max_tokens'] = int(prompt.split()[1])
                print(f"✅ Max tokens set to {settings['max_tokens']}")
            except (IndexError, ValueError):
                print("❌ Invalid tokens value")
            continue
        
        if not prompt:
            continue
        
        # Generate
        print("🔄 Generating...")
        generated = generate_text(
            model,
            tokenizer,
            prompt,
            max_new_tokens=settings['max_tokens'],
            temperature=settings['temperature'],
            top_k=settings['top_k'],
            top_p=settings['top_p'],
            device=args.device,
        )
        print(f"🤖 Generated:\n{generated}")
    
    print("\n👋 Goodbye!")


if __name__ == "__main__":
    main()