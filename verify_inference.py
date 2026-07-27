"""
Inference Verification and Memory Profiling Script for Fine-Tuned QLoRA Adapters.
Loads the base model in 4-bit precision, attaches the PEFT adapter, executes inference,
profiles GPU memory footprint, and runs correctness assertions.
"""

import os
import sys
import time
import warnings

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_EXPERIMENTAL_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_DISK_SPACE_WARNING"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TQDM_DISABLE"] = "1"
os.environ["NO_COLOR"] = "1"
os.environ["ANSI_COLORS_DISABLED"] = "1"
os.environ["FORCE_COLOR"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.simplefilter("ignore")
warnings.filterwarnings("ignore")


import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

if torch.cuda.is_available():
    try:
        from transformers import BitsAndBytesConfig
    except Exception:
        BitsAndBytesConfig = None
else:
    BitsAndBytesConfig = None



def run_inference_verification(
    base_model_name: str = "facebook/opt-125m",
    adapter_dir: str = "./results_qlora"
) -> None:

    """
    Loads fine-tuned adapter, measures GPU memory, executes text generation,
    and runs assertions on model output.

    Args:
        base_model_name: Identifier or local path to base model.
        adapter_dir: Directory containing trained PEFT adapter files.
    """
    print("=" * 60)
    print("RUNNING INFERENCE VERIFICATION")
    print("=" * 60)

    # 1. Check if adapter directory exists
    if not os.path.exists(adapter_dir):
        raise FileNotFoundError(
            f"Adapter directory '{adapter_dir}' not found. Please run qlora_tune.py first."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 2. Measure VRAM before loading
    if device == "cuda":
        torch.cuda.empty_cache()
        initial_memory = torch.cuda.memory_allocated(0) / (1024 ** 3)
        print(f"Initial GPU Memory Allocated: {initial_memory:.3f} GB")
    else:
        initial_memory = 0.0
        print("[INFO] CUDA unavailable, running verification in CPU mode.")

    # 3. Load Tokenizer
    print(f"Loading tokenizer from adapter dir: {adapter_dir}")
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True, use_fast=False)


    # 4. Load Base Model in 4-bit (if CUDA available)
    if device == "cuda":
        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype
        )

        print(f"Loading base model in 4-bit: {base_model_name}...")
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        )

        post_base_memory = torch.cuda.memory_allocated(0) / (1024 ** 3)
        print(f"GPU Memory after loading Base Model: {post_base_memory:.3f} GB")
        print(f"Base Model Memory Footprint: {post_base_memory - initial_memory:.3f} GB")
    else:
        print(f"Loading base model in full precision on CPU: {base_model_name}...")
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            trust_remote_code=True
        )
        post_base_memory = 0.0

    # 5. Load Adapter
    print(f"Loading PEFT adapter from: {adapter_dir}...")
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()

    if device == "cuda":
        post_adapter_memory = torch.cuda.memory_allocated(0) / (1024 ** 3)
        print(f"GPU Memory after loading Adapter: {post_adapter_memory:.3f} GB")

    # 6. Construct Test Prompt (ChatML format)
    system_prompt = "You are a helpful, precise, and intelligent AI assistant."
    instruction = "Write a short, three-sentence poem about GPU computing."

    prompt = (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\nInstruction: {instruction}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    # 7. Run Generation
    print("\nGenerating response...")
    start_time = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            eos_token_id=tokenizer.eos_token_id
        )
    generation_time = time.time() - start_time

    # Decode Output
    decoded_output = tokenizer.decode(outputs[0], skip_special_tokens=False)

    print("\n" + "=" * 40 + " MODEL OUTPUT " + "=" * 40)
    print(decoded_output)
    print("=" * 94)

    # Extract only the assistant's response
    if "<|im_start|>assistant\n" in decoded_output:
        assistant_response = decoded_output.split("<|im_start|>assistant\n")[-1].replace("<|im_end|>", "").strip()
    else:
        assistant_response = decoded_output.strip()

    print(f"\nExtracted Response:\n{assistant_response}")

    # 8. Assertions to verify correctness
    print("\n" + "=" * 40 + " VERIFICATION METRICS " + "=" * 40)
    print(f"Generation Time: {generation_time:.2f} seconds")
    tokens_generated = len(outputs[0]) - len(inputs["input_ids"][0])
    print(f"Tokens Generated: {tokens_generated}")

    # Assertions
    assert len(assistant_response) > 0, "Verification Failed: Model generated an empty response."
    assert isinstance(model, PeftModel), "Verification Failed: Model is not a PeftModel instance."

    print("Verification Status: SUCCESS")
    print("=" * 94)


if __name__ == "__main__":
    run_inference_verification()
