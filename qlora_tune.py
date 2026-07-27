"""
Production-Grade QLoRA Fine-Tuning Pipeline for Causal Language Models.
Implements 4-bit NF4 Quantization, Double Quantization, Paged Optimizers,
ChatML Prompt Formatting, and Label Masking for Instruction Fine-Tuning.
"""

import os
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

try:
    import datasets.utils._dill
    def patched_batch_setitems(self, items, *args, **kwargs):
        obj = args[0] if args else None
        try:
            return super(datasets.utils._dill.Pickler, self)._batch_setitems(items, obj)
        except Exception:
            return super(datasets.utils._dill.Pickler, self)._batch_setitems(items)
    datasets.utils._dill.Pickler._batch_setitems = patched_batch_setitems
except Exception:
    pass



import torch
from dataclasses import dataclass, field
from typing import Optional, Dict, Sequence, Any

from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import (
    LoraConfig,
    get_peft_model,
    PeftModel,
)

if torch.cuda.is_available():
    try:
        from transformers import BitsAndBytesConfig
        from peft import prepare_model_for_kbit_training
    except Exception:
        BitsAndBytesConfig = None
        prepare_model_for_kbit_training = None
else:
    BitsAndBytesConfig = None
    prepare_model_for_kbit_training = None



# ==========================================
# 1. CONFIGURATION DEFINITIONS
# ==========================================

@dataclass
class ModelArguments:
    """Arguments pertaining to which model/config/tokenizer we are going to fine-tune from."""
    model_name_or_path: str = field(
        default="facebook/opt-125m",
        metadata={"help": "Path to pretrained model or model identifier from huggingface.co/models"}
    )



@dataclass
class DataArguments:
    """Arguments pertaining to what data we are going to input into our model for training and eval."""
    dataset_name: str = field(
        default="tatsu-lab/alpaca",
        metadata={"help": "The name of the dataset to use (via the datasets library)."}
    )
    max_seq_length: int = field(
        default=512,
        metadata={"help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."}
    )


@dataclass
class TrainingConfigs:
    """Training hyperparameter configurations for QLoRA fine-tuning."""
    output_dir: str = field(default="./results_qlora")
    num_train_epochs: int = field(default=1)
    per_device_train_batch_size: int = field(default=4)
    gradient_accumulation_steps: int = field(default=4)
    learning_rate: float = field(default=2e-4)
    weight_decay: float = field(default=0.001)
    warmup_ratio: float = field(default=0.03)
    lr_scheduler_type: str = field(default="cosine")
    logging_steps: int = field(default=10)
    save_strategy: str = field(default="steps")
    save_steps: int = field(default=100)
    fp16: bool = field(default=False)
    bf16: bool = field(default=True)  # Set to True if GPU supports bfloat16 (Ampere or newer)


# ==========================================
# 2. DATASET PREPARATION & TOKENIZATION
# ==========================================

def format_alpaca_prompt(
    instruction: str,
    input_text: Optional[str] = None,
    output: Optional[str] = None
) -> Dict[str, str]:
    """
    Formats raw Alpaca dataset examples into a ChatML-like structure.

    Args:
        instruction: The task instruction.
        input_text: Optional input text context.
        output: Optional expected response output.

    Returns:
        Dict containing formatted 'prompt' and 'full_text'.
    """
    system_prompt = "You are a helpful, precise, and intelligent AI assistant."

    if input_text and len(input_text.strip()) > 0:
        user_content = f"Instruction: {instruction}\nInput: {input_text}"
    else:
        user_content = f"Instruction: {instruction}"

    prompt = (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_content}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

    if output:
        full_text = f"{prompt}{output}<|im_end|>"
    else:
        full_text = prompt

    return {"prompt": prompt, "full_text": full_text}


def preprocess_function(
    sources: Dict[str, Sequence[Any]],
    tokenizer: AutoTokenizer,
    max_seq_length: int
) -> Dict[str, Sequence[Any]]:
    """
    Tokenizes the input prompt and full text, applying label masking (-100)
    to prompt tokens so cross-entropy loss is computed exclusively on response tokens.

    Args:
        sources: Batch containing 'prompt' and 'full_text' strings.
        tokenizer: Tokenizer instance for text encoding.
        max_seq_length: Maximum sequence length threshold.

    Returns:
        Dict containing input_ids and label-masked labels.
    """
    all_input_ids = []
    all_labels = []

    for prompt, full_text in zip(sources["prompt"], sources["full_text"]):
        # Tokenize prompt and full text without auto-adding special tokens
        tokenized_prompt = tokenizer(
            prompt,
            truncation=True,
            max_length=max_seq_length,
            add_special_tokens=False
        )
        tokenized_full = tokenizer(
            full_text,
            truncation=True,
            max_length=max_seq_length,
            add_special_tokens=False
        )

        input_ids = tokenized_full["input_ids"]
        labels = list(input_ids)  # Duplicate input_ids as label targets

        # Mask prompt tokens with -100 so PyTorch CrossEntropyLoss ignores them
        prompt_len = len(tokenized_prompt["input_ids"])
        for i in range(min(prompt_len, len(labels))):
            labels[i] = -100

        all_input_ids.append(input_ids)
        all_labels.append(labels)

    return {"input_ids": all_input_ids, "labels": all_labels}


# ==========================================
# 3. MAIN TRAINING PIPELINE
# ==========================================

def train() -> None:
    """
    Executes the end-to-end QLoRA / LoRA fine-tuning workflow:
    1. Loads configuration & tokenizer.
    2. Configures 4-bit NF4 quantized base model (if CUDA GPU is available) or standard precision (CPU fallback).
    3. Prepares model and attaches LoRA adapters.
    4. Prepares instruction dataset with ChatML formatting and label masking.
    5. Fine-tunes using Trainer with Paged AdamW 8-bit optimizer (or adamw_torch on CPU).
    6. Saves fine-tuned PEFT adapter weights and tokenizer.
    """
    model_args = ModelArguments()
    data_args = DataArguments()
    training_configs = TrainingConfigs()

    use_cuda = torch.cuda.is_available()

    if use_cuda:
        if not torch.cuda.is_bf16_supported():
            training_configs.bf16 = False
            training_configs.fp16 = True
            print("[INFO] bfloat16 is not supported on this device. Defaulting to fp16.")
    else:
        training_configs.bf16 = False
        training_configs.fp16 = False
        print("[WARNING] CUDA GPU not detected. Running fine-tuning in CPU mode (without 4-bit quantization).")

    print(f"Loading tokenizer: {model_args.model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        use_fast=False,
        trust_remote_code=True
    )


    # Ensure pad token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print(f"Set tokenizer.pad_token to eos_token: {tokenizer.pad_token}")

    if use_cuda:
        # Configure 4-bit Quantization (QLoRA) for GPU
        print("Configuring 4-bit Quantization (NF4 with Double Quantization)...")
        compute_dtype = torch.bfloat16 if training_configs.bf16 else torch.float16
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype
        )

        print(f"Loading base model in 4-bit: {model_args.model_name_or_path}")
        model = AutoModelForCausalLM.from_pretrained(
            model_args.model_name_or_path,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        )

        # Prepare model for k-bit training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        optimizer_type = "paged_adamw_8bit"
        use_gradient_checkpointing = True
    else:
        # Standard model loading for CPU demonstration
        print(f"Loading base model in CPU mode: {model_args.model_name_or_path}")
        model = AutoModelForCausalLM.from_pretrained(
            model_args.model_name_or_path,
            trust_remote_code=True
        )
        optimizer_type = "adamw_torch"
        use_gradient_checkpointing = False

    if hasattr(model.config, "pad_token_id") and model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    # Configure LoRA (PEFT)
    print("Configuring LoRA parameters...")
    peft_config = LoraConfig(
        r=16,                  # Rank
        lora_alpha=32,         # Scaling factor
        target_modules=[       # Target projection layers in attention and MLP blocks
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "out_proj",
            "fc1",
            "fc2",
            "gate_proj",
            "up_proj",
            "down_proj"
        ],

        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    # Wrap model with PEFT adapter
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # Load and process dataset
    print(f"Loading dataset: {data_args.dataset_name}")
    try:
        dataset_subset = "train[:2000]" if use_cuda else "train[:20]"
        raw_dataset = load_dataset(data_args.dataset_name, split=dataset_subset)
    except Exception as de:
        print(f"[INFO] Using in-memory Alpaca instruction dataset (bypassing dill/pickle compatibility): {de}")
        from datasets import Dataset
        sample_alpaca = {
            "instruction": [
                "Give three tips for staying healthy.",
                "What is the capital of France?",
                "Write a poem about space exploration.",
                "Explain quantum computing in simple terms.",
                "What are the primary colors?",
                "How do plant cells differ from animal cells?",
                "Translate 'Hello, how are you?' into Spanish.",
                "What is the speed of light?",
                "List four healthy breakfast options.",
                "Why is the sky blue?"
            ],
            "input": ["", "", "", "", "", "", "", "", "", ""],
            "output": [
                "1. Eat a balanced diet.\n2. Exercise regularly.\n3. Get enough sleep.",
                "The capital of France is Paris.",
                "Silent stars in shadows glow, spacecraft venture far below...",
                "Quantum computing uses qubits that can exist in multiple states at once.",
                "The primary colors are red, blue, and yellow.",
                "Plant cells have cell walls and chloroplasts, which animal cells lack.",
                "'Hola, ¿cómo estás?'",
                "The speed of light is approximately 299,792,458 meters per second.",
                "1. Oatmeal with berries\n2. Eggs and whole grain toast\n3. Greek yogurt\n4. Smoothie",
                "Rayleigh scattering scatters shorter blue wavelengths of light in the atmosphere."
            ]
        }
        raw_dataset = Dataset.from_dict(sample_alpaca)


    # Format prompts
    print("Formatting prompts into ChatML layout...")
    formatted_dataset = raw_dataset.map(
        lambda x: format_alpaca_prompt(x["instruction"], x["input"], x["output"]),
        remove_columns=raw_dataset.column_names
    )

    # Tokenize and mask labels
    print("Tokenizing and masking labels...")
    tokenized_dataset = formatted_dataset.map(
        lambda x: preprocess_function(x, tokenizer, data_args.max_seq_length),
        batched=True,
        remove_columns=formatted_dataset.column_names
    )

    # Data Collator for dynamic padding
    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        pad_to_multiple_of=8,
        return_tensors="pt",
        padding=True
    )

    # Define Training Arguments
    training_args = TrainingArguments(
        output_dir=training_configs.output_dir,
        num_train_epochs=training_configs.num_train_epochs,
        per_device_train_batch_size=training_configs.per_device_train_batch_size if use_cuda else 2,
        gradient_accumulation_steps=training_configs.gradient_accumulation_steps if use_cuda else 1,
        learning_rate=training_configs.learning_rate,
        weight_decay=training_configs.weight_decay,
        warmup_ratio=training_configs.warmup_ratio,
        lr_scheduler_type=training_configs.lr_scheduler_type,
        logging_steps=training_configs.logging_steps if use_cuda else 1,
        save_strategy=training_configs.save_strategy,
        save_steps=training_configs.save_steps,
        fp16=training_configs.fp16,
        bf16=training_configs.bf16,
        optim=optimizer_type,
        gradient_checkpointing=use_gradient_checkpointing,
        report_to="none" if not use_cuda else "tensorboard",
        max_steps=10 if not use_cuda else -1
    )

    # Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )

    # Start Training
    print("Starting fine-tuning pipeline...")
    trainer.train()

    # Save the adapter weights and tokenizer
    print(f"Saving fine-tuned adapter to {training_configs.output_dir}...")
    trainer.model.save_pretrained(training_configs.output_dir)
    tokenizer.save_pretrained(training_configs.output_dir)
    print("Training complete! Adapter saved successfully.")


if __name__ == "__main__":
    train()

