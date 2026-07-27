# Topic 4: Parameter-Efficient Fine-Tuning (PEFT) & QLoRA

Welcome to **Topic 4: Parameter-Efficient Fine-Tuning (PEFT) & QLoRA** of the *Foundations of LLMs Hands-On* course. This repository contains the complete implementation, environment verification, training pipeline, and inference profiling scripts.

---

## 📋 Course Timeline & Overview

| Time | Segment | Format | Detailed Sub-topics & Activities |
| :--- | :--- | :--- | :--- |
| **00:00 - 00:15** | Introduction & LoRA Foundations | Lecture | Parameter explosion problem; Low-Rank Adaptation (LoRA) mathematical formulation; Rank $r$ and scaling factor $\alpha$; Weight initialization mechanics. |
| **00:15 - 00:35** | QLoRA Deep Dive | Lecture | Quantization fundamentals; NormalFloat 4 (NF4) data type; Double Quantization (DQ); Paged Optimizers; Memory savings analysis. |
| **00:35 - 00:45** | Dataset Engineering & Tokenization | Lecture | Instruction tuning formats (Alpaca, ChatML); Label masking for loss calculation; Sequence packing vs. padding. |
| **00:45 - 00:55** | Sandbox Setup & Verification | Lab (Guided) | Environment setup; Verifying CUDA, PyTorch, and `bitsandbytes` integration; Base model loading. |
| **00:55 - 01:35** | Practical Lab: QLoRA Implementation | Lab (Hands-on) | End-to-end training script: 4-bit loading, PEFT/LoRA configuration, label masking, and `SFTTrainer`/`Trainer`. |
| **01:35 - 01:50** | Verification & Memory Profiling | Lab (Hands-on) | Running inference on fine-tuned adapter; Profiling VRAM usage; Adapter weight merging. |
| **01:50 - 02:00** | Q&A and Wrap-up | Discussion | Failure modes (OOMs, loss spikes); Hyperparameter tuning best practices. |

---

## 🧮 Theoretical Foundations

### 1. Low-Rank Adaptation (LoRA)
Fine-tuning large language models by updating all parameters matrix $W_0 \in \mathbb{R}^{d \times k}$ requires storing optimizer states that triple the memory footprint. LoRA decomposes the weight update $\Delta W$ into two low-rank matrices $B$ and $A$:

$$\Delta W = B \cdot A$$

where $B \in \mathbb{R}^{d \times r}$ and $A \in \mathbb{R}^{r \times k}$ with rank $r \ll \min(d, k)$.

- **Initialization Mechanics**: $A \sim \mathcal{N}(0, \sigma^2)$ and $B = 0$. At step 0, $\Delta W = B \cdot A = 0$, leaving model behavior unchanged initially.
- **Scaling Factor ($\alpha$)**: Forward pass output is computed as:
  $$h = W_0 x + \frac{\alpha}{r} (B A x)$$
  Scaling by $\frac{\alpha}{r}$ stabilizes updates when experimenting with different rank values $r$.

### 2. QLoRA Innovations
- **NormalFloat 4 (NF4)**: Quantile-based 4-bit data type optimized for normally distributed pre-trained LLM weights ($W \sim \mathcal{N}(0, \sigma^2)$).
- **Double Quantization (DQ)**: Quantizes the quantization constants (scales) from 32-bit to 8-bit, saving ~0.37 bits/parameter (~3.8 GB VRAM on a 7B model).
- **Paged Optimizers**: Leverages CUDA Unified Memory to page AdamW 32-bit optimizer states to CPU RAM during peak memory spikes, preventing OOM crashes.

### 3. ChatML & Label Masking
Prompts are structured using standard ChatML format:
```text
<|im_start|>system
You are a helpful, precise, and intelligent AI assistant.<|im_end|>
<|im_start|>user
Instruction: Write a poem.<|im_end|>
<|im_start|>assistant
[Response generated here]<|im_end|>
```
During training, prompt tokens are masked in targets with `-100` (`PyTorch CrossEntropyLoss(ignore_index=-100)`), ensuring loss gradients are calculated exclusively on assistant response tokens.

---

## 📁 Repository Files

1. [requirements.txt](file:///d:/Tayana/Foundation%20of%20LLMs/Topic-4/requirements.txt): Dependency specifications (`transformers`, `peft`, `bitsandbytes`, `accelerate`, `datasets`, `trl`, `tensorboard`).
2. [verify_setup.py](file:///d:/Tayana/Foundation%20of%20LLMs/Topic-4/verify_setup.py): Script verifying CUDA, GPU specifications, and `bitsandbytes` 4-bit quantization setup.
3. [qlora_tune.py](file:///d:/Tayana/Foundation%20of%20LLMs/Topic-4/qlora_tune.py): Production-ready QLoRA fine-tuning script with ChatML formatting, label masking, and Paged AdamW optimizer.
4. [verify_inference.py](file:///d:/Tayana/Foundation%20of%20LLMs/Topic-4/verify_inference.py): Inference verification and memory profiling script asserting adapter activation and output generation.

---

## 🚀 Step-by-Step Execution Instructions

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Verify Hardware & Environment
```bash
python verify_setup.py
```
*Expected Output*:
- CUDA status: Available
- GPU specifications and compute capability printed
- `bitsandbytes` successfully loaded and linked to CUDA

### Step 3: Run QLoRA Fine-Tuning
```bash
python qlora_tune.py
```
*Expected Output*:
- Quantization configured: 4-bit NF4 with Double Quantization
- LoRA trainable parameters printed (~0.1% to 1.5% of total parameters)
- Progress bar and step-wise loss logging
- Adapter saved to `./results_qlora`

### Step 4: Verify Inference & Profile Memory
```bash
python verify_inference.py
```
*Expected Output*:
- Base model memory footprint: $\le 2.0\text{ GB}$ (for 1.8B 4-bit model)
- Coherent text generation response
- Status: `Verification Status: SUCCESS`

---

## 🔍 Verification & Test Cases

- **Test Case 1 (Quantization)**: Asserts `model.config.quantization_config.load_in_4bit is True` and `bnb_4bit_quant_type == "nf4"`.
- **Test Case 2 (Adapter Parameters)**: Asserts all trainable parameters belong to LoRA adapters and have dtype `torch.float32`.
- **Test Case 3 (Label Masking)**: Asserts prompt tokens in training batches are masked with target value `-100`.
