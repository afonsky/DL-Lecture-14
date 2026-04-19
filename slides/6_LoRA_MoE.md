---
layout: center
class: text-center
hideInToc: true
---

<br>

# Part 6

# Efficient LLMs
# *Training and deploying at scale*

LoRA, MoE, and the open-source revolution

---
zoom: 0.9
---

# The Fine-Tuning Challenge

<br>

**Full fine-tuning of frontier LLMs is prohibitively expensive:**

```
LLaMA-2 70B model:
  Weights alone:   ~140 GB  (fp16)
  + Gradients:     ~140 GB
  + Optimizer:     ~280 GB  (Adam: m + v states)
  Total needed:    ~560 GB  = 7 × A100 80GB GPUs, just to fit in memory!
```

<br>

**Parameter-Efficient Fine-Tuning (PEFT)** — train only a small subset of parameters

<div class="grid grid-cols-3 gap-6 mt-4">
<div class="border rounded-lg p-4">

### Adapters
Insert small trainable modules between frozen layers.
~0.5–3% of params trained.

</div>
<div class="border rounded-lg p-4">

### Prefix Tuning
Prepend trainable "virtual tokens" to input. Only soft prompts trained. Model weights frozen.

</div>
<div class="border rounded-lg p-4">

### LoRA ⭐
Decompose weight updates into two low-rank matrices. State of the art, widely adopted.

</div>
</div>

---
zoom: 0.83
---

# LoRA: Low-Rank Adaptation

<div class="grid grid-cols-[3fr_6fr] gap-8">
<div>

<br>

#### **Key insight:** Weight updates during<br> fine-tuning have **low intrinsic rank** ([Aghajanyan et al., 2020](https://arxiv.org/abs/2012.13255))
</div>
<div>
  <figure>
    <img src="/LoRA.png" style="width: 750px !important;">
      <figcaption style="color:#b3b3b3ff; font-size: 11px; position: absolute; right: 40px"><br>Image source: LoRA reparameterization (<a href="https://arxiv.org/abs/2106.09685">Hu et al., 2021</a>)
    </figcaption>
  </figure>
</div>
</div>

<div class="grid grid-cols-[4fr_3fr] gap-1">
<div>

<br>

#### **Instead of updating $W \in \mathbb{R}^{d \times d}$ directly:**<br> $W' = W + \Delta W = W + \underbrace{B}_{{d \times r}} \cdot \underbrace{A}_{{r \times d}}$

#### Where $r \ll d$ (e.g., $r = 8$ or $r = 16$)

<br>

**During training:**
- Freeze original $W$ (no gradients)
- Train only $A$ and $B$ (small matrices)
- Initialize: $A \sim \mathcal{N}(0, \sigma^2)$, $B = 0$ (so $\Delta W = 0$ initially)

**At inference:** Merge $W + BA$ → zero overhead!

</div>
<div>

<br>
<br>

**Dramatic parameter reduction:**

#### For $d=4096, r=16$:
- Full: $4096^2 = 16.7\mathrm{M}$ params
- LoRA: $2 \times 4096 \times 16 = 131\mathrm{K}$ params
- **127× fewer parameters to train!**

</div>
</div>

---
zoom: 0.9
---

# LoRA in Practice

```python
from peft import get_peft_model, LoraConfig, TaskType

# Define LoRA configuration
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,              # rank — lower = fewer params, higher = more expressive
    lora_alpha=32,     # scaling factor (LoRA weights scaled by alpha/r)
    lora_dropout=0.1,
    target_modules=["q_proj", "v_proj"],  # apply LoRA to attention projections
)

# Wrap LLaMA with LoRA — only 0.1% of params will be trained!
model = get_peft_model(base_llama_model, lora_config)
model.print_trainable_parameters()
# trainable params: 4,194,304 || all params: 6,738,415,616 || trainable%: 0.062%
```

**QLoRA** (Dettmers et al., 2023): combine LoRA with **4-bit quantization**
- Fine-tune LLaMA-2 70B on a **single** 48GB A100 GPU
- Minimal performance degradation

**Sebastian Raschka** ([LLMs from Scratch](https://github.com/rasbt/LLMs-from-scratch)):<br>
*"LoRA is elegant — it exploits the structure of fine-tuning without touching the original weights."*

---
zoom: 0.87
---

# Mixture of Experts (MoE)

<div class="grid grid-cols-[3fr_5fr] gap-8">
<div>

<br>

#### **Idea:** Replace the FFN layer with **many expert networks** + a router that selects 2 per token
</div>
<div>
  <figure>
    <img src="/MoE_1.svg" style="width: 760px !important;">
      <figcaption style="color:#b3b3b3ff; font-size: 11px; position: absolute; right: 40px"><br>MoE architecture — router selects top-K experts. Image source:
      <a href="https://arxiv.org/pdf/2209.01667">arXiv:2209.01667</a>
    </figcaption>
  </figure>
</div>
</div>

<div class="grid grid-cols-[4fr_2fr] gap-8">
<div>
<br>

#### **Benefits:**
  * **More parameters** (capacity) without more compute per token<br> — each token only activates 2 experts
  * Different experts **specialize** in different content types
  * Scales efficiently across many GPUs

<br>

#### **DeepSeek-V3 (2024):**
  * 671B total parameters
  * Only **37B activated per token** (56 experts, top-2)
  * Matches GPT-4 at fraction of inference cost
</div>
<div>

<br>
<br>
<br>

#### **Challenges:**
- Load balancing across experts
- Communication overhead in distributed training
- Expert collapse (some experts underused)

</div>
</div>

---
zoom: 0.7
---

# Open-Source LLMs: The Revolution

#### **LLaMA (Meta AI, 2023):** Proved you can match GPT-3 with 25× fewer parameters

<div class="grid grid-cols-[3fr_4fr] gap-8">
<div>

**LLaMA 1 (Feb 2023):**
- 7B, 13B, 33B, 65B parameters
- Trained Chinchilla-optimally on 1T+ tokens
- **7B model beats GPT-3 175B on many benchmarks!**
- Proof: smaller + more data > larger + less data

<br>

**LLaMA 2 (Jul 2023):**
- Commercial use license
- 7B, 13B, 70B; 4K → better context
- RLHF fine-tuned chat variants

<br>

**LLaMA 3.1 (Jul 2024):**
- 8B, 70B, **405B** parameters
- 128K context window
- 405B competitive with GPT-4 on benchmarks
- Apache 2.0 license

</div>
<div>

**Other notable open models:**

| Model | Org | Size | Key feature |
|---|---|---|---|
| Mistral 7B | Mistral AI | 7B | GQA, SWA |
| Mixtral 8×7B | Mistral AI | MoE 47B | Best open model (2023) |
| Gemma 2 | Google | 9B, 27B | Efficient, safe |
| Phi-4 | Microsoft | 14B | Synthetic data |
| DeepSeek-R1 | DeepSeek | 671B | RL reasoning, MIT |
| Qwen2.5 | Alibaba | 7B-72B | Multilingual |
| GPT-OSS | OpenAI | 20B,120B | First OpenAI open model since GPT-2 |

<br>

**The ecosystem:** Ollama, LM Studio, llama.cpp let you run 7B models on a MacBook!

</div>
</div>