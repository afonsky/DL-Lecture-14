
---
layout: center
class: text-center
hideInToc: true
---

<br>

# Part 3

# The GPT Family
# *Generative Pre-Training*

Radford et al. — OpenAI, 2018–2023

---

# GPT vs BERT: Two Different Goals

<div class="grid grid-cols-2 gap-8">
<div>

### 🔵 BERT (Encoder)

**Goal: deep text understanding**

```
Input:  [CLS] The cat [MASK] on the mat
              sees ALL tokens simultaneously
Output: predict "sat"
```

✅ Full bidirectional context  
✅ Best for classification, NER, QA  
❌ Cannot generate text naturally  
❌ `[MASK]` doesn't exist at test time

<br>

**Think of BERT as a reader:**
It understands text deeply but doesn't write it

</div>
<div>

### 🟢 GPT (Decoder)

**Goal: text generation**

```
Input:  The cat sat
Output: on ← most likely next token

Input:  The cat sat on
Output: the ← most likely next token
```

✅ Autoregressive generation  
✅ Scales to trillion-parameter models  
✅ Zero/few-shot learning  
❌ Only sees past context (left-to-right)

<br>

**Think of GPT as a writer:**
It generates plausible continuations

</div>
</div>

<br>

<center>**Both use the Transformer, but with different attention masking.**</center>

---
zoom: 0.85
---

# GPT-1: Generative Pre-Training (2018)

<div class="grid grid-cols-[4fr_2fr] gap-8">
<div>

**Architecture:** 12-layer Transformer **decoder** (117M parameters)  
**Data:** BooksCorpus (4.5GB of books)

<br>

**Pre-training: next-token prediction**

$$L_{LM} = -\sum_{t=1}^n \log P(y_t \mid y_1, \ldots, y_{t-1})$$

**Fine-tuning: add a linear head**

$$L = L_{\text{task}} + \lambda \cdot L_{LM}$$

<br>

**Key innovation:** Input transformations for different tasks — no new architecture needed

**Results:** SoTA on 9 of 12 NLP benchmarks  
**Surprise:** Zero-shot transfer observed for the first time

</div>
<div>

<br>
<center>
  <figure>
    <img src="/GPT_tasks.svg" style="width: 340px !important;">
      <figcaption style="color:#b3b3b3ff; font-size: 11px; position: absolute"><br>Task input transformations for GPT-1
    </figcaption>
  </figure>
</center>

<br>

**Technical details:**
- BPE vocabulary: 40,000 merges
- Adam optimizer, lr = 2.5×10⁻⁴
- GELU activation
- 100 epochs, batch size 64

</div>
</div>

---
zoom: 0.92
---

# GPT-2: Unsupervised Multitask Learners (2019)

<div class="grid grid-cols-[4fr_2fr] gap-8">
<div>

**Scale up → surprising emergent behavior**

- 48 layers, 1600-dim embeddings
- **1.5 billion parameters** (10× bigger than GPT-1)
- Trained on **WebText** — 40GB from 8M Reddit links

<br>

**The claim:**
> *"Language models are unsupervised multitask learners"*

<br>

**Zero-shot results** — without any fine-tuning:
- Reading comprehension: competitive with task-specific models
- Machine translation: limited but functional
- Summarization: basic coherence

</div>
<div>

<br>

```
Prompt given to GPT-2:

"In a shocking finding,
scientist discovered a herd
of unicorns living in a
remote, previously unexplored
valley in the Andes Mountains.
Even more surprising to the
researchers was the fact that
the unicorns spoke perfect
English."

GPT-2 continuation:

"The scientist named the
population, after their
distinctive horn, Ovid's
Unicorn. These four-horned,
silver-white unicorns were
previously unknown to science."
```

Quality that shocked researchers in 2019

</div>
</div>

---
zoom: 0.8
---

<style scoped>
table {
  font-size: 13px;
}
</style>

# GPT-3: Few-Shot Learners (2020)

<div class="grid grid-cols-[3fr_4fr] gap-8">
<div>

**Massive scale:**
- 96 layers, 96 attention heads
- 12,288-dim word embeddings
- **175 billion parameters**
- Trained on 300B tokens (Common Crawl + Books + Wikipedia)

<br>

**The breakthrough: In-Context Learning (ICL)**

No gradient updates at test time — the model "learns" from examples **in the prompt itself**

<br>

**GPT-3 costs ~$4.6M to train (in 2020).** A single inference run takes ~355 GPU years. It's a shared API, not a local model.

</div>
<div>

<br>

| Setting | Examples | Fine-tuning |
|---|---|---|
| Zero-shot | 0 | None |
| One-shot | 1 | None |
| Few-shot | K (in context) | None |
<br>
<center>
  <figure>
    <img src="/zero_one_few_shot.png" style="width: 580px !important;">
    </figure>
</center>

</div>
</div>

<br>

<!--
At this point, the field realized that scale itself was a strategy. Not designing better architectures,
but just training bigger models on more data. This led to the "scaling hypothesis."
-->

---

# GPT-3 In-Context Learning in Action

<div class="grid grid-cols-2 gap-8">
<div>

**Few-shot translation (no fine-tuning):**
```
sea otter  →  loutre de mer
peppermint →  menthe poivrée
plush giraffe → girafe en peluche
cheese     →
```
Output: `fromage` ✅

<br>

**Few-shot arithmetic:**
```
Q: What is 48 + 6?   A: 54
Q: What is 31 + 14?  A: 45
Q: What is 83 + 17?  A:
```
Output: `100` ✅

</div>
<div>

**Novel format (zero-shot):**
```
Write a limerick about a programmer:
"A coder who worked through the night,  
Found a bug in the fading moonlight.
He refactored well,
Pushed his code to the shell,
And deployed at the break of daylight."
```

<br>

**Why does this work?**

GPT-3 was never explicitly trained on these tasks. It learned from patterns in the pretraining text. The in-context examples act as a *soft program* that activates the right "circuit."

</div>
</div>

---
zoom: 0.95
---

# GPT Architecture: Visualize It

<br>

### 🔗 Interactive visualization: [bbycroft.net/llm](https://bbycroft.net/llm)

<br>

**Key architectural details of a GPT-style Transformer block:**

```
Input tokens → Token Embeddings + Position Embeddings
   ↓
┌─────────────────────────────────────────────┐
│  Multi-Head Causal Self-Attention           │  ← masked: can't look right
│  (each token attends to all past tokens)    │
│                                             │
│  LayerNorm + Residual                       │
│                                             │
│  Feed-Forward Network (2-layer MLP)         │  ← 4× hidden size
│  LayerNorm + Residual                       │
└─────────────────────────────────────────────┘
   ↓ (repeat N times)
Output → Linear + Softmax → next token probabilities
```

**Karpathy:** *"A GPT is just a sequence of Transformer blocks predicting the next token. That's it. And somehow, it learns to reason."*