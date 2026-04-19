---
layout: center
class: text-center
hideInToc: true
---

<br>

# Part 2

# BERT
# *Bidirectional Encoder Representations<br> from Transformers*

[Devlin, Chang, Lee, Toutanova — Google, 2018](https://arxiv.org/abs/1810.04805)

---
zoom: 0.73
---

# BERT: The Big Picture

<div class="grid grid-cols-[4fr_2fr] gap-8">
<div>

**BERT** combined the best of ELMo and GPT:

| | ELMo | GPT | **BERT** |
|---|---|---|---|
| Architecture | BiLSTM | Transformer Decoder | **Transformer Encoder** |
| Context | Bidirectional | Left-to-right only | **Bidirectional** |
| Fine-tuning | Frozen + task arch | All params | **All params** |
| Task architecture | Task-specific | Minimal change | **Minimal change** |

<br>

**BERT improved SoTA on 11 NLP tasks** including:
- GLUE benchmark (8 tasks)
- SQuAD 1.1 and 2.0 (question answering)
- Named Entity Recognition
- SWAG (commonsense reasoning)

</div>
<div>

<br>

**Two model sizes:**

| | BERT-base | BERT-large |
|---|---|---|
| Layers | 12 | 24 |
| Hidden size | 768 | 1024 |
| Attention heads | 12 | 16 |
| Parameters | **110M** | **340M** |

<br>

Built on the **Transformer encoder** stack from "Attention Is All You Need"

Each token attends to ALL other tokens simultaneously

</div>
</div>

---
zoom: 0.75
---

# BERT Input Representation

<center>
  <figure>
    <img src="/bert-input.svg" style="width: 830px !important;">
      <figcaption style="color:#b3b3b3ff; font-size: 11px; position: absolute"><br>Image source:
      <a href="https://d2l.ai/chapter_natural-language-processing-pretraining/bert.html">d2l.ai</a>
    </figcaption>
  </figure>
</center>

<br>

**Three embeddings summed together:**

- **Token embeddings** — WordPiece subword tokenization (30,000 vocab)
- **Segment embeddings** — which sentence the token belongs to (A or B)
- **Position embeddings** — where in the sequence (learned, not sinusoidal)

**Special tokens:**
- `[CLS]` — prepended to every input; its output encodes the whole sequence for classification
- `[SEP]` — marks end of a sentence or separates two sentences in a pair

---
zoom: 0.88
---

# Pre-training Task 1: Masked Language Model (MLM)

**Idea:** Hide some tokens, predict them using BOTH left AND right context (like a "fill-in-the-blank" game)

```
Original:  "The cat sat on the mat in the garden"

Masked:    "The cat [MASK] on the [MASK] in the garden"
                    ↑                ↑
          predict "sat"        predict "mat"
            using ALL surrounding context
```

<br>

<div class="grid grid-cols-[4fr_2fr] gap-8">
<div>

**15% of tokens are randomly selected, then:**
- **80%** replaced with `[MASK]`
- **10%** replaced with a random token
- **10%** kept unchanged (but still predicted)

**Why not always use `[MASK]`?**
- `[MASK]` never appears at inference time → train-test mismatch
- Random replacements force the model to **never ignore any token**

</div>
<div>

<br>

**Why is this bidirectional?**

To predict a masked token, BERT must use context from **both sides**:

```
"The cat [MASK] on the mat"
  ↑ left context    ↑ right context
```

GPT's left-to-right LM could never do this!

</div>
</div>

---
zoom: 0.9
---

# Pre-training Task 2: Next Sentence Prediction (NSP)

<br>

**Idea:** Predict whether two sentences naturally follow each other

<div class="grid grid-cols-2 gap-8">
<div>

**50% of the time — actual consecutive sentences:**
```
Sentence A: "The dog chased the cat."
Sentence B: "The cat climbed up the tree."

Label: IsNext ✅
```

**50% of the time — random sentence from corpus:**
```
Sentence A: "The dog chased the cat."
Sentence B: "Penguins are native to Antarctica."

Label: NotNext ❌
```

</div>
<div>

<br>

**Purpose:**
- Learn relationships between sentences
- Helps tasks like: Natural Language Inference, Question Answering

<br>

**Later found to be controversial:**

> **RoBERTa (Facebook, 2019):** Removing NSP **improved** performance — it was too easy!

> **ALBERT (Google, 2019):** Replaced NSP with **Sentence Order Prediction** (SOP) — harder and more useful

</div>
</div>

---
zoom: 0.94
---

# Fine-tuning BERT: One Model, Many Tasks

<br>

**The elegance of BERT:** Pretrain once → fine-tune for any NLP task in 3–4 epochs

<div class="grid grid-cols-2 gap-8">
<div>

**Single text classification** (sentiment, CoLA):
- Input: `[CLS] text [SEP]`
- Use `[CLS]` output → linear → class label

<center>
  <figure>
    <img src="/bert-one-seq.svg" style="width: 400px !important;">
      <figcaption style="color:#b3b3b3ff; font-size: 11px; position: absolute"><br>Image source: <a href="https://d2l.ai">d2l.ai</a>
    </figcaption>
  </figure>
</center>

</div>
<div>

**Text pair classification** (NLI, semantic similarity):
- Input: `[CLS] text_A [SEP] text_B [SEP]`
- Use `[CLS]` output → linear → label

<center>
  <figure>
    <img src="/bert-two-seqs.svg" style="width: 400px !important;">
      <figcaption style="color:#b3b3b3ff; font-size: 11px; position: absolute"><br>Image source: <a href="https://d2l.ai">d2l.ai</a>
    </figcaption>
  </figure>
</center>

</div>
</div>

---
zoom: 0.9
---

# Fine-tuning BERT: Token-Level Tasks

<div class="grid grid-cols-2 gap-8">
<div>

**Question Answering** (SQuAD):
- Input: `[CLS] question [SEP] context [SEP]`
- Predict **start** and **end** token of the answer span

<center>
  <figure>
    <img src="/bert-qa.svg" style="width: 400px !important;">
      <figcaption style="color:#b3b3b3ff; font-size: 11px; position: absolute"><br>Image source: <a href="https://d2l.ai">d2l.ai</a>
    </figcaption>
  </figure>
</center>

</div>
<div>

**Named Entity Recognition (token tagging):**
- Each token gets a label: `B-PER`, `I-PER`, `O`, `B-ORG`, ...

<center>
  <figure>
    <img src="/bert-tagging.svg" style="width: 400px !important;">
      <figcaption style="color:#b3b3b3ff; font-size: 11px; position: absolute"><br>Image source: <a href="https://d2l.ai">d2l.ai</a>
    </figcaption>
  </figure>
</center>

</div>
</div>

<br>

**Practical takeaway:** Fine-tuning BERT is fast and requires minimal data. A few thousand labeled examples are often enough!

---
zoom: 0.95
---

# BERT in Practice: HuggingFace 🤗

<br>

**Fine-tuning BERT for sentiment analysis in ~10 lines:**

```python
from transformers import BertTokenizer, BertForSequenceClassification
from transformers import Trainer, TrainingArguments

# Load pretrained model
model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

# Tokenize dataset
inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")

# Train with HuggingFace Trainer
training_args = TrainingArguments(output_dir="./results", num_train_epochs=3,
                                   per_device_train_batch_size=16)
trainer = Trainer(model=model, args=training_args, train_dataset=train_dataset)
trainer.train()
```

<br>

**~3 epochs on 1 GPU → state-of-the-art results on many benchmarks!**

---
zoom: 0.8
---

# The BERT Family

<div class="grid grid-cols-2 gap-8">
<div>

**RoBERTa** (Facebook AI, 2019)
- Removed NSP — found it unhelpful
- Trained 10× longer, 10× more data (160GB vs 16GB)
- Dynamic masking (different mask each epoch)
- **Consistently outperforms BERT on all benchmarks**

<br>

**DistilBERT** (Hugging Face, 2019)
- 40% smaller, 60% faster than BERT-base
- 97% of BERT's performance via **knowledge distillation**
- Student model learns from teacher BERT's soft probability outputs
- **Go-to for production deployments** (mobile, edge)

</div>
<div>

**ALBERT** (Google, 2019)
- Factorized embedding: small vocabulary embedding, project to larger hidden size
- **Cross-layer parameter sharing** — same weights for every Transformer block
- Replaces NSP with **SOP** (Sentence Order Prediction)
- 18× fewer parameters than BERT-large, matches or beats it

<br>

**DeBERTa** (Microsoft, 2020)
- Disentangled attention: content and position separately
- Enhanced mask decoder for MLM
- **Best BERT-family model** on GLUE/SuperGLUE

</div>
</div>