---
layout: center
class: text-center
hideInToc: true
---

<br>

# Part 1

# The Representation Problem

*Why one vector per word isn't enough*

---
zoom: 0.88
---

# The Polysemy Problem

<div class="grid grid-cols-[3fr_2fr] gap-8">
<div>

**Word2Vec and GloVe** assign **one fixed vector** per word — forever

```python
# word2vec: one embedding for any context
embed("bank") == embed("bank")  # always!
```

<br>

**But words have multiple meanings:**

```
"I went to the bank to deposit cash."
          ↑ financial institution

"I sat on the bank of the river."
          ↑ riverbank

"The pilot will bank left after takeoff."
          ↑ to tilt an aircraft
```

**The model assigns the same vector to all three.**

</div>
<div>

<br>

**Polysemy** = one word, many meanings

Other tricky words:
- *crane* (bird / machine)
- *lead* (metal / to guide)
- *fine* (acceptable / penalty)
- *bat* (animal / sports equipment)

<br>

**This hurts tasks like:**
- Word sense disambiguation
- Coreference resolution
- Machine translation
- Question answering

</div>
</div>

<!--
Ask the students: how many meanings does "run" have? Google says 645 senses!
Static embeddings average across all of them. This is a fundamental limitation.
-->

---
zoom: 0.8
---

# Word2Vec: Powerful but Context-Free

<div class="grid grid-cols-[3fr_2fr] gap-8">
<div>

#### **What [word2vec](https://arxiv.org/abs/1301.3781) does well:**

```python
# Beautiful semantic analogies!
king - man + woman ≈ queen
Paris - France + Italy ≈ Rome
walked - walk + swim ≈ swam
```

<br>

#### **The training idea (Skip-gram):**
- Given center word → predict context words
- Learn vectors so similar words have similar embeddings

</div>
<div>
<center>
  <figure>
    <img src="/skip-gram.svg" style="width: 420px !important;">
      <figcaption style="color:#b3b3b3ff; font-size: 11px; position: absolute"><br>Skip-gram: predict context from center word
    </figcaption>
  </figure>
</center>
</div>
</div>

<br>

| Property | Word2Vec / [GloVe](https://aclanthology.org/D14-1162/) | Contextual Embeddings |
|---|---|---|
| Context-sensitive | ❌ One vector per word | ✅ Vector depends on context |
| Analogies | ✅ Excellent | ✅ Excellent |
| Polysemy | ❌ Cannot handle | ✅ Handles naturally |

---

# ELMo: Context Enters the Picture

##### **ELMo** ([Embeddings from Language Models, Peters et al., 2018](https://arxiv.org/abs/1802.05365)) — first major contextual representation

<div class="grid grid-cols-[3fr_2fr] gap-8">
<div>

**Key idea:** Pretrain a deep **bidirectional LSTM** on language modeling, then use all layer representations

```
Input:   "I went to the bank to deposit cash"
                ↑
Layer 0: character CNN → base embedding
Layer 1: BiLSTM → captures local syntax
Layer 2: BiLSTM → captures semantics

ELMo("bank") = γ·(w₀·h₀ + w₁·h₁ + w₂·h₂)
                ↑
  task-specific learned weighted sum
```

<br>

**Result:** "bank" gets a **different vector** in each context

**Improved SoTA on 6 NLP tasks** — sentiment, NER, QA, coreference, SRL, NLI

</div>
<div>

<br>

**Limitation:** ELMo is a **feature extractor**, not a full pre-training framework

```
Pretrained BiLSTM
(frozen after ELMo training)
        ↓
  ELMo features    ←─────┐
        +                │
Task-specific model  ────┘
(e.g. BiLSTM+CRF for NER)
```

Every new task still needs its **own architecture** designed from scratch

</div>
</div>

---

# The Pretrain → Fine-tune Paradigm

<br>

<center>
  <figure>
    <img src="/embs_what_to_do_with_data-min.png" style="width: 770px !important;">
      <figcaption style="color:#b3b3b3ff; font-size: 11px; position: absolute"><br>Image source:
      <a href="https://lena-voita.github.io/nlp_course/transfer_learning.html">Lena Voita's NLP Course — Transfer Learning</a>
    </figcaption>
  </figure>
</center>

<br>
<br>

**The breakthrough insight:** Don't build a new model per task.
Pretrain one massive model on unlabeled text, then fine-tune on a small task-specific dataset.

---
zoom: 0.95
---

# Which Architecture to Pretrain?

<div class="grid grid-cols-3 gap-6 mt-4">
<div class="border rounded-lg p-4">

### 🔵 Encoder-only
*(BERT, RoBERTa)*

Reads all tokens at once — bidirectional context

**Best for understanding:**
- Text classification
- Named entity recognition
- Question answering (extractive)
- Sentence similarity

</div>
<div class="border rounded-lg p-4">

### 🟢 Decoder-only
*(GPT, LLaMA, DeepSeek)*

Reads left-to-right — autoregressive

**Best for generation:**
- Text completion
- Dialogue / chatbots
- Code generation
- Open-ended QA

</div>
<div class="border rounded-lg p-4">

### 🟡 Encoder-Decoder
*(T5, BART, mT5)*

Encoder reads input, Decoder generates output

**Best for transformation:**
- Machine translation
- Summarization
- Data-to-text

</div>
</div>

---
zoom: 0.95
---

# Which Architecture to Pretrain?
<br>
<center>
  <figure>
    <img src="/elmo-gpt-bert.svg" style="width: 560px !important;">
      <figcaption style="color:#b3b3b3ff; font-size: 11px; position: absolute"><br>Image source: <a href="https://d2l.ai/chapter_natural-language-processing-pretraining/bert.html">d2l.ai fig. 15.8.1</a>
    </figcaption>
  </figure>
</center>