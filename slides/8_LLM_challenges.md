

---
layout: center
class: text-center
hideInToc: true
---

<br>

# Part 8

# Challenges & The Road Ahead

---
zoom: 0.85
---

# What LLMs Still Can't Do Well

<div class="grid grid-cols-2 gap-8">
<div>

**Hallucination:**
```
Q: "Who wrote 'Attention Is All You Need'?"
A: "Vaswani et al., 2017." ← Correct ✅

Q: "Cite a paper on neural radiance fields 
    for autonomous driving, 2023."
A: "Liu et al., 'NeRF-Drive: Neural Radiance 
    Fields for Autonomous Navigation', 
    CVPR 2023."  ← This paper doesn't exist! ❌
```

LLMs generate **plausible-sounding text**, not verified facts. They don't "know" what they know.

<br>

**Reasoning failures:**
```
"How many 'r's in 'strawberry'?" → 3  ✅ (finally!)
"9.11 vs 9.9, which is bigger?" → GPT-3.5 says 9.11 ❌
"Is 17077 a prime number?" → often wrong ❌
```

</div>
<div>

<br>

**Yann LeCun's critique:**

> *"Auto-regressive LLMs are not the path to AGI. They don't have a persistent world model, cannot plan, and are inconsistent. They are impressive text predictors, not reasoning agents."*

<br>

**LeCun's alternative: [JEPA](https://arxiv.org/abs/2301.08243)**
- **J**oint **E**mbedding **P**redictive **A**rchitecture
- Predict in **representation space**, not token space
- Build internal **world models** like mammals
- More like how biological brains work

<br>

**Key question:** Is scaling the path to AGI, or do we need a fundamentally different approach?

</div>
</div>

---
zoom: 0.73
---

# Key Challenges in LLM Development

<div class="grid grid-cols-3 gap-6">
<div class="border rounded-lg p-4">

### 🔒 Safety & Alignment
- RLHF doesn't fully solve alignment
- Jailbreaking and prompt injection
- Sycophancy — models agree with users
- Bias from training data (gender, race, culture)
- Long-term alignment (AI deception)

</div>
<div class="border rounded-lg p-4">

### ⚡ Efficiency & Cost
- Frontier model training: \$100M+
- Inference at scale: billions of API calls/day
- Quantization (INT8, INT4, 2-bit)
- Speculative decoding
- KV-cache optimization
- Model distillation

</div>
<div class="border rounded-lg p-4">

### 📊 Evaluation
- Benchmarks saturate quickly
- Data contamination widespread
- Human evals: expensive, subjective
- "Goodhart's Law": model optimizes for the metric, not the goal
- Need dynamic, adversarial evals

</div>
</div>

<br>

<div class="grid grid-cols-2 gap-6">
<div class="border rounded-lg p-4">

### 📏 Long Context
- "Lost in the middle" problem — models ignore center of long contexts
- Retrieval within 1M token context
- Computational cost: O(n²) attention

</div>
<div class="border rounded-lg p-4">

### 👁️ Multimodality
- GPT-4o, Claude 3, Gemini: text + images + audio
- Video understanding (Gemini 1.5, Sora)
- Embodied AI: robots that understand language
- 3D spatial reasoning

</div>
</div>

---
zoom: 0.75
---

# The Road Ahead

<div class="grid grid-cols-[3fr_2fr] gap-8">
<div>

**Near-term research directions:**

- **Reasoning at test time**: o1/o3/DeepSeek-R1-style — spending more compute thinking before answering
- **World models**: video prediction, physical simulation (Genie 2, Sora)
- **Multimodal natively**: audio-in, image-in,<br> video-out from scratch (GPT-4o)
- **Efficient inference**: speculative decoding, KV-cache, flashattention
- **Agents in the wild**: Devin (AI SWE), Claude Computer Use, browser agents

<br>

**What's changing for YOU:**

- **Copilot / Cursor**: coding with LLMs is the new norm
- **Scientific discovery**: protein folding, drug design, materials
- **Education**: personalized AI tutors (Khan Academy, etc.)
- **Healthcare**: clinical notes, diagnosis assistance, radiology

</div>
<div>

**Karpathy's "Software 2.0" vision:**

> *"Neural networks are not just another tool — they are a new way to write software. We specify intent (as data), and gradient descent finds the program."*

<br>

**The open debate:**

| Camp | View |
|---|---|
| OpenAI/Google | Scale → AGI |
| LeCun (Meta) | Need world models |
| Bengio | Need causal reasoning |
| Sutton | Compute wins, always |

<br>

**One thing everyone agrees:**  
LLMs are already transforming every field of knowledge work.

</div>
</div>

