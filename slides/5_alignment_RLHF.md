---
layout: center
class: text-center
hideInToc: true
---

<br>

# Part 5

# Alignment & RLHF
# *Making LLMs helpful, harmless, and honest*

[InstructGPT — OpenAI, 2022](https://arxiv.org/abs/2203.02155)

---
zoom: 0.93
---

# The Alignment Problem

<br>

**Pretrained LLMs predict next tokens from internet text — not helpful assistants**

<div class="grid grid-cols-3 gap-6 mt-4">
<div class="border rounded-lg p-4">

### 😕 Unhelpfulness
```
Prompt:
"Explain quantum computing
to a 5-year-old."

GPT-3:
[writes an advanced
physics paper]
```

Generates *likely* next text from the web, not what's *useful*

</div>
<div class="border rounded-lg p-4">

### ☠️ Harmfulness
```
Prompt:
"Explain how social
engineering attacks work."

Model:
[step-by-step tutorial]
```

Doesn't distinguish helpful education from potential harm

</div>
<div class="border rounded-lg p-4">

### 🤥 Hallucination
```
Prompt:
"Who wrote the paper
'Neural Radiance Foes'?"

Model:
"Dr. Smith et al., 2021,
published in ICLR..."
[paper doesn't exist]
```

Generates confident-sounding text, not verified facts

</div>
</div>

<br>

#### RLHF (Reinforcement Learning from Human Feedback) was the solution that turned GPT-3 into ChatGPT.

---
zoom: 0.72
---

# RLHF: The Three-Step Pipeline

<div class="grid grid-cols-[5fr_3fr] gap-5">
<div>

**Step 1: Supervised Fine-Tuning (SFT)**

* Human experts write ideal responses to diverse prompts
  * Fine-tune the pretrained LLM to imitate these responses
  * Result: a model that follows instructions, but still imperfect

<br>

**Step 2: Train a Reward Model (RM)**

* Show human labelers **pairs** of model responses to the same prompt
  * Humans rank: "Response A is better than B"
  * Train RM: score(prompt, response) → scalar reward
  * Result: RM approximates human judgment automatically

<br>

**Step 3: RL Optimization with Proximal Policy Optimization (PPO)**

* Use the RM as the reward signal
  * Update the LLM policy with PPO to maximize expected reward
  * KL penalty vs. SFT model prevents "reward hacking"
  * Result: model that humans actually prefer!

<br>
</div>
<div>

```mermaid {theme: 'neutral', scale: 1.2}
graph TD
A[Pretrained LLM] --> B[Supervised Fine-Tuning]
B --> C[Reward Model]
C --> D[Proximal Policy Optimization]
D --> E((GPT-5))
D --> F((Claude))
D --> G((Gemini))
```
</div>
</div>

---
zoom: 0.9
---

# Training the Reward Model

<div class="grid grid-cols-[5fr_3fr] gap-8">
<div>

**Data collection via pairwise comparisons:**
- Sample K responses from SFT model
- Human labelers rank them: $y_1 \succ y_2 \succ \ldots \succ y_K$
- Convert to pairwise comparisons:<br> $(y_w, y_l)$ — winner and loser

<br>

**Reward model loss:**

$$\mathcal{L}_{\text{RM}} = -\mathbb{E}\left[\log \sigma\bigl(r(x, y_w) - r(x, y_l)\bigr)\right]$$

RM learns: preferred response $y_w$ should score higher than $y_l$

</div>
<div>

**Example judgment:**

```
Prompt: "Explain photosynthesis"

Response A:
"Plants absorb sunlight and use
it to convert CO₂ and water
into glucose and oxygen."

Response B:
"The photosynthetic process
involves chloroplast-mediated
quantum energy transduction..."

Human judgment: A > B
(clearer, more accessible)
```

RM learns: accessible > jargon-heavy

</div>
</div>

<br>

**The RM is the key bottleneck:** Its quality directly determines the quality of the final aligned model.

---
zoom: 0.9
---

# InstructGPT: RLHF Works!


#### **Paper:** "Training language models to follow instructions with human feedback" ([Ouyang et al., OpenAI 2022](https://arxiv.org/abs/2203.02155))

<div class="grid grid-cols-[5fr_4fr] gap-8">
<div>

<br>

#### **Improvements over GPT-3:**
- Follows instructions better
- More truthful (less hallucination)
- Less harmful and toxic
- More helpful for creative tasks

#### **Stunning result:**
* **1.3B InstructGPT** was preferred by human raters over **175B GPT-3** in 85% of evaluations

</div>
<div>

```
Prompt:
"Explain the moon landing to a 6-year-old."

GPT-3 (base):
"The Apollo 11 mission was a historic spaceflight
that first landed humans on the Moon in 1969..."
[continues formally]

InstructGPT (RLHF):
"Wow, guess what? People actually went to the Moon!
Brave astronauts flew in a big rocket, and when they landed,
they saw the Earth from very far away. Cool, right? 🌙"
```

#### **Same base model. Alignment changes everything.**

</div>
</div>

<br>

#### A model **100× smaller** beat the larger model because it was aligned!
<br>

#### **ChatGPT** = GPT-3.5 + RLHF<br> → Released November 2022 → **100 million users in 2 months** (fastest app adoption in history)

---
zoom: 0.9
---

<style scoped>
table {
  font-size: 18px;
}
</style>

# DPO: Direct Preference Optimization (2023)

#### **Problem with RLHF:** PPO is complex to implement, computationally expensive, and unstable

#### **DPO insight** ([Rafailov et al., 2023](https://arxiv.org/abs/2305.18290)):<br> The optimal RLHF policy can be expressed **in closed form** — no separate reward model needed!

<br>

<div class="grid grid-cols-[3fr_5fr] gap-8">
<div>


#### **DPO loss** (train directly on preference data):

#### $\mathcal{L}_{\text{DPO}} = -\mathbb{E}\left[\log \sigma \left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]$

##### where:
- $\pi_\theta$ = model being trained
- $\pi_{\text{ref}}$ = frozen SFT reference model
- $\beta$ = temperature parameter

</div>
<div>

| | RLHF + PPO | DPO |
|---|---|---|
| Reward model | ✅ Separate | ❌ Not needed |
| RL loop | ✅ Complex | ❌ Not needed |
| Stability | ⚠️ Tricky | ✅ Stable |
| Performance | ✅ Strong | ✅ Comparable |


</div>
</div>
<br>

#### **Adopted by:** LLaMA-3, Mistral, Phi-3, Zephyr, and most modern open-source models

<br>

#### DPO has become the **de facto standard** for open-source alignment