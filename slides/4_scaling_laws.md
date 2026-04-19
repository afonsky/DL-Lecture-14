
---
layout: center
class: text-center
hideInToc: true
---

<br>

# Part 4

# Scaling Laws
# *Why bigger is (usually) better*

[Kaplan et al. — OpenAI, 2020](https://arxiv.org/abs/2001.08361)

---
zoom: 0.85
---

# Neural Scaling Laws

<div class="grid grid-cols-[3fr_2fr] gap-8">
<div>

**Key finding ([Kaplan et al., 2020](https://arxiv.org/abs/2001.08361)):** Loss improves **predictably** with scale

$$\text{Loss} \propto N^{-0.076} \quad \text{(model parameters)}$$
$$\text{Loss} \propto D^{-0.095} \quad \text{(training tokens)}$$
$$\text{Loss} \propto C^{-0.050} \quad \text{(compute budget)}$$

These are **power laws** — straight lines on log-log plots

<br>

**Practical implication:**
- Given a compute budget, predict final model performance **before training**
- Larger models are more sample-efficient
- Architecture details matter far less than scale

</div>
<div>

  <figure>
    <img src="/scaling_law.png" style="width: 560px !important;">
      <figcaption style="color:#b3b3b3ff; font-size: 11px; position: absolute"><br>Image source: <a href="Kaplan et al., 2020">https://arxiv.org/abs/2001.08361</a>
    </figcaption>
  </figure>

<br>

**Smooth, predictable improvement**  
No sudden phase transitions in loss

<br>

**[The Bitter Lesson](http://www.incompleteideas.net/IncIdeas/BitterLesson.html)** (Rich Sutton, 2019):
> *"Computation wins. Methods that leverage scale always beat hand-crafted solutions in the long run."*

</div>
</div>

---
zoom: 0.75
---

# Chinchilla: Compute-Optimal Training

<div class="grid grid-cols-[3fr_2fr] gap-8">
<div>

**Hoffmann et al. showed that GPT-3 was undertrained!**

<br>

**Kaplan's (incorrect) advice:**
> "Given a fixed compute budget, maximize model size. Train on relatively few tokens."

**[Chinchilla](https://arxiv.org/abs/2203.15556)'s finding: (DeepMind, 2022)**
> "You should train a **smaller model on much more data**."

<br>

| Model | Params | Tokens | Performance |
|---|---|---|---|
| GPT-3 | 175B | 300B | Baseline |
| Chinchilla | **70B** | **1.4T** | **Better!** |

**Chinchilla with 4× fewer params beats GPT-3** because it was trained on 4× more data.

**Rule of thumb: ~20 tokens per parameter**

</div>
<div>

<br>

**The Chinchilla laws:**

$$N_{\text{optimal}} \propto C^{0.5}$$
$$D_{\text{optimal}} \propto C^{0.5}$$

Scale **parameters and data equally**

<br>

**Real-world impact:**
- LLaMA (Meta, 2023): 7B model trained on 1T+ tokens → beats GPT-3!
- Mistral 7B outperforms LLaMA-2 13B
- **Smaller + better-trained > Bigger + undertrained**

<br>

This insight enabled the **open-source LLM revolution**

</div>
</div>

---
zoom: 0.8
---

# Emergent Abilities of LLMs

#### **Emergence** ([Wei et al., 2022](https://openreview.net/pdf?id=yzkSU5zdwD)) = abilities that appear **suddenly** at a certain scale

<div class="grid grid-cols-[2fr_3fr] gap-8">
<div>
<br>

#### **Examples of emergent abilities:**
- Multi-step arithmetic
- Chain-of-thought reasoning
- Multi-language understanding
- Code generation
- Analogy completion
- Theory of mind (partial)
- Instruction following

<br>

#### **Key debate:** Are emergent abilities real phase transitions, or artifacts of how we measure?

([Schaeffer et al., 2023](https://arxiv.org/abs/2304.15004) argue: with smoother metrics, the transition looks smooth too)
</div>
<div>
<br>
  <figure>
    <img src="/llms_emergent_abilities.png" style="width: 560px !important;">
      <figcaption style="color:#b3b3b3ff; font-size: 11px; position: absolute"><br>Image source: <a href="Wei et al., 2022">https://openreview.net/pdf?id=yzkSU5zdwD</a>
    </figcaption>
  </figure>

<br>

**Practical implication:** You cannot always predict what a larger model will suddenly be able to do — experiments at small scale don't predict everything

</div>
</div>

---
zoom: 0.83
---

# The LLM Landscape (2024–2025)

<div class="grid grid-cols-[5fr_4fr] gap-5">
<div>

**Closed-source (API access):**
- **GPT-4o** (OpenAI) — multimodal, fast, widely deployed
- **Claude 3.5 / 3.7** (Anthropic) — best coding & reasoning
- **Gemini 1.5 / 2.0 Pro** (Google) — 1M+ token context
- **o1 / o3** (OpenAI) — reasoning via chain-of-thought at scale

<br>

**Open-weight:**
- **LLaMA 3.1** (Meta) — 8B, 70B, 405B; strong baseline
- **Mixtral 8×7B / 8×22B** (Mistral AI) — MoE, Apache 2.0
- **DeepSeek-V3** (DeepSeek) — 671B MoE, GPT-4 level
- **Qwen2.5** (Alibaba), **Phi-4** (Microsoft)

</div>
<div>

**Key trends 2024–2025:**
- Open models closing the gap fast
- MoE architecture is now standard
- Context windows: 8K → 128K → 1M tokens
- Multimodal: text + image + code + audio + video
- Reasoning models (o1, DeepSeek-R1, QwQ)

<br>

**DeepSeek-R1 (Jan 2025)** — shock to the industry:
- Competitive with o1 on reasoning benchmarks
- Trained for ~\$6M (vs billions for GPT-4)
- Fully open weights and training recipe
- Learned to "think" via pure RL

</div>
</div>