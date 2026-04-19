# Motivation: Enormous Growth and Demand

<center>
  <figure>
    <img src="/llm_vs_date.png" style="width: 585px !important;">
      <figcaption style="color:#b3b3b3ff; font-size: 11px; position: right"><br>Data sources: <a href="https://llm-timeline.com">https://llm-timeline.com</a>, <a href="https://en.wikipedia.org/wiki/List_of_large_language_models">https://en.wikipedia.org/wiki/List_of_large_language_models</a>
    </figcaption>
  </figure>
</center>

* ##### Next slide: Milestones of LLMs
  * ##### <span style="color: #40A744">Open source</span>
  * ##### <span style="color: #1766D6">Closed and partial source</span>
  * ##### Data source: [https://llm-timeline.com](https://llm-timeline.com)

---
zoom: 0.7
---

# LLM Timeline

<script setup>
const timelineSource = `
> DEFAULTVIEW 2017-01-01|2026-12-31
- [2017-06-12] #green Transformer | 'Attention Is All You Need' paper introduces the Transformer architecture — the foundation of all modern LLMs.
- [2018-02-15] #green ELMo | Embeddings from Language Models. Contextualized word representations using bidirectional LSTMs.
- [2018-06-11] #green GPT-1 | First GPT model. Decoder-only transformer demonstrating generative pre-training for language understanding.
- [2018-10-11] #green BERT | Bidirectional Encoder Representations from Transformers. Revolutionized NLP benchmarks and became the foundation for search engines.
- [2019-02-14] #green GPT-2 | Initially withheld due to misuse concerns. Showed emergent text generation quality at scale. 'Too dangerous to release.'
- [2019-07-26] #green RoBERTa | Robustly Optimized BERT. Showed BERT was significantly undertrained. Achieved new SOTA with better training.
- [2019-10-23] #green T5 | Text-to-Text Transfer Transformer. Unified framework treating all NLP tasks as text generation.
- [2020-05-28] GPT-3 | 175B parameters. Demonstrated few-shot learning without fine-tuning. Sparked the modern LLM revolution.
- [2021-08-10] Codex | GPT-3 fine-tuned on code. Powered GitHub Copilot. Proved LLMs could write functional programs.
- [2022-01-27] InstructGPT | Introduced RLHF for alignment. Pioneered the technique of training models to follow human instructions safely.
- [2022-03-29] Chinchilla | Proved smaller models trained on more data outperform larger undertrained ones. Redefined scaling laws.
- [2022-07-06] #green BLOOM | First 100B+ open-source multilingual model. Built by 1000+ researchers across 70+ countries. 46 languages.
- [2022-11-30] ChatGPT | GPT-3.5 with RLHF in a chat interface. Reached 100M users in 2 months. Defined the AI era.
- [2023-02-24] LLaMA | LLaMA 1. Leaked weights ignited the open-source LLM revolution. Showed small models can match GPT-3.
- [2023-03-14] GPT-4 | Multimodal (text + vision). Passed the bar exam (90th percentile). Massive leap in reasoning.
- [2023-07-18] #green LLaMA 2 | First truly open-weight large model for commercial use. 7B/13B/70B sizes. RLHF-tuned chat variants.
- [2023-09-27] #green Mistral 7B | Outperformed Llama 2 70B on all benchmarks despite being smaller. Sliding window attention. Apache 2.0.
- [2023-12-06] Gemini 1.0 | Google's multimodal model family (Nano/Pro/Ultra). Natively multimodal from training.
- [2023-12-11] #green Mixtral 8x7B | Open-source Mixture of Experts. Matched GPT-3.5 quality with only 12.9B active params. Game-changer.
- [2024-02-15] Gemini 1.5 Pro | 1 million token context window — 10x previous record. MoE architecture. Processes entire codebases.
- [2024-03-04] Claude 3 | Haiku/Sonnet/Opus family. Opus matched GPT-4 on most benchmarks. 200K context. Vision.
- [2024-04-18] #green Llama 3 | Trained on 15T tokens. 8B and 70B sizes. New open-source SOTA. Massive community adoption.
- [2024-05-13] GPT-4o | 'Omni' model. Native audio/vision/text. 2x faster, 50% cheaper than GPT-4 Turbo.
- [2024-06-20] Claude 3.5 Sonnet | Surpassed GPT-4o and Gemini 1.5 Pro. 2x faster than Claude 3 Opus at lower cost.
- [2024-07-23] #green Llama 3.1 | Largest open model — 405B parameters. Matches GPT-4 on many benchmarks. 128K context.
- [2024-09-12] o1-preview | First 'reasoning' model. Chain-of-thought at inference. PhD-level science/math.
- [2024-12-26] #green DeepSeek V3 | 671B MoE trained for $5.5M. Matches GPT-4o/Claude 3.5 Sonnet. Revolutionized cost efficiency.
- [2025-01-20] #green DeepSeek R1 | Open-source reasoning model rivaling o1. Pure RL approach. Caused market shockwaves.
- [2025-03-25] Gemini 2.5 Pro | #1 LMArena. Built-in reasoning. 1M context. Best overall model at launch.
- [2025-04-05] #green Llama 4 | Scout (109B) and Maverick (400B). 10M token context for Scout. Native multimodal.
- [2025-05-22] Claude 4 Opus | Most powerful Anthropic model. Parallel tool use, long autonomous tasks.
- [2025-07-11] #green Kimi K2 | Massive 1T MoE model with open weights. Highly competitive with frontier models. Major Chinese AI milestone.
- [2025-08-05] #green GPT-OSS | OpenAI first open-weight models since GPT-2. 20B and 120B variants. Historic open-source move.
- [2025-08-07] GPT-5 | Next-generation flagship. Major intelligence leap across coding, math, writing, and reasoning.
- [2025-11-18] Gemini 3 Pro | 50%+ improvement over 2.5 Pro. Most powerful Google model. Replaces 2.5 series.
- [2025-11-24] Claude Opus 4.5 | Anthropic's most capable model. 20% accuracy gain. Infinite Chats feature. Excel and financial modeling breakthrough.
- [2025-12-11] GPT-5.2 | Most advanced frontier model for professional work and long-running agents. Family of three models: Pro, Thinking, and base.

`
</script>

<ChronosTimeline :source="timelineSource" />

---
layout: center
class: text-center
hideInToc: true
---

# From Words to Intelligence

<div class="text-xl mt-4 font-mono text-gray-400">
Word2Vec &rarr; ELMo &rarr; GPT &rarr; BERT &rarr; GPT-3 &rarr; ChatGPT &rarr; GPT-4 &rarr; o3 &rarr; ?
</div>

<br>

> *"The hottest new programming language is English."*
> — Andrej Karpathy, 2023

<br>

> *"Every time someone uses LLMs to solve a problem that previously required a human, that's a sign of what's coming."*
> — Andrew Ng

<!--
Set the stage: we are going to trace the full path from simple word vectors to modern LLMs.
The core transformation: NLP moved from feature engineering and task-specific models to
one paradigm: pretrain a huge model on vast text, then adapt it to any task.
-->

---
zoom: 0.84
---

# Where We've Been

<div class="grid grid-cols-[4fr_2fr] gap-8">
<div>

**Previous lectures covered:**
- Recurrent Neural Networks — sequence modeling
- Attention Mechanism — selectively focus on context
- Transformer Architecture — "Attention Is All You Need"

<br>

**The key question today:**
> How do we turn a Transformer into a **general-purpose** language model that understands AND generates natural language?

<br>

**Today's answers:**
1. Pretrain on massive unlabeled text
2. Use bidirectional (BERT) or autoregressive (GPT) objectives
3. Fine-tune or prompt for downstream tasks
4. Scale up to billions of parameters

</div>
<div>

<br>
<center>
  <figure>
    <img src="/NIPS-2017-attention-is-all-you-need-Paper.svg" style="width: 285px !important;">
      <figcaption style="color:#b3b3b3ff; font-size: 11px; position: absolute"><br>The Transformer (Vaswani et al., 2017)
    </figcaption>
  </figure>
</center>

</div>
</div>

---
zoom: 0.88
---

# Today's Agenda

<div class="grid grid-cols-2 gap-8">
<div>

**Building Blocks:**
1. The representation problem
2. BERT: bidirectional pretraining
3. The GPT family: autoregressive LMs
4. Scaling laws & emergent abilities

</div>
<div>

**Modern LLMs:**<br>
5. Alignment & RLHF<br>
6. Efficient fine-tuning (LoRA, MoE)<br>
7. Open-source revolution<br>
8. Prompting, RAG & agents<br>
9. Challenges & the road ahead<br>

</div>
</div>

<br>

<center>
  <figure>
    <img src="/nlp-map-pretrain.svg" style="width: 500px !important;">
      <figcaption style="color:#b3b3b3ff; font-size: 11px; position: absolute"><br>Image source:
      <a href="https://d2l.ai/chapter_natural-language-processing-pretraining/index.html">d2l.ai fig. 15.1</a>
    </figcaption>
  </figure>
</center>