---
layout: center
class: text-center
hideInToc: true
---

# Summary

---
zoom: 0.66
---

# What We Covered Today

<div class="grid grid-cols-3 gap-6">
<div class="border rounded-lg p-4">

### **The representation journey:**
- Word2Vec/GloVe: powerful analogies, but context-free
- ELMo: bidirectional LSTM context
- The pretrain-finetune paradigm

</div>
<div class="border rounded-lg p-4">

### **BERT (Encoder):**
- MLM + NSP pretraining on Transformer encoder
- Bidirectional context → best for understanding tasks
- Fine-tune for any task: classification, QA, NER

</div>
<div class="border rounded-lg p-4">

### **GPT Family (Decoder):**
- Autoregressive next-token prediction
- Scales: 117M → 175B → 671B+
- Emergent abilities: few-shot, CoT, code generation
- In-context learning without weight updates

</div>
</div>

<br>

<div class="grid grid-cols-4 gap-6">
<div class="border rounded-lg p-4">

### **Scaling laws:**
- Loss improves predictably as power law
- Chinchilla: scale data AND parameters equally
- Emergent abilities appear at scale thresholds

</div>
<div class="border rounded-lg p-4">

### **Alignment:**
- RLHF:<br> SFT → Reward Model → PPO
- DPO: simpler, now the dominant approach
- Goal: helpful, harmless, honest

</div>

<div class="border rounded-lg p-4">

### **Efficient LLMs:**
- LoRA: fine-tune &lt;0.1% of parameters
- MoE: more capacity, same compute per token
- Open-source: LLaMA, Mistral, DeepSeek

</div>

<div class="border rounded-lg p-4">

### **In practice:**
- Prompt engineering (few-shot, CoT)
- RAG for grounded, up-to-date answers
- Agents for multi-step tasks

</div>
</div>



<br>

> *"LLMs have learned a compressed simulation of the world from text — and that's far more useful than anyone expected."*<br> — Andrej Karpathy