---
layout: center
class: text-center
hideInToc: true
---

<br>

# Part 7

# LLMs in Practice
# *Prompting, RAG, and Agents*

---
zoom: 0.7
---

# How to Evaluate LLMs

<div class="grid grid-cols-[3fr_2fr] gap-8">
<div>

**Perplexity** — intrinsic evaluation for language models

$$\text{Perplexity} = e^{H(P,Q)} = e^{-\frac{1}{N}\sum_{i=1}^N \log q(w_i)}$$

Lower = better (the model is less "surprised" by the test text)

<br>

**Standard benchmarks:**

| Benchmark | What it tests |
|---|---|
| MMLU | 57-subject knowledge test |
| HumanEval | Python code generation |
| MATH | Competition math problems |
| GSM8K | Grade school math reasoning |
| MT-Bench | Multi-turn dialogue quality |
| HELM | Holistic language model eval |

</div>
<div>

<br>

**Evaluation challenges:**

- Benchmarks **saturate quickly** (models trained on their distribution)
- Hard to measure "real" capabilities
- **Data contamination**: test sets leak into training data
- Need **dynamic benchmarks** (e.g., LiveBench updated monthly)

<br>

**Human evaluation remains gold standard:**
- Expensive and slow
- Subjective and culturally biased
- Hard to scale

<br>

**Chatbot Arena** (LMSYS):  
Humans compare two models blindly → ELO ratings

</div>
</div>

---
zoom: 0.83
---

# In-Context Learning & Prompt Engineering

<div class="grid grid-cols-[3fr_2fr] gap-8">
<div>

**Zero-shot prompting:**
```
Classify this review sentiment (positive/negative):
Review: "The food was terrible and cold."
Sentiment:
```

**Few-shot prompting:**
```
"Amazing view, loved it!" → Positive
"Never coming back." → Negative
"Decent but nothing special." → Neutral
"The food was terrible and cold." →
```

<br>

**Andrew Ng's prompt engineering tips:**
1. Be **specific** — clearly describe the task and output format
2. Provide **examples** when format matters
3. Ask for **step-by-step reasoning** on complex tasks
4. Specify the **persona** ("You are an expert in...")
5. **Iterate** — treat prompts like code, test and refine

</div>
<div>

<br>

**System prompt example:**
```
System:
"You are a helpful assistant for a medical clinic. Answer 
in simple, non-technical language. Always recommend 
consulting a doctor for medical decisions. If unsure,
say so explicitly."
```

<br>

**Role prompting:**
```
"Act as a senior software engineer reviewing this 
Python function for bugs, security issues, and 
performance problems:"
```

</div>
</div>

---
zoom: 0.87
---

# Chain-of-Thought Prompting

<br>

<center>
  <figure>
    <img src="/Chain_of_Thought_1.svg" style="width: 720px !important;">
      <figcaption style="color:#b3b3b3ff; font-size: 11px; position: absolute"><br>Image source:
      <a href="https://arxiv.org/pdf/2201.11903">arXiv:2201.11903 — "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models"</a>
    </figcaption>
  </figure>
</center>

<br>

**Just adding "Let's think step by step."** dramatically improves complex reasoning — no fine-tuning required!

**Works best:** math word problems, multi-step logic, code debugging, multi-hop QA

<!--
Show the example from the paper. The key insight is that the model generates intermediate reasoning steps
that guide it to the right answer. This is one of the most surprising and useful prompting techniques.
-->

---
zoom: 0.89
---

<br>

# Chain-of-Thought: When It Fails

<div class="grid grid-cols-3 gap-6">
<div class="border rounded-lg p-4">

### Error Propagation
```
Q: Calculate (2+3) × 5

A: Let me think step by step.
   2+3 = 6  ← wrong!
   6×5 = 30
   Answer: 30  ← wrong
```

One mistake cascades to the final answer

</div>
<div class="border rounded-lg p-4">

### Search Width Limits
```
Q: Can 1,2,3,4 reach 24?

A: 1+2=3, 3×3=9, 9+4=13
   13≠24, so no.

Correct: (1+3)×(2+4)=24  ✅
```

Greedy left-to-right misses the solution

</div>
<div class="border rounded-lg p-4">

### Doesn't Always Help
- Fails on tasks requiring **world knowledge** retrieval
- Fails on **creative writing** (not step-by-step)
- May hallucinate reasoning steps confidently

**Solution: use code execution or external tools**

</div>
</div>

<br>

**Advanced variants:** Tree of Thoughts (ToT), ReAct, Self-Consistency (sample N chains, take majority vote)

---
zoom: 0.83
---

# Retrieval-Augmented Generation (RAG)

<div class="grid grid-cols-[3fr_3fr] gap-8">
<div>

**Problem:** LLMs have knowledge cutoffs + can hallucinate facts

**Solution:** Retrieve relevant documents at inference time and give them to the model

**RAG pipeline:**

```
1. User asks: "What are our Q3 2024 sales figures?"

2. Embed query → search vector database
   → finds: Q3 2024 earnings report (chunk 3)

3. Build augmented prompt:
   [Context: "Q3 2024 revenue was $4.2B, up 12%..."]
   Question: What are our Q3 2024 sales figures?

4. LLM generates answer GROUNDED in retrieved text

5. Response cites sources → auditable, trustworthy
```

</div>
<div>

**Why RAG?**
- ✅ Up-to-date information
- ✅ Reduces hallucination
- ✅ Cites verifiable sources
- ✅ Cheaper than fine-tuning
- ✅ No knowledge cutoff
- ✅ Private/proprietary data

**RAG stack:**
- **Embeddings**: text-embedding-3-large, E5
- **Vector DB**: Pinecone, Chroma, Weaviate
- **Reranker**: cross-encoder for precision
- **LLM**: any model as generator

**Used in:** Perplexity AI, Bing Copilot, NotebookLM, most enterprise LLM applications

</div>
</div>

---
zoom: 0.83
---

# LLM Agents

<div class="grid grid-cols-[3fr_2fr] gap-8">
<div>

**Agents** = LLMs that can use tools and take actions, not just generate text

**The ReAct pattern** ([Yao et al., 2022](https://arxiv.org/abs/2210.03629) — **Re**ason + **Act**):

```
User: "What is the capital of the country
       that invented the printing press?"

Agent THINKS: "I need to find who invented
               the printing press first."

Agent ACTS:   [search("printing press inventor")]

Agent SEES:   "Johannes Gutenberg, Germany, ~1440"

Agent THINKS: "Now I need Germany's capital."

Agent ACTS:   [search("capital of Germany")]

Agent SEES:   "Berlin"

Agent RESPONDS: "The answer is Berlin."
```

</div>
<div>

**Common tools for agents:**
- 🔍 Web search
- 🐍 Code interpreter (Python executor)
- 📁 File system / databases
- 📧 Email / calendar APIs
- 🖥️ Computer use (click, type, screenshot)

<br>

**Multi-agent systems:**
```
Orchestrator LLM
  ├── Research Agent
  │     └── web_search()
  ├── Analyst Agent
  │     └── python_exec()
  └── Writer Agent
        └── draft_report()
```

Frameworks: [**LangChain**](https://github.com/langchain-ai/langchain), [**AutoGen**](https://arxiv.org/abs/2308.08155), [**CrewAI**](https://github.com/crewaiinc/crewai), [**smolagents**](https://github.com/huggingface/smolagents)

</div>
</div>

---
zoom: 0.83
---

# MCP: Model Context Protocol

<div class="grid grid-cols-[3fr_2fr] gap-8">
<div>

**Problem:** Every tool integration is a custom one-off — no standard way for LLMs to connect to data and services

[**MCP**](https://en.wikipedia.org/wiki/Model_Context_Protocol) (Anthropic, Nov 2024) = open standard for connecting LLMs to external context

```
     Without MCP:              With MCP:
┌────────────────────┐     ┌──────────────┐
│ ChatGPT plugin API │     │              │
│ LangChain tool     │     │  Any LLM     │
│ AutoGen connector  │     │  (Claude,    │
│ custom glue code   │     │  GPT, Llama) │
│        ...         │     │              │
└────────────────────┘     └──────┬───────┘
       fragmented                 │ MCP (standard)
                           ┌──────┴───────┐
                           │  MCP Server  │
                           │  (any tool)  │
                           └──────────────┘
```

**Analogy:** MCP is to LLM tools what USB is to peripherals — one universal interface

</div>
<div>

<br>

**MCP architecture:**

```
 Host Application
 (Claude Desktop,
  Cursor, VS Code)
       │
  MCP Client
       │  JSON-RPC over
       │  stdio / HTTP
  MCP Server
       │
   ┌───┴────────┐
   │ Resources  │  ← files, databases
   │ Tools      │  ← functions to call
   │ Prompts    │  ← reusable templates
   └────────────┘
```

**Already adopted by:** Cursor, VS Code Copilot, Claude Desktop, Zed, Windsurf, many more

**Open source:** [github.com/modelcontextprotocol](https://github.com/modelcontextprotocol)

</div>
</div>

---
zoom: 0.85
---

# MCP in Action

<div class="grid grid-cols-[3fr_2fr] gap-8">
<div>

**Example: Coding assistant with MCP**

```python
# MCP Server exposing tools to any LLM
from mcp.server import Server
from mcp.types import Tool

server = Server("filesystem-server")

@server.list_tools()
async def list_tools():
    return [
        Tool(name="read_file",
             description="Read file contents"),
        Tool(name="write_file",
             description="Write content to a file"),
        Tool(name="run_tests",
             description="Run project test suite"),
    ]

@server.call_tool()
async def call_tool(name, arguments):
    if name == "read_file":
        return open(arguments["path"]).read()
    # ...
```

The LLM can now **read, write files and run tests** — all via the MCP protocol, regardless of which LLM is used.

</div>
<div>

<br>

**Official MCP servers (pre-built):**

| Server | What it exposes |
|---|---|
| Filesystem | Read/write local files |
| GitHub | Repos, PRs, issues |
| PostgreSQL | Query databases |
| Puppeteer | Browser automation |
| Slack | Messages, channels |
| Google Maps | Location, directions |
| Memory | Persistent KV store |

<br>

**The vision:** A marketplace of MCP servers — plug any capability into any LLM-based app

<br>

**Karpathy:** *"MCP is quietly becoming the USB-C of AI tools."*

</div>
</div>

---
zoom: 0.75
---

# LLM Skills (Tool Use at Scale)

<style scoped>
table {
  font-size: 15px;
}
</style>

<div class="grid grid-cols-[2fr_2fr] gap-8">
<div>

**Skill** = a named, reusable tool the LLM can call to extend its abilities

**How tool/function calling works:**

```json
// Developer registers a skill:
{
  "name": "get_weather",
  "description": "Get current weather for a city",
  "parameters": {
    "city": {"type": "string"},
    "units": {"type": "string",
              "enum": ["celsius", "fahrenheit"]}
  }
}

// LLM sees user message + available skills
// User: "What's the weather in Paris?"
// LLM decides to call:
{"tool": "get_weather",
 "args": {"city": "Paris", "units": "celsius"}}

// App executes, returns result to LLM
// LLM: "It's 18°C and partly cloudy in Paris."
```

</div>
<div>

**Skill categories:**

| Category | Examples |
|---|---|
| **Knowledge** | web search, RAG, Wikipedia |
| **Computation** | Python exec, calculator, SQL |
| **Action** | email, calendar, file ops |
| **Perception** | image recognition, OCR |
| **Memory** | read/write persistent store |
| **Multi-modal** | image gen, speech synth |

<br>

**Best practices:**
- Write clear, precise descriptions — the LLM reads them!
- Validate inputs and handle errors gracefully
- Keep tools **focused** (single responsibility)
- Log all tool calls for debugging & auditing

</div>
</div>

---

# Agents + MCP + Skills: The Full Picture

<center>
  <figure>
    <img src="/Agents_MCP_Skills.drawio.png" style="width: 940px !important;">
  </figure>
</center>

<br>

#### **The stack:** LLM brain + ReAct reasoning loop + MCP for standardized tool access + skills library

<br>

#### **Real examples:** GitHub Copilot Workspace, Devin (SWE-agent), Claude Computer Use, OpenAI Operator