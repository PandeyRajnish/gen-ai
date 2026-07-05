# Intro to Gen AI

A step-by-step guide to understanding how Large Language Models (LLMs) work — from your first prompt to the math behind the response.

---

## Table of Contents

1. [What is an LLM?](#step-1-what-is-an-llm)
2. [What Happens When You Send a Message?](#step-2-what-happens-when-you-send-a-message)
3. [Why Computers Don't Understand Human Language](#step-3-why-computers-dont-understand-human-language)
4. [Tokenization](#step-4-tokenization)
5. [Transformers](#step-5-transformers)
6. [Foundation Deep Dive](#step-6-foundation-deep-dive)
7. [Visual Diagrams](#step-7-visual-diagrams)
8. [Quick Glossary](#quick-glossary)
9. [Try It Yourself](#try-it-yourself)
10. [Project Setup (Step by Step)](#project-setup-step-by-step)

---

## The Big Picture (Start Here)

Before diving in, here is the full journey in one view:

```mermaid
flowchart TB
    subgraph Input
        U[👤 User types a prompt]
        S[System instructions]
        H[Chat history]
    end

    U --> T[① Tokenization — text → numbers]
    S --> T
    H --> T

    T --> E[② Embeddings — numbers → meaning vectors]
    E --> TR[③ Transformer — attention + layers]
    TR --> LOG[④ Predict next token]
    LOG --> SAM{⑤ Sample token<br/>temperature / top-p}
    SAM --> OUT[Append token]
    OUT --> CHECK{Done?}
    CHECK -->|No| TR
    CHECK -->|Yes| DEC[⑥ Decode tokens → readable text]
    DEC --> R[Response back to user]
```

**In plain English:** You type text → it becomes numbers → a neural network processes those numbers → it picks words one at a time → you read the result.

---

## Step 1: What is an LLM?

### What LLM stands for

**LLM = Large Language Model**

- **Large** — billions of parameters (learned numbers inside the network)
- **Language** — trained on text (books, websites, code, conversations)
- **Model** — a mathematical system that predicts the next piece of text

> An LLM does not "know" facts like a search engine. It learned **patterns of language** from massive amounts of text.

### What problems LLMs solve

| Problem | How LLMs help |
|---------|---------------|
| Understanding natural language | Read and interpret questions, instructions, context |
| Generating human-like text | Write emails, essays, code, summaries |
| Translation & rewriting | Convert between languages or tones |
| Reasoning over text | Explain concepts, debug code, analyze documents |
| Following instructions | Act as chatbots, assistants, and agents |

### Popular examples

| Model | Provider |
|-------|----------|
| GPT-4 / GPT-4o | OpenAI |
| Claude | Anthropic |
| Gemini | Google |
| Llama | Meta |
| Mistral | Mistral AI |

### Common applications in daily life

- **Chat assistants** — ChatGPT, Claude, Copilot
- **Writing help** — emails, reports, social posts
- **Coding** — autocomplete, debugging, explaining code
- **Search & research** — summarizing articles, answering questions
- **Customer support** — automated chatbots on websites
- **Translation** — real-time language conversion

---

## Step 2: What Happens When You Send a Message?

When you type into ChatGPT (or any LLM chat), four things happen behind the scenes.

### 2.1 You type a prompt

You write plain text — a question, command, or conversation.

```
You: "Explain photosynthesis in simple terms."
```

This is human language. The model has never seen your exact words during training. It will **generate** a new answer based on patterns it learned.

### 2.2 Processing your message

| Sub-step | What happens |
|----------|--------------|
| **Tokenize** | Text is split into tokens and converted to integer IDs |
| **Embed** | Each token becomes a vector (a list of numbers representing meaning) |
| **Transform** | The Transformer runs attention and math across all tokens |
| **Score** | The model outputs probabilities for every possible next token |

### 2.3 Generating a response

The model does **not** write the full answer at once. It works one token at a time:

```
Step 1: "Photosynthesis"     ← pick token
Step 2: " is"                ← append, predict again
Step 3: " the"               ← append, predict again
Step 4: " process"           ← ...
...until a stop condition
```

Each new token depends on **everything before it** — your prompt plus everything generated so far.

### 2.4 Why responses are NOT copied from the internet

This is a common misconception. Here is why:

| Myth | Reality |
|------|---------|
| "It searches Google" | No. It generates text from internal weights |
| "It copies training data" | It learned patterns, not stored pages |
| "Same question = same answer" | Higher temperature → different answers each time |
| "It always tells the truth" | It predicts **plausible** text, not verified facts |

**Think of it like autocomplete on steroids** — extremely sophisticated prediction, not a lookup table.

```mermaid
flowchart LR
    A[👤 User] --> B[Prompt / Message]
    B --> C[🤖 LLM]
    C --> D[Generated Response]
    D --> A
```

---

## Step 3: Why Computers Don't Understand Human Language

### Text vs numbers

Computers only understand **numbers**. They add, multiply, and compare digits — nothing else.

To a CPU, the word `"hello"` is just a string of characters. It has no built-in meaning.

### Why everything must be converted to numbers

Neural networks are giant stacks of **matrix math**:

```
Input numbers → multiply → add → activate → repeat → output numbers
```

Language must become numbers before a network can process it. That conversion happens in two stages:

1. **Tokenization** — text → token IDs (integers)
2. **Embeddings** — token IDs → dense vectors (lists of floats)

### Introduction to tokens

A **token** is the smallest unit of text an LLM reads and writes.

- Sometimes a full word: `"hello"`
- Sometimes a fragment: `"Chat"` + `"GPT"`
- Sometimes punctuation: `","` or `"!"`

Each token maps to a unique integer ID in the model's vocabulary (~50k–100k tokens).

---

## Step 4: Tokenization

### What tokens are

Tokens are the **Lego bricks** of LLM text processing. The model never sees raw letters — only token IDs.

### Why tokenization is needed

| Reason | Explanation |
|--------|-------------|
| Fixed vocabulary | Model only knows ~100k tokens, not every word ever |
| Handle unknown words | Split rare words into known sub-pieces |
| Consistent input size | Every input becomes a sequence of integers |
| Efficiency | Sub-word tokens compress text better than character-level |

### Words vs tokens — examples

| Text | Tokens (GPT-style) | Token count |
|------|---------------------|-------------|
| `Hello, world!` | `Hello` `,` ` world` `!` | 4 |
| `ChatGPT` | `Chat` `G` `PT` | 3 |
| `tokenization` | `token` `ization` | 2 |
| `I am learning AI` | `I` ` am` ` learning` ` AI` | 4 |

**Rule of thumb:** ~4 characters ≈ 1 token in English (rough average).

### The tokenization pipeline

```mermaid
flowchart LR
    A["Text: 'What is AI?'"] --> B[Tokenizer]
    B --> C["Token IDs: [2061, 318, 9552, 30]"]
    C --> D[Embedding Layer]
    D --> E[Vectors ready for Transformer]
    E --> F[... processing ...]
    F --> G[Detokenize]
    G --> H["Response: 'AI is...'"]
```

---

## Step 5: Transformers

### What a Transformer is

A **Transformer** is a neural network architecture introduced in 2017 (*"Attention Is All You Need"*). Its core idea: **self-attention** — every token can look at every other token to understand context.

### Why it changed AI

| Before Transformers | After Transformers |
|---------------------|-------------------|
| RNNs processed text one word at a time | All tokens processed in parallel |
| Slow training, weak long-range memory | Fast training, strong context linking |
| Hard to scale | Scales to billions of parameters |

This breakthrough enabled GPT, Claude, Gemini, Llama, and virtually every modern LLM.

### How it helps understand language

**Example:** *"The cat sat on the mat because it was tired."*

The word **"it"** — attention links it to **"cat"**, not "mat."

The Transformer does this automatically for every token, across every layer:

```
Layer 1  → basic grammar and word relationships
Layer 2  → phrase-level meaning
Layer N  → complex reasoning and task understanding
```

### Why almost every modern LLM uses Transformers

- Best known architecture for language at scale
- Parallelizable (trains fast on GPUs)
- Attention captures long-range dependencies
- Proven results from GPT-2 → GPT-4 and beyond

---

## Step 6: Foundation Deep Dive

These are the core concepts inside every Transformer-based LLM.

### 6.1 How Transformers process text internally

```
Input text
  ↓
Token IDs          (integers)
  ↓
Embedding vectors  (each token → list of ~4096 numbers)
  ↓
[Self-Attention + Feed-Forward Network] × N layers
  ↓
Output logits      (score for every possible next token)
  ↓
Sample one token   (using temperature / top-p)
  ↓
Repeat until done
  ↓
Decode back to text
```

Each layer **refines** the representation. Early layers handle syntax; deeper layers handle meaning and reasoning.

### 6.2 Attention mechanism — why it matters

**Question each token asks:** *"How relevant is every other token to me right now?"*

```
         The   cat   sat   on   the   mat
The       ✓     ✓     ·     ·     ·     ·
cat       ✓     ✓     ✓     ·     ·     ·
sat       ·     ✓     ✓     ✓     ·     ·
...
it        ·     ★     ·     ·     ·     ·    ← strong link to "cat"
```

Three vectors per token drive attention:
- **Query (Q)** — "What am I looking for?"
- **Key (K)** — "What do I contain?"
- **Value (V)** — "What information do I pass along?"

Attention weight = how much token A should listen to token B.

**Why it matters:** Language meaning lives in **context**. Attention is how the model resolves pronouns, connects questions to answers, and tracks topics across long text.

### 6.3 Embeddings and vector space intuition

An **embedding** converts a token ID into a high-dimensional vector (e.g., 4096 floats).

**Intuition — meaning as geometry:**

```
        happy ●
              |\
              | \  similar direction
              |  \
        joyful ●  ● excited

        car ●          (far away from happy)
```

- Similar meanings → vectors point in similar directions
- `"king" − "man" + "woman" ≈ "queen"` (classic word2vec; LLMs learn richer versions)
- The model does not store dictionary definitions — it stores **positions in meaning-space**

### 6.4 Context windows — and what happens when you exceed them

The **context window** is the maximum number of tokens the model can see at once (your prompt + its response + history).

| Era | Typical window | Rough word equivalent |
|-----|----------------|----------------------|
| Early GPT-3 | 4,096 tokens | ~3,000 words |
| GPT-4 | 128,000 tokens | ~96,000 words |
| Modern models | 200k–1M+ tokens | Entire books |

```mermaid
block-beta
    columns 1
    block:window["✅ Inside context window"]
        A["System prompt"]
        B["Earlier messages"]
        C["Your current message"]
        D["Response so far"]
    end
    E["❌ Beyond window — truncated / forgotten"]
    window --> E
```

**When you exceed the window:**
- Oldest tokens get **dropped** (the model forgets them)
- Long conversations lose early instructions
- The model may contradict itself or "drift" off-topic

**Tip:** For long tasks, restate key instructions or summarize earlier context.

### 6.5 Temperature, top-p — how randomness is controlled

After processing, the model outputs a **probability score for every possible next token**. Sampling decides which one to pick.

#### Temperature

Controls how "spread out" the probabilities are before picking:

| Temperature | Behavior | Best for |
|-------------|----------|----------|
| **Low (0–0.3)** | Always picks the most likely token | Code, facts, JSON, math |
| **Medium (0.5–0.7)** | Balanced | General chat |
| **High (0.8–1.2+)** | Surprising, varied, creative | Brainstorming, stories, poetry |

#### Top-p (nucleus sampling)

Instead of considering all 100k tokens, only sample from the **smallest set** whose combined probability ≥ p (e.g., 0.9).

This cuts off unlikely junk tokens while still allowing variety.

#### Side-by-side comparison

**Prompt:** *"The capital of France is"*

| Low temperature (0.2) | High temperature (1.0) |
|-------------------------|------------------------|
| "The capital of France is Paris." | "The capital of France is Paris — a vibrant city known for its art, cuisine, and the Eiffel Tower rising above the Seine." |
| Deterministic, precise | Creative, varied, sometimes wanders |
| Same input → same output | Same input → different output each time |

---

## Step 7: Visual Diagrams

### Complete workflow (all steps together)

```mermaid
flowchart TB
    subgraph Input
        U[User prompt]
        S[System instructions]
        H[Chat history]
    end

    U --> T[Tokenization]
    S --> T
    H --> T

    T --> E[Embeddings]
    E --> TR[Transformer blocks + Attention]
    TR --> LOG[Logits — score every next token]
    LOG --> SAM{Sampling<br/>temperature / top-p}
    SAM --> OUT[Pick next token]
    OUT --> CHECK{Sequence complete?}
    CHECK -->|No — loop| TR
    CHECK -->|Yes| DEC[Decode tokens → text]
    DEC --> R[Final response to user]
```

### Simple three-step view

```mermaid
flowchart LR
    A[Text] --> B[Tokens] --> C[Transformer] --> D[Response]
```

### Context window (what the model "sees")

```
┌─────────────────── Context Window (e.g. 128k tokens) ───────────────────┐
│  [System prompt] [Msg 1] [Reply 1] [Msg 2] [Reply 2] [Your new message]  │
└──────────────────────────────────────────────────────────────────────────┘
  ↑ forgotten if window fills up                                          ↑
```

---

## Quick Glossary

| Term | One-line definition |
|------|---------------------|
| **LLM** | Large Language Model — predicts next text from context |
| **Token** | Smallest text unit the model processes |
| **Tokenization** | Converting text into a sequence of token IDs |
| **Embedding** | Numeric vector representing a token's meaning |
| **Transformer** | Neural network architecture built on self-attention |
| **Attention** | Mechanism for each token to weigh every other token |
| **Context window** | Maximum tokens the model can process at once |
| **Temperature** | Controls randomness in token selection (low = focused) |
| **Top-p** | Limits sampling to the most probable subset of tokens |
| **Logits** | Raw scores the model assigns to each possible next token |
| **Parameters** | Learned weights inside the model (billions in large LLMs) |

---

## Try It Yourself

This repo includes a hands-on tokenization example.

### Setup

```bash
npm install
```

### Run the tokenizer

```bash
node token.js
```

This encodes `"Hello, world!"` using the GPT-2 tokenizer and prints:
1. The token IDs (integers)
2. The decoded text (should match the original)

### Experiments to try

- Change the string in `token.js` and count how many tokens it produces
- Compare short words vs long words vs punctuation
- Try `"ChatGPT"`, `"tokenization"`, or a full sentence
- Notice how common words = 1 token, rare words = multiple tokens

---

## Project Setup (Step by Step)

This section documents how this project was set up from scratch — repo structure, dependencies, environment variables, and your first OpenAI API call.

### Step 1: Organize code in a monorepo on GitHub

All Gen AI learning projects live in **one GitHub repo** (`gen-ai`), with each topic in its own folder:

```text
gen-ai/                    ← single git repo (root)
├── README.md
├── .gitignore
└── intro-to-genai/        ← this project
    ├── README.md
    ├── package.json
    ├── token.js
    ├── hello.js
    ├── .env               ← your API key (never commit)
    └── .env.example       ← template for others
```

**Rules:**
- Run `git` commands only from the `gen-ai` root — not inside project folders
- Do **not** run `git init` inside `intro-to-genai` or other project folders
- To add a new project later: create a folder → write code → `git add` → `commit` → `push` from the root

---

### Step 2: Install Node.js dependencies

Open a terminal inside this folder and install all libraries listed in `package.json`:

```bash
cd intro-to-genai
npm install
```

This installs:
| Package | Purpose |
|---------|---------|
| `tiktoken` | Tokenize text into token IDs (used in `token.js`) |
| `openai` | Official OpenAI SDK for chat completions (used in `hello.js`) |
| `dotenv` | Load environment variables from `.env` file |

> `node_modules/` is gitignored — you must run `npm install` after cloning the repo on a new machine.

---

### Step 3: Run the tokenization example

`token.js` shows how text becomes numbers before an LLM processes it:

```bash
node token.js
```

**What it does:**
1. Loads the GPT-2 tokenizer via `tiktoken`
2. Encodes `"Hello, world!"` into token IDs (integers)
3. Decodes those IDs back to text

**Expected output:** an array of token IDs, then `Hello, world!`

---

### Step 4: Install the OpenAI SDK (if adding from scratch)

If you were setting this up yourself on a new project:

```bash
npm install openai
```

This updates `package.json` and `package-lock.json`. Commit those two files — not `node_modules/`.

---

### Step 5: Store your API key in `.env`

Never hardcode API keys in source code. Use a `.env` file instead.

**1. Copy the example file:**

```bash
copy .env.example .env        # Windows
# cp .env.example .env        # Mac/Linux
```

**2. Open `.env` and add your real key:**

```env
OPENAI_API_KEY=sk-your-actual-key-here
```

**3. Keep `.env` private:**
- `.env` is listed in `.gitignore` — it will **not** be pushed to GitHub
- `.env.example` (with a placeholder) **can** be committed so others know which variables are needed

Get an API key from: [platform.openai.com/api-keys](https://platform.openai.com/api-keys)

---

### Step 6: Call the OpenAI API (`hello.js`)

`hello.js` sends your first prompt to GPT-4 using the key from `.env`:

```bash
node hello.js
```

**How it works:**

```javascript
import 'dotenv/config';          // loads .env automatically
import { OpenAI } from 'openai';

const client = new OpenAI({
  apiKey: process.env.OPENAI_API_KEY,   // reads from .env
});

client.chat.completions.create({
  model: 'gpt-4',
  messages: [{ role: 'user', content: 'Hello, how are you?' }],
});
```

**Expected output:** a natural-language reply from GPT-4 printed to the terminal.

---

### Step 7: Commit and push changes to GitHub

Always commit from the **repo root** (`gen-ai/`), not from inside this folder:

```bash
cd ..                          # go to gen-ai root
git status                     # see what changed
git add intro-to-genai         # stage this project's files
git commit -m "Add hello.js with OpenAI API and dotenv setup"
git push
```

**What to commit:**
| File | Commit? |
|------|---------|
| `hello.js`, `token.js` | ✅ Yes |
| `package.json`, `package-lock.json` | ✅ Yes |
| `.env.example` | ✅ Yes |
| `.env` | ❌ Never — contains your secret key |
| `node_modules/` | ❌ Never — reinstall with `npm install` |

---

### Step 8: Add more libraries later

To install any new npm package for this project:

```bash
cd intro-to-genai
npm install <package-name>
```

Then commit the updated `package.json` and `package-lock.json` from the repo root.

**Example — add a dev tool:**

```bash
npm install --save-dev nodemon
```

---

### Quick reference — all commands in order

```bash
# 1. Clone and enter project
git clone git@github.com:PandeyRajnish/gen-ai.git
cd gen-ai/intro-to-genai

# 2. Install dependencies
npm install

# 3. Set up environment
copy .env.example .env
# → paste your OPENAI_API_KEY into .env

# 4. Run examples
node token.js      # tokenization demo
node hello.js      # OpenAI chat demo

# 5. Save work to GitHub (from gen-ai root)
cd ..
git add intro-to-genai
git commit -m "Your message here"
git push
```

---

## Learning Path Summary

Follow these steps in order for the clearest understanding:

| Step | Topic | Key takeaway |
|------|-------|--------------|
| 1 | What is an LLM? | A pattern-learning text prediction machine |
| 2 | Sending a message | Tokenize → embed → transform → generate one token at a time |
| 3 | Text vs numbers | Computers need numbers; tokens are the bridge |
| 4 | Tokenization | Text becomes integer IDs; words ≠ tokens |
| 5 | Transformers | Attention-based architecture powering all modern LLMs |
| 6 | Deep dive | Embeddings, context limits, temperature control |
| 7 | Diagrams | Visual map of the full pipeline |

**You now understand the journey from `"Hello"` to a generated response.** 🎯
