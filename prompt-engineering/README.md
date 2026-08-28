# Prompt Engineering

A practical guide to writing better prompts — from your first zero-shot instruction to multi-step agent loops with tools, constraints, and structured output.

---

## Table of Contents

1. [What is Prompt Engineering?](#what-is-prompt-engineering)
2. [Zero-shot Prompting](#1-zero-shot-prompting)
3. [Few-shot Prompting with Examples](#2-few-shot-prompting-with-examples)
4. [Role Prompting and Personas](#3-role-prompting-and-personas)
5. [Chain-of-Thought Prompting](#4-chain-of-thought-prompting)
6. [Self-consistency Technique](#5-self-consistency-technique)
7. [ReAct Prompting](#6-react-prompting)
8. [Negative Prompting and Setting Constraints](#7-negative-prompting-and-setting-constraints)
9. [Getting Reliable Structured Output (JSON)](#8-getting-reliable-structured-output-json)
10. [Prompt Chaining Across Multiple Calls](#9-prompt-chaining-across-multiple-calls)
11. [Common Prompt Mistakes and How to Fix Them](#10-common-prompt-mistakes-and-how-to-fix-them)
12. [Loop Engineering](#11-loop-engineering)
13. [Harness — The Agent Scaffold](#12-harness--the-agent-scaffold)
14. [Quick Glossary](#quick-glossary)
15. [Try It Yourself](#try-it-yourself)
16. [Project Setup](#project-setup)
17. [Learning Path Summary](#learning-path-summary)

---

## The Big Picture (Start Here)

Prompt engineering is the art of **communicating intent to an LLM** so it produces useful, reliable output. You are not programming the model — you are shaping the context it sees.

```mermaid
flowchart TB
    subgraph Techniques
        Z[Zero-shot — direct ask]
        F[Few-shot — show examples]
        R[Role — set persona]
        C[Chain-of-Thought — reason step by step]
        SC[Self-consistency — vote across runs]
        RA[ReAct — reason + act with tools]
    end

    subgraph Guardrails
        N[Negative prompts & constraints]
        J[Structured output — JSON]
        CH[Prompt chaining — multi-call pipelines]
    end

    subgraph Infrastructure
        L[Loop Engineering — iterative agent cycles]
        H[Harness — orchestration around the model]
    end

    Z --> F --> R --> C
    C --> SC
    C --> RA
    RA --> L
    L --> H
    N --> J
    J --> CH
```

**In plain English:** Start simple (zero-shot) → add examples and roles → teach the model to think aloud → add tools and loops → wrap it all in a harness that enforces constraints and structure.

---

## What is Prompt Engineering?

### Definition

**Prompt engineering** is the practice of designing inputs (prompts) to an LLM so it performs a task correctly, consistently, and efficiently.

A prompt can include:

| Component | Purpose | Example |
|-----------|---------|---------|
| **System message** | Sets global behavior, persona, rules | *"You are a senior Python tutor…"* |
| **User message** | The actual task or question | *"Explain recursion to a beginner"* |
| **Examples** | Demonstrate desired input/output format | *"Q: 2+2 → A: 4"* |
| **Constraints** | Boundaries on what the model must/must not do | *"Reply in under 50 words. No jargon."* |
| **Output format** | Shape of the response | *"Return valid JSON only"* |

### Why it matters

LLMs are powerful but **non-deterministic**. The same model can give brilliant or useless answers depending on how you ask. Good prompting:

- Reduces hallucinations and off-topic answers
- Makes outputs parseable (JSON, tables, code)
- Saves tokens and API cost
- Enables agents that use tools, loops, and multi-step workflows

### Prompt engineering vs fine-tuning

| Approach | When to use |
|----------|-------------|
| **Prompt engineering** | Fast iteration, no training data, works with any API model |
| **Fine-tuning** | You have thousands of labeled examples and need a specialized style or domain |
| **RAG** | The model needs access to your private documents or live data |

Most production systems combine all three. This guide focuses on **prompting**.

---

## 1. Zero-shot Prompting

### What it is

**Zero-shot** means you give the model a task **without any examples**. You rely entirely on the model's pre-trained knowledge and your instruction clarity.

```
You: "Classify this review as positive or negative: 'The food was cold but the service was great.'"
Model: "Mixed — positive on service, negative on food."
```

### When to use it

- Simple, well-defined tasks (summarize, translate, classify)
- Tasks the model has seen many times during training
- Quick prototyping before investing in few-shot examples

### Tips for strong zero-shot prompts

| Technique | Weak | Strong |
|-----------|------|--------|
| Be specific | *"Summarize this"* | *"Summarize in 3 bullet points for a busy executive"* |
| State the format | *"List the pros and cons"* | *"Return exactly 3 pros and 3 cons as a markdown table"* |
| Provide context | *"Fix this code"* | *"Fix this Python function so it handles empty input without crashing"* |

### Example from this repo

See `prompting/zero-shot.js` — a minimal API call with a direct question:

```bash
node prompting/zero-shot.js
```

```javascript
messages: [{
  role: 'user',
  content: 'tell me what is 2 + 2',
}]
```

No examples, no system prompt — just a direct ask. Works because arithmetic is trivial for the model.

---

## 2. Few-shot Prompting with Examples

### What it is

**Few-shot** prompting includes **one or more input/output examples** in the prompt. The model learns the pattern from your samples and applies it to the new input.

```
Example 1:
  Q: What is 5 + 4?
  A: 9 (Nine)

Example 2:
  Q: What is 10 + 10?
  A: 20 (Twenty)

Now answer:
  Q: What is 2 + 2?
  A: ???
```

The model infers: *"Answer with the number and the word in parentheses."*

### Why examples help

| Benefit | Explanation |
|---------|-------------|
| **Format control** | Model copies your structure (JSON keys, tone, length) |
| **Edge cases** | Show how to handle tricky inputs |
| **Domain vocabulary** | Teach jargon, abbreviations, or classification labels |
| **Reduced ambiguity** | Actions speak louder than instructions |

### How many examples?

| Count | Name | Typical use |
|-------|------|-------------|
| 0 | Zero-shot | Simple tasks |
| 1–3 | Few-shot | Format teaching, classification |
| 5–10+ | Many-shot | Complex patterns, rare domains |
| 100+ | In-context learning at scale | Approaches fine-tuning without training |

**Rule of thumb:** Start with 2–3 diverse examples. More is not always better — examples consume context window tokens.

### Best practices

1. **Make examples diverse** — cover normal cases and edge cases
2. **Keep format identical** — same labels, punctuation, and structure every time
3. **Put examples before the real question** — the model weights recent tokens heavily
4. **Order matters** — models can be biased toward the last example; shuffle in production if needed

### Example from this repo

See `prompting/few-shot.js`:

```bash
node prompting/few-shot.js
```

The prompt includes worked examples so the model formats `2 + 2` the same way as `5 + 4` and `10 + 10`.

---

## 3. Role Prompting and Personas

### What it is

**Role prompting** assigns the model a **persona, expertise level, or character** via the system message (or at the start of the user message). This steers tone, depth, vocabulary, and decision-making style.

```
System: You are a patient math tutor for 10-year-olds.
        Use simple words, one concept at a time, and encourage the student.

User: What is a fraction?
```

vs.

```
System: You are a university professor of abstract algebra.
        Be rigorous and use formal notation.

User: What is a fraction?
```

Same question — very different answers.

### Common persona dimensions

| Dimension | Options |
|-----------|---------|
| **Expertise** | Beginner-friendly tutor → senior staff engineer |
| **Tone** | Formal, casual, empathetic, direct |
| **Audience** | Child, executive, developer, customer |
| **Constraints** | "Never mention competitors", "Always cite sources" |
| **Behavior** | "Ask clarifying questions before answering" |

### System vs user role messages

```mermaid
flowchart LR
    S[System message<br/>persistent persona & rules]
    U[User message<br/>the actual task]
    A[Assistant message<br/>model response]
    S --> U --> A
```

- **System message** — best for persona, global rules, and output format
- **User message** — the specific task or question
- **Assistant message** — prior turns in a conversation (few-shot in chat form)

### Example from this repo

`prompting/cot-tool.js` defines a Senior Software Engineer persona:

```
Persona: You are a Senior Software Engineer.
Persona Traits:
- You always sound technical and use jargons.
- You never answer back on personal things
- All you know is how and what code is
```

Personas are powerful but can backfire — an overly narrow persona may refuse valid questions. Balance personality with helpfulness.

---

## 4. Chain-of-Thought Prompting

### What it is

**Chain-of-Thought (CoT)** asks the model to **show its reasoning step by step** before giving the final answer. This dramatically improves performance on math, logic, and multi-step problems.

```
Without CoT:
  Q: A store has 23 apples. They sell 8 and receive 15 more. How many now?
  A: 30  ← often wrong

With CoT:
  Q: Think step by step. A store has 23 apples...
  A: Start with 23. Sell 8 → 23 - 8 = 15. Receive 15 → 15 + 15 = 30.
     Final answer: 30  ← much more reliable
```

### Trigger phrases

Any of these nudge the model into step-by-step mode:

- *"Let's think step by step."*
- *"Break this problem down before answering."*
- *"Show your work."*
- *"Reason through this carefully, then give the final answer."*

### Zero-shot CoT vs few-shot CoT

| Type | How it works |
|------|--------------|
| **Zero-shot CoT** | Add *"think step by step"* — no examples needed |
| **Few-shot CoT** | Include 2–3 worked problems with visible reasoning chains |

### Structured CoT pipelines

For production agents, you can enforce a **named pipeline** of reasoning stages instead of free-form text.

Example pipeline from `prompting/chain-of-thought.js`:

```
INITIAL → THINK → ANALYSE → THINK → ANALYSE → OUTPUT
```

| Stage | Purpose |
|-------|---------|
| **INITIAL** | Understand what the user wants |
| **THINK** | Break down the problem, plan the approach |
| **ANALYSE** | Verify the current step is correct |
| **OUTPUT** | Deliver the final answer |

Each step returns structured JSON:

```json
{ "step": "THINK", "text": "I will apply BODMAS: first multiply 5 × 10 = 50" }
```

### When CoT helps most

- Math and word problems
- Multi-hop reasoning (*"If A then B, and B implies C…"*)
- Code debugging and architecture decisions
- Any task where intermediate errors compound

### Trade-off

CoT uses **more tokens** (reasoning + answer). For simple tasks like translation, skip it — zero-shot is faster and cheaper.

### Try it

```bash
node prompting/chain-of-thought.js
```

---

## 5. Self-consistency Technique

### What it is

**Self-consistency** improves reliability by running the **same prompt multiple times** (with temperature > 0), collecting several reasoning paths, and **picking the most common final answer**.

```mermaid
flowchart TB
    P[Same prompt] --> R1[Run 1 → answer: 42]
    P --> R2[Run 2 → answer: 42]
    P --> R3[Run 3 → answer: 38]
    P --> R4[Run 4 → answer: 42]
    P --> R5[Run 5 → answer: 42]
    R1 & R2 & R3 & R4 & R5 --> V[Majority vote]
    V --> F[Final answer: 42]
```

### Why it works

A single CoT chain can take a wrong turn early and never recover. Multiple independent chains explore different reasoning paths. The **majority answer** is statistically more likely to be correct — especially on math and logic.

### How to implement

```javascript
const answers = [];

for (let i = 0; i < 5; i++) {
  const result = await client.chat.completions.create({
    model: 'gpt-4o-mini',
    temperature: 0.7,          // allow variation between runs
    messages: [{ role: 'user', content: prompt }],
  });
  answers.push(extractFinalAnswer(result));
}

const finalAnswer = majorityVote(answers);
```

### When to use it

| Good fit | Poor fit |
|----------|----------|
| Math, logic, multiple-choice | Creative writing (you want variety, not consensus) |
| High-stakes factual answers | Latency-sensitive real-time chat |
| When a single wrong answer is costly | Simple lookups where one call suffices |

### Cost consideration

5 runs = 5× the API cost. Use self-consistency selectively — on the hardest questions or as a fallback when confidence is low.

---

## 6. ReAct Prompting

### What it is

**ReAct** = **Re**asoning + **Act**ing. The model alternates between:

1. **Thought** — reason about what to do next
2. **Action** — call a tool (search, calculator, API, database)
3. **Observation** — read the tool's result
4. Repeat until the task is done

```mermaid
flowchart LR
    T[Thought<br/>'I need weather data for Goa'] --> A[Action<br/>getWeatherData'Goa']
    A --> O[Observation<br/>'Sunny, 30°C']
    O --> T2[Thought<br/>'I have enough info']
    T2 --> OUT[Final Answer]
```

This pattern was introduced in the paper *"ReAct: Synergizing Reasoning and Acting in Language Models"* (Yao et al., 2022).

### ReAct vs plain CoT

| | Chain-of-Thought | ReAct |
|---|------------------|-------|
| Reasoning | Internal only | Internal + grounded in real data |
| Tools | No | Yes — search, code execution, APIs |
| Hallucination risk | Higher on facts | Lower — model checks real observations |
| Complexity | Simple to prompt | Needs tool definitions and a loop |

### Example from this repo

`prompting/cot-tool.js` implements a ReAct-style agent with tools:

| Tool | What it does |
|------|--------------|
| `getWeatherData(city)` | Fetches live weather from wttr.in |
| `executeCommandOnCli(cmd)` | Runs shell commands on your machine |

The pipeline adds a **TOOL_REQUEST** step:

```
INITIAL → THINK → ANALYSE → TOOL_REQUEST → TOOL_OUTPUT → THINK → OUTPUT
```

When the model emits `TOOL_REQUEST`, your code executes the tool and feeds the result back as `TOOL_OUTPUT`.

```bash
node prompting/cot-tool.js
```

### Key design rules for ReAct prompts

1. **List available tools** with name, parameters, and description
2. **Define the action format** — usually JSON with `functionName` and `input`
3. **Show a full worked example** including a tool call and observation
4. **Run in a loop** — keep calling the model until it reaches `OUTPUT`

---

## 7. Negative Prompting and Setting Constraints

### What it is

**Negative prompting** tells the model what **not** to do. **Constraints** are hard boundaries on format, length, content, and behavior.

Most failed prompts are not missing information — they are missing **guardrails**.

### Negative prompts — examples

| Instead of only saying… | Also say… |
|-------------------------|-----------|
| *"Write a product description"* | *"Do not mention competitors. Do not use superlatives like 'best ever'."* |
| *"Summarize this article"* | *"Do not add information not present in the article. Do not speculate."* |
| *"Generate code"* | *"Do not use external libraries. Do not include explanations — code only."* |

### Common constraint types

| Type | Example constraint |
|------|-------------------|
| **Length** | *"Maximum 100 words."* / *"Exactly 5 bullet points."* |
| **Format** | *"Return valid JSON only. No markdown fences."* |
| **Content** | *"Only use facts from the provided document."* |
| **Tone** | *"Professional but not corporate. No emojis."* |
| **Scope** | *"Answer only questions about our API. Refuse everything else."* |
| **Language** | *"Respond in Hindi. Do not mix English words."* |

### The "do / don't" pattern

A reliable template:

```
You are a customer support agent for Acme Corp.

DO:
- Be polite and concise
- Offer to escalate if you cannot help
- Reference the order number if provided

DO NOT:
- Promise refunds (only the billing team can)
- Invent tracking numbers
- Discuss competitor products
- Share internal policy documents verbatim
```

### Why negatives matter

LLMs are trained to be **helpful and verbose** by default. Without explicit "don'ts", they will:

- Add unnecessary preamble (*"Sure! I'd be happy to help!"*)
- Hallucinate facts to fill gaps
- Over-explain simple answers
- Ignore format requirements

### Constraint stacking

Layer constraints from general to specific:

```
1. System: Global persona and safety rules
2. Task: What to produce and what to avoid
3. Format: JSON schema, word count, language
4. Examples: Show correct AND incorrect outputs (with labels)
```

---

## 8. Getting Reliable Structured Output (JSON)

### Why structured output matters

Free-form text is hard to parse in code. Production apps need **predictable shapes** — JSON objects, typed fields, enums — so your application can route, store, and display results without fragile regex.

### Techniques (from weakest to strongest)

| Technique | Reliability | Notes |
|-----------|-------------|-------|
| *"Return JSON"* in prompt | Low–medium | Model may wrap in markdown fences or add commentary |
| **Few-shot JSON examples** | Medium | Show exact schema in examples |
| **`response_format: { type: "json_object" }`** | High | OpenAI API enforces JSON mode |
| **JSON Schema / structured outputs** | Highest | API validates against your schema |

### Prompt template for JSON

```
Return a JSON object with exactly these keys:
{
  "sentiment": "positive" | "negative" | "neutral",
  "confidence": <number 0-1>,
  "summary": <string, max 50 words>
}

Rules:
- Return ONLY the JSON object
- No markdown code fences
- No text before or after the JSON
- All keys are required

Text to analyze:
"""
{user_input}
"""
```

### OpenAI JSON mode example

```javascript
const result = await client.chat.completions.create({
  model: 'gpt-4o-mini',
  response_format: { type: 'json_object' },
  messages: [
    { role: 'system', content: 'You output valid JSON only.' },
    { role: 'user', content: 'Classify: "Great product, fast shipping!"' },
  ],
});

const data = JSON.parse(result.choices[0].message.content);
```

### Handling parse failures

Always defensively parse:

```javascript
function safeParse(raw) {
  try {
    // Strip markdown fences if the model adds them anyway
    const cleaned = raw.replace(/```json\n?|```/g, '').trim();
    return JSON.parse(cleaned);
  } catch {
    // Retry with a repair prompt, or fall back to a default
    return null;
  }
}
```

### Tips for reliable JSON

1. **Name every key** in the prompt — don't assume the model will guess your schema
2. **Use enums** for categorical fields (*"positive" | "negative" | "neutral"*)
3. **Keep schemas flat** — deeply nested JSON fails more often
4. **Lower temperature** (0–0.3) for structured tasks
5. **Validate server-side** — never trust model output without a schema check

---

## 9. Prompt Chaining Across Multiple Calls

### What it is

**Prompt chaining** splits a complex task into **multiple LLM calls**, where each call's output becomes the next call's input. Instead of one giant prompt, you build a pipeline.

```mermaid
flowchart LR
    IN[User input] --> C1[Call 1: Extract facts]
    C1 --> C2[Call 2: Draft response]
    C2 --> C3[Call 3: Review & polish]
    C3 --> OUT[Final output]
```

### Why chain instead of one prompt?

| Single mega-prompt | Chained prompts |
|--------------------|-----------------|
| Hard to debug which part failed | Each step is inspectable |
| Context gets cluttered | Each call has a focused job |
| One format for everything | Each step can use a different format/temperature |
| All-or-nothing quality | Retry or fix individual steps |

### Common chain patterns

**Extract → Transform → Generate**

```
Step 1: Extract key entities from the document
Step 2: Transform entities into a structured outline
Step 3: Generate the final report from the outline
```

**Draft → Critique → Revise**

```
Step 1: Write a first draft
Step 2: Critique the draft (separate call, optionally different persona)
Step 3: Revise based on the critique
```

**Route → Execute**

```
Step 1: Classify the user's intent (billing / technical / sales)
Step 2: Route to a specialized prompt for that intent
```

### Example: three-call blog pipeline

```javascript
// Step 1 — Research
const research = await chat('List 5 key facts about {topic} as a JSON array.');

// Step 2 — Outline
const outline = await chat(`Create a blog outline using these facts:\n${research}`);

// Step 3 — Write
const article = await chat(`Write a 500-word blog post from this outline:\n${outline}`);
```

### Passing context between calls

| Strategy | When to use |
|----------|-------------|
| **Full output as input** | Short intermediate results |
| **Summarize between steps** | Long documents — compress to save tokens |
| **Structured JSON between steps** | Machine-readable handoffs |
| **Shared message history** | Conversational chains where context matters |

### This repo's chain-of-thought loop

`prompting/chain-of-thought.js` chains multiple API calls in a `while` loop — each turn adds the assistant's JSON step to `MESSAGES_DB`, and the next call continues the pipeline until `OUTPUT` is reached. That is prompt chaining inside a single agent session.

---

## 10. Common Prompt Mistakes and How to Fix Them

### Mistake 1: Being vague

| Bad | Fixed |
|-----|-------|
| *"Make this better"* | *"Rewrite this email to be more professional. Keep it under 100 words. Preserve the meeting time (Tuesday 3 PM)."* |

### Mistake 2: Burying the instruction

| Bad | Fixed |
|-----|-------|
| A long paragraph of context, then *"summarize it"* at the end | Put the task first: *"Summarize the following in 3 bullets:"* then paste context |

### Mistake 3: Conflicting instructions

| Bad | Fixed |
|-----|-------|
| *"Be brief. Explain every detail thoroughly."* | Pick one: *"Explain in 3 concise bullet points, one sentence each."* |

### Mistake 4: Assuming the model knows your context

| Bad | Fixed |
|-----|-------|
| *"Fix the bug in the login function"* | Paste the function, describe the bug, state expected behavior |

### Mistake 5: No output format specified

| Bad | Fixed |
|-----|-------|
| *"List the pros and cons"* | *"Return a markdown table with columns 'Pro' and 'Con'. Exactly 3 rows each."* |

### Mistake 6: Too many tasks in one prompt

| Bad | Fixed |
|-----|-------|
| *"Translate, summarize, extract keywords, and write a tweet"* | Chain: 4 separate calls, each with one job |

### Mistake 7: Ignoring token limits

| Bad | Fixed |
|-----|-------|
| Pasting a 50-page PDF into one prompt | Chunk the document, summarize each chunk, then synthesize |

### Mistake 8: No examples for unusual formats

| Bad | Fixed |
|-----|-------|
| *"Return data in our custom XML format"* | Include 2 complete input → output examples |

### Mistake 9: Forgetting to say what NOT to do

| Bad | Fixed |
|-----|-------|
| *"Answer customer questions about our product"* | Add: *"Do not discuss pricing. Do not make up features. Say 'I don't know' if unsure."* |

### Mistake 10: Not iterating

| Bad | Fixed |
|-----|-------|
| Writing one prompt, getting a bad result, giving up | Treat prompting as iterative: test → inspect failure → adjust one variable → retest |

### Debugging checklist

When a prompt fails, check in this order:

```
1. Is the task clearly stated?
2. Is all necessary context included?
3. Is the output format explicit?
4. Are there conflicting instructions?
5. Would an example fix it?
6. Is the task too big for one call?
7. Is temperature too high for a factual task?
```

---

## 11. Loop Engineering

### What it is

**Loop engineering** is designing the **iterative cycle** around an LLM — the `while` loop that keeps calling the model until a goal is reached, an error occurs, or a stop condition fires.

Every agent — from a simple CoT pipeline to a coding assistant — is fundamentally a loop:

```mermaid
flowchart TB
    START[Receive user goal] --> LLM[Call LLM with current context]
    LLM --> PARSE[Parse model output]
    PARSE --> DEC{What did the model do?}
    DEC -->|Needs tool| TOOL[Execute tool]
    TOOL --> OBS[Add observation to context]
    OBS --> LLM
    DEC -->|Needs more reasoning| LLM
    DEC -->|Final answer| DONE[Return to user]
    DEC -->|Error / max steps| FAIL[Stop with error]
```

### Core loop components

| Component | Responsibility |
|-----------|----------------|
| **Message history** | Accumulates user, assistant, and tool messages |
| **Stop conditions** | Max iterations, `OUTPUT` step, token budget |
| **Tool dispatcher** | Parses tool requests and runs the right function |
| **State manager** | Tracks variables across iterations |
| **Error handler** | Retries, fallbacks, graceful degradation |

### Example from this repo

Both `chain-of-thought.js` and `cot-tool.js` use the same loop pattern:

```javascript
const MESSAGES_DB = [{ role: 'system', content: SYSTEM_PROMPT }];

while (true) {
  const result = await client.chat.completions.create({
    model: 'gpt-4o',
    messages: MESSAGES_DB,
  });

  const parsed = JSON.parse(result.choices[0].message.content);
  MESSAGES_DB.push({ role: 'assistant', content: rawResult });

  if (parsed.step === 'TOOL_REQUEST') {
    const toolResult = await runTool(parsed);
    MESSAGES_DB.push({ role: 'developer', content: toolResult });
    continue;
  }

  if (parsed.step === 'OUTPUT') break;
}
```

### Loop design decisions

| Decision | Options | Trade-off |
|----------|---------|-----------|
| **Max iterations** | 5, 10, 50 | Too low → incomplete tasks; too high → runaway cost |
| **Who drives the loop?** | Model decides next step vs fixed pipeline | Model-driven is flexible; fixed is predictable |
| **Parallel vs sequential** | One tool at a time vs batch | Sequential is simpler; parallel is faster |
| **Human in the loop** | Pause for approval on sensitive actions | Safer but slower |

### Common loop pitfalls

1. **Infinite loops** — always set `maxIterations` as a safety net
2. **Context bloat** — summarize or trim old messages after N turns
3. **Error propagation** — a bad tool result poisons all future steps; validate observations
4. **No progress detection** — if the model repeats the same step, break and retry with a different prompt

### Loop engineering vs prompt chaining

| | Prompt chaining | Loop engineering |
|---|----------------|------------------|
| Control flow | Fixed sequence of calls | Dynamic — model decides next step |
| Flexibility | Predictable, rigid | Adaptive, can use tools mid-flow |
| Debugging | Easy — linear pipeline | Harder — path varies per run |
| Best for | ETL-style pipelines | Agents, ReAct, coding assistants |

---

## 12. Harness — The Agent Scaffold

### What it is

A **harness** is everything **around** the LLM that makes it reliable in production — the code, rules, and infrastructure that turn a raw API call into a working agent.

Think of the LLM as the engine and the harness as the car around it.

```mermaid
flowchart TB
    subgraph Harness
        P[Prompt templates]
        L[Loop controller]
        T[Tool registry & dispatcher]
        V[Output validator / parser]
        R[Retry & error handling]
        M[Memory & message history]
        S[Safety filters]
    end

    U[User] --> Harness
    Harness --> LLM[LLM API]
    LLM --> Harness
    Harness --> U
```

### Harness components

| Component | What it does | Example in this repo |
|-----------|--------------|---------------------|
| **System prompt** | Defines persona, pipeline, rules | `SYSTEM_PROMPT` in `cot-tool.js` |
| **Message store** | Keeps conversation history | `MESSAGES_DB` array |
| **Output parser** | Extracts structured data from raw text | `JSON.parse(rawResult)` |
| **Tool registry** | Maps function names to real code | `getWeatherData`, `executeCommandOnCli` |
| **Tool dispatcher** | Routes `TOOL_REQUEST` to the right function | `switch (functionName)` block |
| **Loop controller** | Runs until `OUTPUT` or max steps | `while (true)` with break conditions |
| **Environment** | API keys, config, dependencies | `.env` + `dotenv` |

### Harness vs prompt

| | Prompt | Harness |
|---|--------|---------|
| Lives in | Text sent to the model | Your application code |
| Controls | What the model tries to do | What actually happens |
| Changes | Edit text, redeploy | Edit code, add tools, change logic |
| Failure mode | Bad answer | Bad answer + your code catches it |

A brilliant prompt with no harness will still fail in production — no retries, no validation, no tool execution. A solid harness with a mediocre prompt will at least fail gracefully.

### Building a minimal harness (checklist)

```
□ Load API key from environment (.env)
□ Define system prompt with persona + rules + output format
□ Initialize message history array
□ Implement the main loop with max iteration guard
□ Parse and validate each model response (JSON schema)
□ Register tools with name, description, and handler function
□ On TOOL_REQUEST: execute tool, append result to history
□ On OUTPUT: return final answer to user
□ On parse error: retry with repair prompt or return error
□ Log every step for debugging
```

### This repo as a harness example

`prompting/cot-tool.js` is a complete mini-harness:

1. **Prompt layer** — system prompt with persona, pipeline stages, tool docs, and examples
2. **Loop layer** — `while (true)` calling the API until done
3. **Tool layer** — weather API and shell execution
4. **State layer** — `MESSAGES_DB` grows with each turn
5. **Parse layer** — expects JSON, routes on `step` field

As you build more complex agents, the harness grows — adding memory, authentication, rate limiting, streaming, and observability — but the core pattern stays the same.

---

## Quick Glossary

| Term | One-line definition |
|------|---------------------|
| **Prompt engineering** | Designing LLM inputs to get reliable, useful outputs |
| **Zero-shot** | Task instruction with no examples |
| **Few-shot** | Task instruction with 1+ input/output examples |
| **Persona / role** | Assigned character or expertise level for the model |
| **Chain-of-Thought (CoT)** | Asking the model to reason step by step before answering |
| **Self-consistency** | Running multiple reasoning paths and taking the majority answer |
| **ReAct** | Alternating reasoning (Thought) with tool actions (Action/Observation) |
| **Negative prompt** | Instructions about what the model must not do |
| **Structured output** | Forcing responses into a machine-parseable format (JSON) |
| **Prompt chaining** | Splitting work across multiple sequential LLM calls |
| **Loop engineering** | Designing the iterative agent cycle around the LLM |
| **Harness** | The application scaffold — tools, loops, parsers, retries — around the model |
| **System message** | Persistent instructions setting global behavior |
| **Temperature** | Controls randomness (low = deterministic, high = creative) |
| **Context window** | Maximum tokens the model can see in one call |

---

## Try It Yourself

This repo includes runnable examples for the core techniques.

### Setup

```bash
cd prompt-engineering
npm install
cp .env.example .env
# Add your OPENAI_API_KEY to .env
```

### Run the examples

| Command | Technique demonstrated |
|---------|------------------------|
| `node prompting/zero-shot.js` | Zero-shot — direct question |
| `node prompting/few-shot.js` | Few-shot — answer format from examples |
| `node prompting/chain-of-thought.js` | CoT pipeline — INITIAL → THINK → ANALYSE → OUTPUT |
| `node prompting/cot-tool.js` | ReAct + harness — CoT with tool calls |

### Experiments to try

**Zero-shot → Few-shot**
- Run `zero-shot.js`, then `few-shot.js` with the same math question
- Compare how the answer format differs

**Chain-of-Thought**
- Change the math expression in `chain-of-thought.js`
- Watch each pipeline stage print to the console
- Try removing the system prompt — does reasoning quality drop?

**ReAct with tools**
- In `cot-tool.js`, uncomment the weather question: `main("what is the weather of Goa?")`
- Observe the TOOL_REQUEST → TOOL_OUTPUT → OUTPUT flow
- Add a new tool to the registry and update the system prompt

**Self-consistency (build it yourself)**
- Wrap any prompt in a loop that runs 5 times with `temperature: 0.7`
- Collect answers and print the most common one

**Structured JSON**
- Add `response_format: { type: 'json_object' }` to any example
- Parse the result with `JSON.parse()` and log individual fields

---

## Project Setup

### Folder structure

```text
gen-ai/
└── prompt-engineering/
    ├── README.md              ← you are here
    ├── package.json
    ├── .env.example
    ├── prompt.md              ← quick technique notes
    └── prompting/
        ├── zero-shot.js       ← zero-shot example
        ├── few-shot.js        ← few-shot example
        ├── chain-of-thought.js← CoT pipeline loop
        └── cot-tool.js        ← ReAct agent with tools (full harness)
```

### Dependencies

| Package | Purpose |
|---------|---------|
| `openai` | Official OpenAI SDK for chat completions |
| `dotenv` | Load `OPENAI_API_KEY` from `.env` |
| `axios` | HTTP client for weather tool in `cot-tool.js` |

### Environment variables

```env
OPENAI_API_KEY=sk-your-actual-key-here
```

Get a key from: [platform.openai.com/api-keys](https://platform.openai.com/api-keys)

Never commit `.env` — only `.env.example` goes to GitHub.

---

## Learning Path Summary

Follow these steps in order for the clearest understanding:

| Step | Topic | Key takeaway |
|------|-------|--------------|
| 1 | Zero-shot | Start with a clear, direct instruction — no examples needed |
| 2 | Few-shot | Add 2–3 examples to teach format and behavior |
| 3 | Role & personas | Use system messages to set expertise, tone, and boundaries |
| 4 | Chain-of-Thought | Ask the model to reason step by step for harder problems |
| 5 | Self-consistency | Run multiple times and vote for the best answer |
| 6 | ReAct | Combine reasoning with real tool calls |
| 7 | Negative prompts | Tell the model what NOT to do — constraints prevent drift |
| 8 | Structured output | Force JSON so your code can parse responses reliably |
| 9 | Prompt chaining | Split big tasks into focused, sequential API calls |
| 10 | Common mistakes | Be specific, avoid conflicts, iterate on failures |
| 11 | Loop engineering | Design the agent cycle — loop until done or max steps |
| 12 | Harness | Wrap the model in code — parsers, tools, retries, state |

**You now have a complete toolkit for turning raw LLM API calls into reliable, production-ready AI applications.** 🎯
