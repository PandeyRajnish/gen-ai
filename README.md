# Gen AI Learning Projects

A collection of hands-on projects for learning Generative AI concepts.

---

## Projects

### [intro-to-genai](./intro-to-genai)

LLM basics — tokenization, transformers, and how models generate text.

| Topic | Link |
|-------|------|
| Overview | [Start here](./intro-to-genai#the-big-picture-start-here) |
| What is an LLM? | [Step 1](./intro-to-genai#step-1-what-is-an-llm) |
| Sending a message | [Step 2](./intro-to-genai#step-2-what-happens-when-you-send-a-message) |
| Text vs numbers | [Step 3](./intro-to-genai#step-3-why-computers-dont-understand-human-language) |
| Tokenization | [Step 4](./intro-to-genai#step-4-tokenization) |
| Transformers | [Step 5](./intro-to-genai#step-5-transformers) |
| Foundation deep dive | [Step 6](./intro-to-genai#step-6-foundation-deep-dive) |
| Visual diagrams | [Step 7](./intro-to-genai#step-7-visual-diagrams) |
| Try it yourself | [Run examples](./intro-to-genai#try-it-yourself) |
| Project setup | [Setup guide](./intro-to-genai#project-setup-step-by-step) |

---

### [prompt-engineering](./prompt-engineering)

Prompt techniques — from zero-shot instructions to agent loops, tools, and harnesses.

| Topic | Link |
|-------|------|
| Overview | [Start here](./prompt-engineering#the-big-picture-start-here) |
| What is prompt engineering? | [Introduction](./prompt-engineering#what-is-prompt-engineering) |
| Zero-shot prompting | [Read notes](./prompt-engineering#1-zero-shot-prompting) |
| Few-shot prompting | [Read notes](./prompt-engineering#2-few-shot-prompting-with-examples) |
| Role prompting & personas | [Read notes](./prompt-engineering#3-role-prompting-and-personas) |
| Chain-of-Thought prompting | [Read notes](./prompt-engineering#4-chain-of-thought-prompting) |
| Self-consistency technique | [Read notes](./prompt-engineering#5-self-consistency-technique) |
| ReAct prompting | [Read notes](./prompt-engineering#6-react-prompting) |
| Negative prompting & constraints | [Read notes](./prompt-engineering#7-negative-prompting-and-setting-constraints) |
| Structured output (JSON) | [Read notes](./prompt-engineering#8-getting-reliable-structured-output-json) |
| Prompt chaining | [Read notes](./prompt-engineering#9-prompt-chaining-across-multiple-calls) |
| Common prompt mistakes | [Read notes](./prompt-engineering#10-common-prompt-mistakes-and-how-to-fix-them) |
| Loop engineering | [Read notes](./prompt-engineering#11-loop-engineering) |
| Harness | [Read notes](./prompt-engineering#12-harness--the-agent-scaffold) |
| Try it yourself | [Run examples](./prompt-engineering#try-it-yourself) |
| Project setup | [Setup guide](./prompt-engineering#project-setup) |

---

## Adding a new project

1. Create a new folder under this repo (e.g. `my-new-project/`)
2. Add your code and a `README.md` inside the folder
3. Commit from the repo root:

```bash
git add my-new-project
git commit -m "Add my-new-project"
git push
```

Do not run `git init` inside project folders — this repo uses one Git history at the root.
