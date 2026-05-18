# LLM Fine-Tuning & Retrieval-Augmented Generation (RAG) System

An end-to-end LLM application built for CS 639 (Data Management for Data Science) at UW–Madison. The project explores two approaches to specializing a language model on course lecture transcripts — supervised fine-tuning and retrieval-augmented generation (RAG) — and ships a working chatbot for exam prep that 30+ classmates used during finals week.

## What's in here

This repo covers three connected pieces:

1. **Pre-trained model testing** — Loading a 4-bit quantized `Llama-3.2-1B-Instruct` and probing its baseline knowledge of course material (it doesn't have any).
2. **LoRA fine-tuning** — Fine-tuning the quantized model on 50+ hours of CS 639 lecture transcripts to specialize it for course-specific questions, tracked in Weights & Biases.
3. **RAG pipeline** — Building a retrieval pipeline on Elasticsearch with Haystack, generation via `microsoft/Phi-3.5-mini-instruct`, and a Streamlit chat UI deployed via LocalTunnel.

## Tech stack

- **Models:** Llama-3.2-1B-Instruct (4-bit quantized via `bitsandbytes`), Phi-3.5-mini-instruct
- **Frameworks:** PyTorch, HuggingFace Transformers, PEFT (LoRA), TRL (SFTTrainer)
- **Retrieval:** Elasticsearch + Haystack (BM25 retriever, document splitter)
- **Frontend:** Streamlit
- **Experiment tracking:** Weights & Biases
- **Infrastructure:** Google Colab (Tesla T4), Docker for Elasticsearch, LocalTunnel for public hosting

## Results

**Fine-tuning:** 10 epochs of LoRA fine-tuning reduced validation loss from 2.92 → 2.73 (about 40% improvement over the relative baseline gap), tracked in W&B. The fine-tuned model went from listing generic NoSQL examples (Cassandra, Redis, Neptune) before training to naming the specific databases actually covered in the course (MySQL, PostgreSQL, MongoDB) after.

**RAG:** The Streamlit chatbot retrieves the top relevant transcript chunks from Elasticsearch via BM25 and feeds them into Phi-3.5-mini-instruct for grounded generation. Average response time was under 3 seconds.

**Fine-tuning vs RAG:** RAG produced more accurate, grounded answers on factual course questions because it pulls verbatim context from transcripts. Fine-tuning shifted the model's *style* and *vocabulary* toward the course material but still hallucinated on specifics. For an exam-prep use case where accuracy matters, RAG was the clear winner.

## Files

| File | What it is |
|------|------------|
| `01_finetuning.ipynb` | Sections 1 & 2: pre-trained model testing, role-playing prompts, and LoRA fine-tuning. |
| `02_rag_pipeline.ipynb` | Section 3: RAG pipeline with Elasticsearch + Haystack + Streamlit. |
| `q3.png` | Screenshot of the Streamlit chatbot answering a course question. |

## Lessons learned

The most useful part of this project wasn't the modeling, it was watching where the system broke once 30+ real classmates started asking questions during finals week. Students asked things I hadn't anticipated, BM25 retrieval missed semantically related but lexically different phrasings, and prompts that looked clean produced confidently wrong answers in edge cases. Most of my time ended up on the feedback loop — capturing failure modes, iterating on prompts and retrieval configurations, and building intuition for when to trust an LLM output versus when to verify.

That feedback loop is probably the most useful thing I took from the project, beyond the technical skills themselves.

## Course

CS 639: Data Management for Data Science — Spring 2025 — Prof. Meena Syamkumar — UW–Madison

## Author

Mukhriz Hazli ([binmohamad@wisc.edu](mailto:binmohamad@wisc.edu))
