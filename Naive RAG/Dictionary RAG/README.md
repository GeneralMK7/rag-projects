# 🧠 Concept: Keyword-Indexed RAG (Intuitive Design)

An intuitive, lightweight approach to **Retrieval-Augmented Generation (RAG)** using basic string manipulation and key-value dictionary lookups instead of heavy vector databases.

---

## 🗺️ Architectural Workflow

```text
[User Query] ──► [Tokenize (Split)] ──► [Dictionary Lookup] ──► [Context + User Query] ──► [LLM Prompt]
```

1. **Input:** Capture the raw text query from the user.
2. **Tokenize:** Split the query string into individual words using spaces as delimiters.
3. **Retrieve:** Cross-reference each word against a dictionary (hash map) to find matching keys.
4. **Augment:** Extract the corresponding context values and merge them into a single string.
5. **Generate:** Combine the original query and the merged context into a structured prompt for the LLM.

---

## 💻 Blueprint Implementation (Python)

```python
# 1. The Local Knowledge Base (Dictionary)
knowledge_base = {
    "python": "Python is a high-level, interpreted programming language focused on readability.",
    "rag": "Retrieval-Augmented Generation optimizes LLM output using external data.",
    "llm": "Large Language Models are AI text-generators trained on massive datasets."
}

def dictionary_rag(user_query: str) -> str:
    # 2. Tokenize and clean input
    words = user_query.lower().split(" ")
    
    # 3. Retrieve matching context
    matched_contexts = []
    for word in words:
        if word in knowledge_base:
            matched_contexts.append(knowledge_base[word])
            
    # 4. Assemble the final payload
    context_str = " ".join(matched_contexts)
    final_prompt = (
        f"Context for accuracy: {context_str}\n\n"
        f"User Query: {user_query}\n\n"
    )
    
    return final_prompt
```

---

## 📊 Evaluation: Pros vs. Cons

### ✅ Advantages
* **Ultra-Fast:** Key-value lookups operate at $O(1)$ time complexity.
* **No Overhead:** Avoids expensive database hosting, embedding models, and API latency.
* **Deterministic:** You control *exactly* what context gets injected based on specific keywords.

### ❌ Edge Cases & Limitations
* **Stop Words:** Common terms (e.g., "and", "the", "is") will pollute the lookup or trigger false matches.
* **Strict Matching:** Typographical errors, plurals (e.g., "pythons"), or verb tenses will fail to match keys.
* **No Semantics:** Cannot understand synonyms (e.g., searching "coding" will miss the key "python").

---

## 🚀 Next Steps / Evolution Path
To graduate this concept into a production-grade system, implement these upgrades:
* [ ] **Text Normalization:** Lowercase all strings and strip punctuation.
* [ ] **Stop-Word Removal:** Filter out useless grammar words before the lookup phase.
* [ ] **Lemmatization:** Reduce words to their base root (e.g., "running" $\rightarrow$ "run").
* [ ] **Vector Embeddings:** Replace the static dictionary with mathematical semantic similarity.
