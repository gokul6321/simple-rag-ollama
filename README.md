# Simple RAG with Ollama

A small learning project that answers questions from a text file (`notes.txt`, sample data).
It is built twice: with LangChain + Chroma (`rag_langchain.py`) and with LlamaIndex (`rag_llamaindex.py`).

## Run

Install [Ollama](https://ollama.com) (or use Google Colab with a GPU), then:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
pip install langchain-ollama langchain-chroma langchain-text-splitters
pip install llama-index-core llama-index-llms-ollama llama-index-embeddings-ollama
python rag_langchain.py
python rag_llamaindex.py
```

## What I learned from a retrieval miss

I tested LangChain retrieval with a small chunk size (60) so that each line was its own chunk.
For "When can we release to production?", the correct line (the deployment window) ranked third of three.

Adding the `search_document:` and `search_query:` prefixes moved it to second.
The office hours line still ranked first, so `k=1` would still miss it.

Possible next steps: a stronger embedding model, hybrid search or a reranker.



## C# version

`csharp/` contains the same idea in .NET 10, using Microsoft.Extensions.AI, OllamaSharp and an in-memory cosine similarity search.

With Ollama running and both models pulled: `dotnet run --project csharp`

For "When can we release to production?", the deployment line ranked second, so `k=1` would miss it.
Telling the model that a release to production means a deployment helped it answer.
