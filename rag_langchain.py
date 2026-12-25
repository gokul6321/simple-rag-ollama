"""Small RAG app: LangChain + Chroma + Ollama."""
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# nomic-embed-text expects a prefix saying whether text is a document or a query
DOC, QUERY = "search_document: ", "search_query: "

with open("notes.txt", encoding="utf-8") as f:
    text = f.read()

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_text(text)

store = Chroma.from_texts(
    [DOC + c for c in chunks], OllamaEmbeddings(model="nomic-embed-text")
)
llm = ChatOllama(model="llama3.2", temperature=0)

while question := input("\nAsk (Enter to quit): "):
    docs = store.similarity_search(QUERY + question, k=3)
    context = "\n\n".join(d.page_content.removeprefix(DOC) for d in docs)
    prompt = (
        "Use the context below to answer the question. "
        "Say you don't know only if the context has no relevant information.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    print(llm.invoke(prompt).content)
