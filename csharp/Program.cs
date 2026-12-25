using Microsoft.Extensions.AI;
using OllamaSharp;

var http = new HttpClient
{
    BaseAddress = new Uri("http://localhost:11434"),
    Timeout = TimeSpan.FromMinutes(10)
};

IEmbeddingGenerator<string, Embedding<float>> embedder = new OllamaApiClient(http, "nomic-embed-text");
IChatClient chat = new OllamaApiClient(http, "llama3.2");

string[] chunks =
[
    "Our office opens at 9 AM and closes at 6 PM.",
    "Employees get 18 days of paid leave per year.",
    "The deployment window is every Thursday evening."
];

// Our "vector database": each chunk stored with its embedding
var index = new List<(string Text, ReadOnlyMemory<float> Vector)>();
foreach (var chunk in chunks)
    index.Add((chunk, await embedder.GenerateVectorAsync("search_document: " + chunk)));

string[] questions =
[
    "How many leave days do we get?",
    "When can we release to production?",
    "Who is the CEO?"
];

foreach (var question in questions)
{
    var query = await embedder.GenerateVectorAsync("search_query: " + question);
    var top = index.OrderByDescending(c => Cosine(query.Span, c.Vector.Span)).Take(3).ToList();

    Console.WriteLine($"\nRetrieved for: {question}");
    foreach (var c in top)
        Console.WriteLine($"  {Cosine(query.Span, c.Vector.Span):F3}  {c.Text}");
    var context = string.Join("\n", top.Select(c => c.Text));

    var response = await chat.GetResponseAsync(
        $"Use the context below to answer. Say you don't know only if the context has no relevant information. In this company, a release to production is the same as a deployment.\n\nContext:\n{context}\n\nQuestion: {question}");

    Console.WriteLine($"\nQ: {question}\nA: {response.Text}");
}

static float Cosine(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
{
    float dot = 0, normA = 0, normB = 0;
    for (int i = 0; i < a.Length; i++)
    {
        dot += a[i] * b[i];
        normA += a[i] * a[i];
        normB += b[i] * b[i];
    }
    return dot / (MathF.Sqrt(normA) * MathF.Sqrt(normB));
}
