from generator import answer_question
from retriever import build_retriever


def rag_pipeline(question, model, isLocal=False):

    print("Building retriever...")
    retriever = build_retriever()

    print("Retrieving documents...")
    docs = retriever.invoke(question)

    print(f"Retrieved {len(docs)} documents")

    for i, doc in enumerate(docs):
        print(f"\n--- DOCUMENT {i + 1} ---")
        print(doc.page_content[:1000])
        print("Metadata:", doc.metadata)

    print("\nGenerating answer...")

    answer = answer_question(
        question,
        docs=docs,
        model=model,
        isLocal=isLocal
    )

    return answer


if __name__ == "__main__":

    question = "Who is Avery Lancaster?"
    model = "phi3:latest"

    answer = rag_pipeline(
        question=question,
        model=model,
        isLocal=True
    )

    print("\n====================")
    print("FINAL ANSWER")
    print("====================")
    print(answer)