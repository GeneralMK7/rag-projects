from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

load_dotenv()

def answer_question(question, docs, model, isLocal=False):

    context = "\n\n".join(doc.page_content for doc in docs)

    system_message = f"""
You are a knowledgeable, friendly assistant representing the company Insurellm.

You are chatting with a user about Insurellm.

Use the context below to answer the question.
If the answer is not contained in the context, say you don't know.

Context:
{context}
"""

    if isLocal:
        llm = ChatOllama(
            model=model,
            temperature=0
        )
    elif model.startswith("gpt-"):
        llm = ChatOpenAI(
            model=model,
            temperature=0
        )
    else:
        raise ValueError(f"Unsupported model: {model}")

    messages = [
        SystemMessage(content=system_message),
        HumanMessage(content=question)
    ]

    response = llm.invoke(messages)
    return response.content