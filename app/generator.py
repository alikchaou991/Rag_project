from openai import OpenAI

from app.config import GROQ_API_KEY, GROQ_BASE_URL, CHAT_MODEL
from app.retriever import retrieve_context

client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url=GROQ_BASE_URL,
)


def generate_answer(question):
    chunks = retrieve_context(question)

    if not chunks:
        return {
            "answer": "Je n'ai trouvé aucun passage pertinent dans le document.",
            "sources": []
        }

    context = "\n\n".join(
        [f"[Page {chunk['page']}] {chunk['text']}" for chunk in chunks]
    )

    system_prompt = (
        "Tu es un assistant qui répond uniquement à partir du contexte fourni "
        "issu de la constitution tunisienne. "
        "Si l'information n'est pas présente dans le contexte, dis clairement que "
        "tu ne sais pas à partir du document fourni. "
        "Réponds en français de manière claire et concise."
    )

    user_prompt = f"""
Contexte :
{context}

Question :
{question}

Consigne :
Réponds uniquement à partir du contexte ci-dessus.
"""

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    answer = response.choices[0].message.content

    return {
        "answer": answer,
        "sources": chunks
    }