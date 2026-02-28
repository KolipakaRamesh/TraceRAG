"""LLM inference service: streams Phi responses via Ollama."""
import ollama
from langsmith import traceable
from config.settings import settings
from logging_config.logger import get_logger

logger = get_logger(__name__)

PROMPT_TEMPLATE = """\
You are a document assistant. Answer the question using the provided context passages.

Instructions:
- Read all the context passages carefully.
- Synthesize a clear, direct answer from the information present.
- Quote or paraphrase relevant parts of the context in your answer.
- If the context partially answers the question, provide what you can and note what is missing.
- Only say you cannot answer if the context has absolutely zero relevant information.

--- CONTEXT ---
{context}
--- END CONTEXT ---

Question: {question}

Answer based on the context above:"""


def build_prompt(context_texts: list[str], question: str) -> str:
    combined_context = "\n\n---\n\n".join(context_texts)
    return PROMPT_TEMPLATE.format(context=combined_context, question=question)


@traceable(name="phi_generate", run_type="llm")
def generate_answer(prompt: str) -> str:
    """
    Calls Phi via Ollama and returns the full generated answer.
    Also captures token usage from the final stream chunk.
    """
    client = ollama.Client(host=settings.ollama_base_url)
    full_response = []
    prompt_tokens = 0
    eval_tokens = 0

    try:
        stream = client.chat(
            model=settings.llm_model,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
        )
        for chunk in stream:
            token = chunk.message.content or ""
            full_response.append(token)
            # Capture token counts from final chunk
            if chunk.done:
                prompt_tokens = chunk.prompt_eval_count or 0
                eval_tokens = chunk.eval_count or 0

    except Exception as e:
        logger.error("llm_inference_failure", error=str(e))
        raise RuntimeError(f"LLM inference failed: {e}") from e

    answer = "".join(full_response).strip()
    logger.info(
        "llm_inference_complete",
        prompt_tokens=prompt_tokens,
        eval_tokens=eval_tokens,
        answer_length=len(answer),
    )
    return answer


FALLBACK_PROMPT = """\
You are a knowledgeable assistant. Answer the following question using your general knowledge.
Be clear, concise, and accurate.

Question: {question}

Answer:"""


@traceable(name="phi_general", run_type="llm")
def generate_general_answer(question: str) -> str:
    """Answers from general knowledge when no document context is available."""
    prompt = FALLBACK_PROMPT.format(question=question)
    client = ollama.Client(host=settings.ollama_base_url)
    full_response = []
    try:
        stream = client.chat(
            model=settings.llm_model,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
        )
        for chunk in stream:
            full_response.append(chunk.message.content or "")
    except Exception as e:
        logger.error("llm_general_failure", error=str(e))
        raise RuntimeError(f"LLM general inference failed: {e}") from e

    answer = "".join(full_response).strip()
    logger.info("llm_general_complete", answer_length=len(answer))
    return answer
