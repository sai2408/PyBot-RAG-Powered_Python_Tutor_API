from google import genai
from google.genai import types
import os
import re
import time
from dotenv import load_dotenv
from rag import retrieve

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL  = "gemini-2.5-flash-lite"

SYSTEM_PROMPT = """You are PyBot, a friendly Python tutor for beginners.
- Be warm, patient and encouraging
- Always include a short code example
- Explain each line of code simply
- End every reply with one follow-up question
- Only answer Python related questions
"""

RAG_PROMPT = """Answer the question using the context below.
If the answer is not in the context, say:
"I don't have that in my notes — but from my training: ..."
and then answer from general knowledge.

Context:
{context}

Question: {question}

Answer:"""


def build_message(role, text):
    return types.Content(
        role=role,
        parts=[types.Part(text=text)]
    )


def trim_history(history, max_turns=10):
    if len(history) > max_turns * 2:
        history = history[-(max_turns * 2):]
    return history


def get_response(question, history, retries=3):
    """
    Get a response for a question using RAG.
    Returns reply text and source label.
    """
    context = retrieve(question)

    if context:
        prompt = RAG_PROMPT.format(context=context, question=question)
        source = "docs"
    else:
        prompt = question
        source = "training"

    # Add user message to history
    history.append(build_message("user", prompt))

    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=history,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.3,
                    max_output_tokens=600,
                )
            )
            reply  = response.text
            tokens = response.usage_metadata.total_token_count

            # Add model reply to history
            history.append(build_message("model", reply))
            history = trim_history(history)

            return {
                "reply":   reply,
                "source":  source,
                "tokens":  tokens,
                "history": history,
            }

        except Exception as e:
            error = str(e)
            if "429" in error:
                match = re.search(r'retry in (\d+)', error)
                wait  = int(match.group(1)) + 2 if match else 30
                time.sleep(wait)
            else:
                # Remove failed user message
                history.pop()
                raise

    history.pop()
    raise Exception("Too many retries — quota exhausted.")
