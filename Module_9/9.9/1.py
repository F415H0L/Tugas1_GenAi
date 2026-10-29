import os

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


load_dotenv()

api_key = os.environ.get("XKIRO_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
if not api_key:
    raise RuntimeError("Set XKIRO_API_KEY in .env before running this script.")

llm = ChatOpenAI(
    model="qwen/qwen3.8-max:free",
    api_key=api_key,
    base_url="https://api.xkiro.com/v1",
)


class KeyFacts(BaseModel):
    facts: list[str] = Field(
        min_length=3,
        max_length=3,
        description="Exactly three concise, important facts from the document.",
    )


class QuizQuestions(BaseModel):
    questions: list[str] = Field(
        min_length=3,
        max_length=3,
        description="Exactly one quiz question for each supplied fact, in order.",
    )


extract_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Extract exactly three important, non-overlapping facts from the "
            "document. Keep each fact concise and supported by the document.",
        ),
        ("human", "Document:\n{document}"),
    ]
)

quiz_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Create exactly one clear quiz question for each fact. Preserve the "
            "fact order and do not add questions unrelated to the facts.",
        ),
        ("human", "Facts:\n{facts}"),
    ]
)

extract_facts = extract_prompt | llm.with_structured_output(KeyFacts)
generate_questions = quiz_prompt | llm.with_structured_output(QuizQuestions)

# The first structured call produces facts; the second produces the final list.
quiz_chain = (
    RunnableLambda(lambda document: {"document": document})
    | extract_facts
    | RunnableLambda(lambda result: {"facts": "\n".join(result.facts)})
    | generate_questions
    | RunnableLambda(lambda result: result.questions)
)


def generate_quiz_questions(document: str) -> list[str]:
    """Extract three facts and return one quiz question for each fact."""
    return quiz_chain.invoke(document)


if __name__ == "__main__":
    document = """
    Photosynthesis is the process plants use to convert light energy into
    chemical energy. Chlorophyll in plant cells absorbs sunlight, while carbon
    dioxide and water are converted into glucose and oxygen. This process
    primarily takes place in chloroplasts, which are found in plant cells.
    """

    questions = generate_quiz_questions(document)
    print(questions)