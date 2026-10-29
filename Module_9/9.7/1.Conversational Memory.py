import os

from dotenv import load_dotenv
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI


load_dotenv()

llm = ChatOpenAI(
    model="qwen/qwen3.8-max:free",
    api_key=os.environ["ANTHROPIC_API_KEY"],
    base_url="https://api.xkiro.com/v1",
)
parser = StrOutputParser()

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful AI tutor. Be concise."),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ]
)

chain = prompt | llm | parser

# Session store keyed by session_id.
store: dict[str, InMemoryChatMessageHistory] = {}


def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]


chain_with_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

config = {"configurable": {"session_id": "user-123"}}

# Turn 1
r1 = chain_with_history.invoke({"input": "What is RAG?"}, config=config)
print("Turn 1:", r1[:100])

# Turn 2 - the model remembers turn 1.
r2 = chain_with_history.invoke(
    {"input": "What are the main components I just asked about?"},
    config=config,
)
print("Turn 2:", r2[:100])

# Inspect stored history.
history = get_session_history("user-123")
print(f"Messages in history: {len(history.messages)}")