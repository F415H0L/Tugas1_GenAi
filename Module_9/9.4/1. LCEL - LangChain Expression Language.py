import os

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI


load_dotenv()

llm = ChatOpenAI(
    model="qwen/qwen3.8-max:free",
    api_key=os.environ["ANTHROPIC_API_KEY"],
    base_url="https://api.xkiro.com/v1",
)

# Basic chain: prompt | model | parser
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "Summarise the following text in exactly {sentences} sentences."),
        ("human", "{text}"),
    ]
)

chain = prompt | llm | StrOutputParser()

result = chain.invoke(
    {
        "sentences": 2,
        "text": """LangChain is a framework for developing applications powered by
large language models. It provides abstractions for prompts, models, memory, and
retrieval so developers can compose complex AI workflows from simple building
blocks without writing boilerplate.""",
    }
)

print(result)