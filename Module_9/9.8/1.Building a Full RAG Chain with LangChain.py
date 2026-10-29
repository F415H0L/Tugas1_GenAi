import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv()

api_key = os.environ.get("XKIRO_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
if not api_key:
    raise RuntimeError("Set XKIRO_API_KEY in .env before running this script.")
base_url = "https://api.xkiro.com/v1"

# 1. Documents
docs = [
    Document(
        page_content=(
            "RAG stands for Retrieval-Augmented Generation. "
            "It connects LLMs to external knowledge bases."
        )
    ),
    Document(
        page_content=(
            "The retrieval step uses embeddings and vector search "
            "to find relevant documents for a given query."
        )
    ),
    Document(
        page_content=(
            "The generation step takes the retrieved context and "
            "the user question to produce a grounded answer."
        )
    ),
    Document(
        page_content=(
            "Vector databases like ChromaDB, Pinecone, and Weaviate "
            "store embeddings for fast similarity search."
        )
    ),
    Document(
        page_content=(
            "Fine-tuning bakes knowledge into model weights. RAG "
            "retrieves knowledge at inference time. Both have trade-offs."
        )
    ),
]

# 2. Split documents into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=30)
chunks = splitter.split_documents(docs)

# 3. Embed and store in Chroma (in memory)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)
vectorstore = Chroma.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 4. RAG prompt
rag_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful assistant. Answer the question using ONLY the
provided context. If the context does not contain the answer, say
"I don't have that information."

Context:
{context}""",
        ),
        ("human", "{question}"),
    ]
)

# 5. Chain
llm = ChatOpenAI(
    model="qwen/qwen3.8-max:free",
    api_key=api_key,
    base_url=base_url,
)
parser = StrOutputParser()


def format_docs(documents: list[Document]) -> str:
    return "\n\n".join(document.page_content for document in documents)


rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | rag_prompt
    | llm
    | parser
)

# 6. Ask questions
questions = [
    "What does RAG stand for?",
    "How is RAG different from fine-tuning?",
    "What is the capital of France?",
]

for question in questions:
    print(f"Q: {question}")
    print(f"A: {rag_chain.invoke(question)}\n")