import os
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import ChatOpenAI 
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.graphs import Neo4jGraph
from langchain_community.vectorstores import Neo4jVector
from dotenv import load_dotenv

load_dotenv()



# -----------------------------
# CONFIG
# -----------------------------

st.set_page_config(page_title="Simple Graph RAG", layout="centered")

st.title("📘 Simple Graph RAG (PDF)")
st.write("LangChain + Neo4j (Graph + Vector)")

# Secrets (use Streamlit secrets in real apps)
GROQ_API_KEY = os.environ["GROQ_API_KEY"]

NEO4J_URL = os.environ["NEO4J_URL"]
NEO4J_USERNAME = os.environ["NEO4J_USERNAME"]
NEO4J_PASSWORD = os.environ["NEO4J_PASSWORD"]


# -----------------------------
# STOP IF CONFIG MISSING
# -----------------------------

if not all([GROQ_API_KEY, NEO4J_URL, NEO4J_USERNAME, NEO4J_PASSWORD]):
    st.info("Please enter all credentials to continue.")
    st.stop()

# -----------------------------
# CONNECT SERVICES
# -----------------------------

@st.cache_resource
def connect_graph():
    return Neo4jGraph(
        url=NEO4J_URL,
        username=NEO4J_USERNAME,
        password=NEO4J_PASSWORD
    )

graph = connect_graph()

llm = ChatGroq(
    temperature=0.5,
    model_name="moonshotai/kimi-k2-instruct-0905",
    api_key=GROQ_API_KEY
)

embeddings = HuggingFaceEmbeddings(model='sentence-transformers/all-MiniLM-L6-v2')


# -----------------------------
# FILE UPLOAD
# -----------------------------

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    st.success("PDF uploaded")


    # -----------------------------
    # LOAD & SPLIT PDF
    # -----------------------------

    loader = PyPDFLoader("temp.pdf")
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)

    st.write(f"📄 Chunks created: {len(chunks)}")


    # -----------------------------
    # VECTOR STORE (Neo4j)
    # -----------------------------

    vector_store = Neo4jVector.from_documents(
        documents=chunks,
        embedding=embeddings,
        url=NEO4J_URL,
        username=NEO4J_USERNAME,
        password=NEO4J_PASSWORD,
        index_name="chunk_index",
        node_label="Chunk",
        text_node_property="text",
        embedding_node_property="embedding"
    )

    st.success("Vectors stored in Neo4j")


    # -----------------------------
    # ENTITY EXTRACTION (SIMPLE)
    # -----------------------------

    st.write("🔗 Building knowledge graph (entities)…")

    for i, chunk in enumerate(chunks[:5]):  # keep it small
        text = chunk.page_content
        chunk_id = f"chunk_{i}"

        prompt = f"""
        From the text below, list important entities.
        Return only a comma separated list.

        TEXT:
        {text}
        """

        response = llm.invoke(prompt)
        entities = response.content.split(",")

        graph.query(
            "MERGE (c:Chunk {id: $id, text: $text})",
            {"id": chunk_id, "text": text}
        )

        for entity in entities:
            entity = entity.strip()

            graph.query(
                """
                MERGE (e:Entity {name: $name})
                MERGE (c:Chunk {id: $cid})
                MERGE (c)-[:MENTIONS]->(e)
                """,
                {"name": entity, "cid": chunk_id}
            )

    st.success("Graph created")


    # -----------------------------
    # QUESTION ANSWERING
    # -----------------------------

    st.divider()
    st.subheader("Ask a question")

    question = st.text_input("Your question")

    if question:
        docs = vector_store.similarity_search(question, k=3)

        context = "\n\n".join([d.page_content for d in docs])

        answer = llm.invoke(
            f"""
            Answer the question using only the context below.

            CONTEXT:
            {context}

            QUESTION:
            {question}
            """
        )

        st.markdown("### Answer")
        st.write(answer.content)
