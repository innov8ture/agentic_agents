from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

from utlis.agent_schema import AgentState
from constants import LLM
from prompts import llm_prompt
from constants import VECTOR_DB_PATH, SYSTEM_PROMPT,COMPANY_SYSTEM_PROMPT

load_dotenv()

embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
db = FAISS.load_local(
        VECTOR_DB_PATH, embeddings, allow_dangerous_deserialization=True
    )

retriever = db.as_retriever(search_kwargs={"k": 3})

def deepgram_node(state: AgentState) -> AgentState:
    print("deepgram_node")
    # STT Boiler Code
    state["user_query"] = "can you tell me who is teacher for physics?"
    return state


def rag_node(state: AgentState) -> AgentState:
    print("RAG node got:", state.get("user_query"))
    user_query = state["user_query"]

    # KnowlegeBase Concept
    
    retrieved_docs = retriever.get_relevant_documents(user_query)
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])

    # LLM Concept
    chain = llm_prompt | LLM
    response = chain.invoke(
        {
            "system_prompt": SYSTEM_PROMPT,
            "company_system_prompt": COMPANY_SYSTEM_PROMPT,
            "context": context,
            "user_query": user_query
         }
    )

    state["rag_output"] = response.content
    return state

from elevenlabs import ElevenLabs
import os

# Initialize client
client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))

def elevenlabs_node(state: AgentState) -> AgentState:
    rag_output = state.get("rag_output", "")
    print("ElevenLabs node got:", rag_output)

    if not rag_output:
        state["tts_output"] = None
        return state

    try:
        # Generate audio using new SDK
        response = client.text_to_speech.convert(
            voice_id="lbHkjRlsX8Rt31RbLmbq",  # Rachel's voice_id
            model_id="eleven_multilingual_v2",
            text=rag_output,
            
        )

        # Save MP3 file
        output_path = "tts_output.mp3"
        with open(output_path, "wb") as f:
            for chunk in response:
                f.write(chunk)

        state["tts_output"] = output_path
        print(f"✅ Saved TTS audio at: {output_path}")

    except Exception as e:
        print("❌ ElevenLabs TTS Error:", str(e))
        state["tts_output"] = None

    return state
