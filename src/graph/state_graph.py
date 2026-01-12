import operator
from typing import Annotated, List, TypedDict, Literal, Union
import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_community.utilities import SQLDatabase
from langchain_community.tools.sql_database.tool import QuerySQLDataBaseTool
from langchain_core.messages import BaseMessage
from pydantic import BaseModel
from langgraph.graph import StateGraph, END
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer


load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DB_PATH = BASE_DIR / "data" / "nfl_stats.db"

DB_URI = f"sqlite:///{DB_PATH}"
if not DB_PATH.exists():
    print(f"⚠️ WARNING: Database not found at {DB_PATH}. Did you run ingest_stats.py?")

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
LLM_MODEL = "gpt-4o"

db = SQLDatabase.from_uri(DB_URI)
llm = ChatOpenAI(model=LLM_MODEL, temperature=0)
qdrant = QdrantClient(url=QDRANT_URL)
encoder = SentenceTransformer("all-MiniLM-L6-v2")


class AgentState(TypedDict):
    question: str
    messages: Annotated[List[BaseMessage], operator.add]
    sql_query: str
    sql_result: str
    context_docs: str
    final_answer: str


class RouteQuery(BaseModel):
    destination: Literal["sql_agent", "rag_agent"]


def get_content(msg_content: Union[str, List[Union[str, dict]]]) -> str:
    """Safely extracts string content from LLM response."""
    if isinstance(msg_content, str):
        return msg_content
    return " ".join(
        [
            c["text"] if isinstance(c, dict) and "text" in c else str(c)
            for c in msg_content
        ]
    )


def router_node(state: AgentState):
    question = state["question"].lower()

    # Give the LLM clear definitions of the "destinations"
    system_instructions = (
        "You are an expert NFL data router. "
        "Route to 'sql_agent' if the question requires specific numbers, yardage, "
        "player stats, scores, or week-by-week data from 2024. "
        "Route to 'rag_agent' if the question asks for player traits, strengths, "
        "weaknesses, or scouting opinions."
    )

    structured_llm = llm.with_structured_output(RouteQuery)
    decision = structured_llm.invoke(
        [
            {"role": "system", "content": system_instructions},
            {"role": "user", "content": f"Route this NFL query: {question}"},
        ]
    )

    if isinstance(decision, dict):
        return decision["destination"]
    return decision.destination


def sql_agent_node(state: AgentState) -> dict:
    question = state["question"]
    table_info = db.get_table_info()

    sql_prompt = f"Write SQLite for: {question}. Schema: {table_info}. Return ONLY SQL."

    raw_response = llm.invoke(sql_prompt).content
    generated_sql = (
        get_content(raw_response).strip().replace("```sql", "").replace("```", "")
    )

    try:
        run_query = QuerySQLDataBaseTool(db=db)
        result = run_query.invoke(generated_sql)
    except Exception as e:
        result = f"SQL Error: {str(e)}"

    return {"sql_query": generated_sql, "sql_result": str(result)}


def rag_agent_node(state: AgentState):
    """Retrieves qualitative scouting reports."""
    question = state["question"]
    vector = encoder.encode(question).tolist()

    results = qdrant.query_points(
        collection_name="scouting_reports", query=vector, limit=3, with_payload=True
    )

    context_text = "\n\n".join(
        [
            f"- {p.payload['player']}: {p.payload['report']}"
            for p in results.points
            if p.payload
        ]
    )

    return {"context_docs": context_text}


def synthesizer_node(state: AgentState) -> dict:
    question = state.get("question", "")
    sql_result = state.get("sql_result", "No statistical data retrieved.")
    context_docs = state.get("context_docs", "No scouting reports found.")

    system_prompt = (
        "You are an expert NFL Analyst. Your goal is to provide a concise, factual answer "
        "based ONLY on the provided context. Follow these rules:\n"
        "1. If SQL results are provided, use them for all numbers/stats.\n"
        "2. If Scouting reports are provided, use them for player traits and opinions.\n"
        "3. If the data is insufficient to answer the question, say: 'I don't have enough "
        "information in my database to answer that.'\n"
        "4. Do NOT mention 'SQL' or 'Vector' to the user; just give the analysis."
    )

    user_message = (
        f"QUESTION: {question}\n\n"
        f"--- VERIFIED DATA ---\n"
        f"STATISTICAL DATA: {sql_result}\n\n"
        f"SCOUTING REPORTS: {context_docs}\n"
        f"--- END DATA ---\n\n"
        f"FINAL ANSWER:"
    )

    response = llm.invoke(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]
    )

    final_response = get_content(response.content)
    return {"final_answer": final_response}


workflow = StateGraph(AgentState)


def entry_node(state: AgentState):
    return state


workflow.add_node("router_entry", entry_node)
workflow.add_node("sql_agent", sql_agent_node)
workflow.add_node("rag_agent", rag_agent_node)
workflow.add_node("synthesizer", synthesizer_node)

workflow.set_entry_point("router_entry")

workflow.add_conditional_edges(
    "router_entry", router_node, {"sql_agent": "sql_agent", "rag_agent": "rag_agent"}
)

workflow.add_edge("sql_agent", "synthesizer")
workflow.add_edge("rag_agent", "synthesizer")
workflow.add_edge("synthesizer", END)

app = workflow.compile()
