import streamlit as st
from typing import cast
from graph.state_graph import AgentState, app

st.title("🏈 NFL Analytics RAG Explorer")

query = st.text_input("Ask a question (stats or scouting):")

if query:
    initial_state = cast(AgentState, {"question": query, "messages": []})
    result = app.invoke(initial_state)

    st.subheader("Answer")
    st.write(result["final_answer"])

    if result.get("sql_query"):
        st.subheader("Generated SQL")
        st.code(result["sql_query"], language="sql")

    if result.get("context_data"):
        st.subheader("Retrieved Context")
        st.info(result["context_data"])
