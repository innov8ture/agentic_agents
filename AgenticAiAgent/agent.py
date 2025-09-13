from langgraph.graph import StateGraph, START, END
from utlis.agent_schema import AgentState
from utlis.nodes import deepgram_node, rag_node, elevenlabs_node

graph = StateGraph(AgentState)

graph.add_node("deepgram_node", deepgram_node)
graph.add_node("rag_node", rag_node)
graph.add_node("elevenlabs_node", elevenlabs_node)

graph.add_edge(START, "deepgram_node")
graph.add_edge("deepgram_node", "rag_node")
graph.add_edge("rag_node", "elevenlabs_node")
graph.add_edge("elevenlabs_node", END)

workflow = graph.compile()

result = workflow.invoke({})

print(result)
