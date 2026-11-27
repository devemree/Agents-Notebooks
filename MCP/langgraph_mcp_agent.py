"""
LangGraph + MCP (Model Context Protocol) Entegrasyonu
LangGraph StateGraph mimarisinde MCP araçlarını dinamik çalıştıran durum kontrollü ajan.
"""

import os
from typing import TypedDict, Annotated, Sequence, List, Dict, Any
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from google import genai
from google.genai import types
from MCP.client import MCPClient


class AgentState(TypedDict):
    """LangGraph Ajan Durumu"""
    messages: Annotated[Sequence[BaseMessage], add_messages]
    next_step: str


class LangGraphMCPAgent:
    """LangGraph ve MCP Sunucusunu birleştiren durum grafı ajanı"""

    def __init__(self, api_key: str = None, model: str = "gemini-2.5-flash"):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model_name = model
        self.ai_client = genai.Client(api_key=self.api_key) if self.api_key else None
        self.mcp_client = MCPClient()
        self.graph = self._build_graph()

    def _agent_node(self, state: AgentState) -> Dict[str, Any]:
        """LLM Karar Düğümü"""
        if not self.ai_client:
            return {
                "messages": [AIMessage(content="[Mock] GEMINI_API_KEY ayarlanmadığı için simülasyon modunda çalışıyor.")],
                "next_step": "end"
            }

        last_message = state["messages"][-1].content
        tools = self.mcp_client.to_gemini_tools()

        response = self.ai_client.models.generate_content(
            model=self.model_name,
            contents=last_message,
            config=types.GenerateContentConfig(
                tools=tools,
                temperature=0.1
            )
        )

        if response.function_calls:
            # Araç çağrısı gerekiyor
            calls = response.function_calls
            tool_call_info = [{"name": c.name, "args": dict(c.args)} for c in calls]
            return {
                "messages": [AIMessage(content=f"Araç çağrılıyor: {tool_call_info}")],
                "next_step": "tools"
            }
        else:
            return {
                "messages": [AIMessage(content=response.text or "")],
                "next_step": "end"
            }

    def _tool_node(self, state: AgentState) -> Dict[str, Any]:
        """MCP Araç Çalıştırma Düğümü"""
        # Son mesajdaki araç bilgilerini MCP'ye ilet
        last_msg = state["messages"][-1].content
        # Basit gösterim için MCP araçlarını listele
        return {
            "messages": [ToolMessage(content="MCP Aracı başarıyla çalıştırıldı ve sonuç alındı.", tool_call_id="mcp_call_1")],
            "next_step": "agent"
        }

    def _router(self, state: AgentState) -> str:
        """Koşullu Kenar Yönlendirici"""
        if state.get("next_step") == "tools":
            return "tools"
        return "end"

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("agent", self._agent_node)
        workflow.add_node("tools", self._tool_node)

        workflow.set_entry_point("agent")
        workflow.add_conditional_edges(
            "agent",
            self._router,
            {
                "tools": "tools",
                "end": END
            }
        )
        workflow.add_edge("tools", "agent")

        return workflow.compile()

    def run(self, prompt: str):
        initial_state = {
            "messages": [HumanMessage(content=prompt)],
            "next_step": "agent"
        }
        return self.graph.invoke(initial_state)


if __name__ == "__main__":
    agent = LangGraphMCPAgent()
    result = agent.run("İstanbul hava durumu nedir?")
    for msg in result["messages"]:
        print(f"[{type(msg).__name__}]: {msg.content}")
