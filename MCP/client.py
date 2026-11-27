"""
Model Context Protocol (MCP) İstemcisi (Client) - 2026 Standartları
MCP Sunucusuna bağlanıp araçları keşfeder, çalıştırır ve LLM formatlarına dönüştürür.
"""

import json
from typing import Dict, Any, List, Optional
from google.genai import types

try:
    from MCP.server import MCPServer
except ImportError:
    from server import MCPServer


class MCPClient:
    """Model Context Protocol (MCP) İstemcisi"""

    def __init__(self, server: Optional[MCPServer] = None):
        """
        Doğrudan MCPServer örneğiyle veya JSON-RPC arayüzüyle başlatılır.
        """
        self.server = server or MCPServer()
        self._cached_tools: List[Dict[str, Any]] = []
        self.refresh_tools()

    def refresh_tools(self) -> List[Dict[str, Any]]:
        """Sunucudaki güncel araç listesini çeker ve önbelleğe alır."""
        self._cached_tools = self.server.list_tools()
        return self._cached_tools

    def get_tools(self) -> List[Dict[str, Any]]:
        """Mevcut araç listesini döndürür."""
        if not self._cached_tools:
            self.refresh_tools()
        return self._cached_tools

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> str:
        """Sunucu üzerindeki bir aracı çağırır ve sonucu metin olarak döndürür."""
        response = self.server.call_tool(name, arguments)
        if response.get("isError"):
            error_msg = response.get("content", [{}])[0].get("text", "Bilinmeyen hata")
            return f"❌ [MCP Error]: {error_msg}"
        
        contents = response.get("content", [])
        if contents:
            return contents[0].get("text", "")
        return ""

    def to_gemini_tools(self) -> List[types.Tool]:
        """
        MCP Tool şemalarını Google GenAI (Gemini 2.5 / 3.x) SDK'sının anlayacağı
        types.Tool(function_declarations=[...]) formatına dönüştürür.
        """
        function_declarations = []
        for tool in self.get_tools():
            schema = tool.get("inputSchema", {})
            # Gemini FunctionDeclaration oluşturma
            decl = types.FunctionDeclaration(
                name=tool["name"],
                description=tool["description"],
                parameters=schema
            )
            function_declarations.append(decl)

        return [types.Tool(function_declarations=function_declarations)]
