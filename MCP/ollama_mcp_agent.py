"""
Yerel Ollama + MCP (Model Context Protocol) Otonom Ajanı - 2026 Standartları
Hiçbir harici API anahtarına ihtiyaç duymadan, %100 yerel LLM (Ollama) ile çalışan MCP Ajanı.
"""

import os
import sys
import json
import urllib.request
from typing import List, Dict, Any, Optional

try:
    from MCP.client import MCPClient
except ImportError:
    from client import MCPClient


class OllamaMCPAgent:
    """Yerel Ollama modelleriyle çalışan Model Context Protocol Ajanı"""

    def __init__(
        self,
        model: str = "ministral-3:14b",
        base_url: str = "http://localhost:11434",
        mcp_client: Optional[MCPClient] = None
    ):
        self.model_name = model
        self.base_url = base_url.rstrip('/')
        self.mcp_client = mcp_client or MCPClient()

    def _get_ollama_tools(self) -> List[Dict[str, Any]]:
        """MCP araçlarını Ollama standart fonksiyon şemasına dönüştürür."""
        tools = []
        for t in self.mcp_client.get_tools():
            tools.append({
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["inputSchema"]
                }
            })
        return tools

    def run(self, prompt: str, max_turns: int = 5, verbose: bool = True) -> Dict[str, Any]:
        """
        Kullanıcı istemini yerel Ollama modeline iletir, araç çağrılarını MCP üzerinden çözer.
        """
        if verbose:
            print(f"\n🏠 [Yerel Ollama ({self.model_name}) + MCP] Görev Başlatıldı:")
            print(f"👉 Kullanıcı İstemi: {prompt}\n")

        messages = [{"role": "user", "content": prompt}]
        tools = self._get_ollama_tools()
        turn = 0
        execution_trace = []

        while turn < max_turns:
            turn += 1
            if verbose:
                print(f"--- [Döngü Adımı {turn}] ---")

            req_body = {
                "model": self.model_name,
                "messages": messages,
                "tools": tools,
                "stream": False
            }

            req = urllib.request.Request(
                f"{self.base_url}/api/chat",
                data=json.dumps(req_body).encode('utf-8'),
                headers={"Content-Type": "application/json"}
            )

            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    resp_data = json.loads(resp.read().decode('utf-8'))
            except Exception as e:
                return {
                    "success": False,
                    "error": f"Ollama bağlantı hatası: {str(e)}",
                    "trace": execution_trace
                }

            msg = resp_data.get("message", {})
            messages.append(msg)

            tool_calls = msg.get("tool_calls", [])
            content = msg.get("content", "")

            # Fallback: Eğer model tool_calls yerine metin içinde [ARGS] veya JSON döndürdüyse
            if not tool_calls and content:
                import re
                match = re.search(r'(\w+)\[ARGS\](\{.*?\})', content, re.DOTALL)
                if match:
                    t_name = match.group(1).strip()
                    try:
                        t_args = json.loads(match.group(2))
                        tool_calls = [{"function": {"name": t_name, "arguments": t_args}}]
                    except:
                        pass

            if not tool_calls:
                # Nihai metin cevabı
                final_text = content
                if verbose:
                    print(f"✅ Nihai Cevap:\n{final_text}\n")
                return {
                    "success": True,
                    "model": self.model_name,
                    "turns": turn,
                    "final_answer": final_text,
                    "trace": execution_trace
                }

            # Araç çağrılarını MCP üzerinden çalıştır
            for call in tool_calls:
                fn = call.get("function", {})
                fn_name = fn.get("name")
                fn_args = fn.get("arguments", {})

                if verbose:
                    print(f"⚡ [MCP Tool Çağrısı]: {fn_name}({fn_args})")

                tool_output = self.mcp_client.call_tool(fn_name, fn_args)

                if verbose:
                    preview = tool_output[:300] + "..." if len(tool_output) > 300 else tool_output
                    print(f"📥 [MCP Sonuç]: {preview}")

                execution_trace.append({
                    "turn": turn,
                    "tool": fn_name,
                    "args": fn_args,
                    "output": tool_output
                })

                # Sonucu mesaja ekle
                messages.append({
                    "role": "tool",
                    "content": tool_output
                })

        return {
            "success": False,
            "error": "Maksimum döngü sınırına ulaşıldı.",
            "trace": execution_trace
        }


if __name__ == "__main__":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

    model = sys.argv[2] if len(sys.argv) > 2 else "ministral-3:14b"
    prompt = sys.argv[1] if len(sys.argv) > 1 else "İstanbul güncel hava durumunu kontrol et ve şu anki sistem saatini al."

    print(f"Yerel Model: {model}")
    agent = OllamaMCPAgent(model=model)
    result = agent.run(prompt, verbose=True)
    print("\n--- NİHAİ CEVAP ---")
    print(result.get("final_answer"))
