"""
Google Gemini 2.5 Flash + MCP (Model Context Protocol) Otonom Ajanı
MCP araçlarını dinamik olarak keşfedip ReAct döngüsüyle çalıştıran modern 2026 ajanı.
"""

import os
import sys
from typing import List, Dict, Any, Optional
from google import genai
from google.genai import types

try:
    from MCP.client import MCPClient
except ImportError:
    from client import MCPClient


class GeminiMCPAgent:
    """Gemini 2.5 Flash destekli Model Context Protocol Ajanı"""

    def __init__(self, api_key: Optional[str] = None, model: str = "gemini-2.5-flash", mcp_client: Optional[MCPClient] = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY environment variable veya parametre olarak verilmelidir.")
        
        self.model_name = model
        self.ai_client = genai.Client(api_key=self.api_key)
        self.mcp_client = mcp_client or MCPClient()
        self.tools = self.mcp_client.to_gemini_tools()

    def run(self, prompt: str, max_turns: int = 5, verbose: bool = True) -> Dict[str, Any]:
        """
        Kullanıcı isteğini işler, MCP araçlarını gerektikçe çağırır ve nihai sonucu üretir.
        """
        if verbose:
            print(f"\n🧠 [Gemini {self.model_name} + MCP] Görev Başlatıldı:")
            print(f"👉 Kullanıcı İstemi: {prompt}\n")

        chat = self.ai_client.chats.create(
            model=self.model_name,
            config=types.GenerateContentConfig(
                tools=self.tools,
                temperature=0.2
            )
        )

        turn = 0
        execution_trace = []
        user_message = prompt

        while turn < max_turns:
            turn += 1
            if verbose:
                print(f"--- [Döngü Adımı {turn}] ---")

            response = chat.send_message(user_message)
            
            # Modelin araç çağrısı yapıp yapmadığını kontrol et
            function_calls = []
            if response.function_calls:
                function_calls = response.function_calls

            if not function_calls:
                # Model nihai metin yanıtını üretti
                final_text = response.text or ""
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
            tool_responses = []
            for call in function_calls:
                fn_name = call.name
                fn_args = dict(call.args) if call.args else {}
                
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

                # FunctionResponse objesi oluştur
                tool_responses.append(
                    types.Part.from_function_response(
                        name=fn_name,
                        response={"result": tool_output}
                    )
                )

            # Sonuçları modele geri besle
            user_message = tool_responses

        return {
            "success": False,
            "error": "Maksimum döngü sınırına ulaşıldı.",
            "trace": execution_trace
        }


if __name__ == "__main__":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("⚠️ GEMINI_API_KEY ortam değişkeni ayarlı değil.")
        print("Kullanım: $env:GEMINI_API_KEY='keyiniz'; python gemini_mcp_agent.py \"sorunuz\"")
        print("\nMCP Araç Testi (API Keysiz):")
        mcp = MCPClient()
        print("Kayıtlı Araçlar:", [t['name'] for t in mcp.get_tools()])
        print("Hava Durumu Örneği:", mcp.call_tool("get_weather", {"city": "Istanbul"}))
        sys.exit(0)

    prompt = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "Ankara ve Izmir güncel hava durumunu kontrol et, sıcaklık farkını calculate_math ile hesapla."
    agent = GeminiMCPAgent(api_key=api_key, model="gemini-2.5-flash")
    result = agent.run(prompt, verbose=True)
    print("\n--- NİHAİ CEVAP ---")
    print(result.get("final_answer"))
