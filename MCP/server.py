"""
Model Context Protocol (MCP) Sunucusu - 2026 Standartları
JSON-RPC 2.0 / MCP spesifikasyonuna uygun araç sunucusu.
"""

import json
import sys
import os
import math
import urllib.parse
import urllib.request
import re
from datetime import datetime
from typing import Dict, Any, List, Optional, Callable

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

try:
    from bs4 import BeautifulSoup
    BS4_AVAILABLE = True
except ImportError:
    BS4_AVAILABLE = False


class MCPServer:
    """Model Context Protocol (MCP) Sunucu Uygulaması"""

    def __init__(self, name: str = "agents-denemeler-mcp-server", version: str = "1.0.0"):
        self.name = name
        self.version = version
        self._tools: Dict[str, Dict[str, Any]] = {}
        self._register_default_tools()

    def register_tool(self, name: str, description: str, input_schema: Dict[str, Any], func: Callable):
        """Yeni bir MCP aracı kaydeder."""
        self._tools[name] = {
            "name": name,
            "description": description,
            "inputSchema": input_schema,
            "handler": func
        }

    def list_tools(self) -> List[Dict[str, Any]]:
        """Mevcut tüm MCP araçlarının şemalarını döndürür."""
        return [
            {
                "name": tool["name"],
                "description": tool["description"],
                "inputSchema": tool["inputSchema"]
            }
            for tool in self._tools.values()
        ]

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """İsmi verilen aracı parametrelerle çalıştırır."""
        if name not in self._tools:
            return {
                "isError": True,
                "content": [{"type": "text", "text": f"Tool '{name}' bulunamadı."}]
            }

        try:
            handler = self._tools[name]["handler"]
            result = handler(**arguments) if arguments else handler()
            
            if isinstance(result, (dict, list)):
                content_text = json.dumps(result, ensure_ascii=False, indent=2)
            else:
                content_text = str(result)

            return {
                "isError": False,
                "content": [{"type": "text", "text": content_text}]
            }
        except Exception as e:
            return {
                "isError": True,
                "content": [{"type": "text", "text": f"Araç çalıştırma hatası ({name}): {str(e)}"}]
            }

    def handle_jsonrpc(self, request_str: str) -> str:
        """JSON-RPC 2.0 MCP isteklerini işler."""
        try:
            request = json.loads(request_str)
            req_id = request.get("id")
            method = request.get("method")
            params = request.get("params", {})

            if method == "initialize":
                response = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2026-07-28",
                        "serverInfo": {"name": self.name, "version": self.version},
                        "capabilities": {"tools": {}}
                    }
                }
            elif method == "tools/list":
                response = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"tools": self.list_tools()}
                }
            elif method == "tools/call":
                tool_name = params.get("name")
                tool_args = params.get("arguments", {})
                tool_result = self.call_tool(tool_name, tool_args)
                response = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": tool_result
                }
            else:
                response = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method '{method}' not found"}
                }
            return json.dumps(response, ensure_ascii=False)
        except Exception as e:
            return json.dumps({
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {str(e)}"}
            })

    # =========================================================================
    # Varsayılan Araçlar (Default MCP Tools)
    # =========================================================================

    def _register_default_tools(self):
        # 1. Web Search Tool
        self.register_tool(
            name="web_search",
            description="İnternette DuckDuckGo üzerinden güncel arama yapar ve özet sonuçları döndürür.",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Aranacak anahtar kelimeler veya soru"},
                    "max_results": {"type": "integer", "description": "Döndürülecek maksimum sonuç sayısı (varsayılan: 5)", "default": 5}
                },
                "required": ["query"]
            },
            func=self._tool_web_search
        )

        # 2. Webpage Scraper Tool
        self.register_tool(
            name="fetch_webpage",
            description="Verilen URL adresindeki web sayfasının metin içeriğini temizleyip çeker.",
            input_schema={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "İçeriği okunacak web sayfası URL'si"},
                    "max_chars": {"type": "integer", "description": "Maksimum karakter uzunluğu (varsayılan: 8000)", "default": 8000}
                },
                "required": ["url"]
            },
            func=self._tool_fetch_webpage
        )

        # 3. Weather Tool
        self.register_tool(
            name="get_weather",
            description="Belirtilen şehir için canlı hava durumu verilerini (sıcaklık, rüzgar hızı, hava durumu kodu) çeker.",
            input_schema={
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "Hava durumu öğrenilmek istenen şehir adı (örn: Istanbul, Ankara, London)"}
                },
                "required": ["city"]
            },
            func=self._tool_get_weather
        )

        # 4. Math Evaluation Tool
        self.register_tool(
            name="calculate_math",
            description="Matematiksel ve istatistiksel ifadeleri güvenli şekilde hesaplar.",
            input_schema={
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Hesaplanacak matematik ifadesi (örn: '(150 * 0.18) + 450' veya 'sqrt(144) + 12'"}
                },
                "required": ["expression"]
            },
            func=self._tool_calculate_math
        )

        # 5. System Time Tool
        self.register_tool(
            name="get_system_time",
            description="Sistemin güncel tarih, saat ve zaman dilimi bilgisini verir.",
            input_schema={
                "type": "object",
                "properties": {
                    "timezone_offset": {"type": "integer", "description": "UTC saat farkı (+3 için 3)", "default": 3}
                }
            },
            func=self._tool_get_system_time
        )

    # Tool Implementasyonları

    def _tool_web_search(self, query: str, max_results: int = 5) -> List[Dict[str, str]]:
        url = f"https://html.duckduckgo.com/html/?q={urllib.parse.quote(query)}"
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
        try:
            if REQUESTS_AVAILABLE:
                resp = requests.get(url, headers=headers, timeout=10)
                html_text = resp.text
            else:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=10) as response:
                    html_text = response.read().decode('utf-8', errors='ignore')

            if BS4_AVAILABLE:
                soup = BeautifulSoup(html_text, 'html.parser')
                results = []
                for result in soup.find_all('div', class_='result')[:max_results]:
                    title_tag = result.find('a', class_='result__a')
                    snippet_tag = result.find('a', class_='result__snippet')
                    if title_tag:
                        title = title_tag.get_text(strip=True)
                        link = title_tag.get('href', '')
                        snippet = snippet_tag.get_text(strip=True) if snippet_tag else ""
                        results.append({"title": title, "link": link, "snippet": snippet})
                return results if results else [{"title": "Sonuç bulunamadı", "snippet": f"'{query}' için sonuç bulunamadı."}]
            else:
                # Regex fallback
                titles = re.findall(r'<a class="result__a"[^>]*>(.*?)</a>', html_text)
                snippets = re.findall(r'<a class="result__snippet"[^>]*>(.*?)</a>', html_text)
                results = []
                for i in range(min(len(titles), max_results)):
                    clean_title = re.sub(r'<.*?>', '', titles[i]).strip()
                    clean_snippet = re.sub(r'<.*?>', '', snippets[i]).strip() if i < len(snippets) else ""
                    results.append({"title": clean_title, "link": "", "snippet": clean_snippet})
                return results if results else [{"title": "Sonuç", "snippet": f"'{query}' için arama tamamlandı."}]
        except Exception as e:
            return [{"title": "Arama Hatası", "snippet": str(e)}]

    def _tool_fetch_webpage(self, url: str, max_chars: int = 8000) -> Dict[str, str]:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
        try:
            if REQUESTS_AVAILABLE:
                resp = requests.get(url, headers=headers, timeout=10)
                html_text = resp.text
            else:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=10) as response:
                    html_text = response.read().decode('utf-8', errors='ignore')

            if BS4_AVAILABLE:
                soup = BeautifulSoup(html_text, 'html.parser')
                for s in soup(['script', 'style', 'nav', 'footer']):
                    s.decompose()
                text = ' '.join(soup.stripped_strings)
                title = soup.title.string if soup.title else ""
            else:
                title_match = re.search(r'<title>(.*?)</title>', html_text, re.IGNORECASE)
                title = title_match.group(1) if title_match else ""
                clean_html = re.sub(r'<(script|style).*?</\1>', '', html_text, flags=re.DOTALL | re.IGNORECASE)
                text = re.sub(r'<.*?>', ' ', clean_html)
                text = ' '.join(text.split())

            return {
                "url": url,
                "title": title or "",
                "content": text[:max_chars]
            }
        except Exception as e:
            return {"url": url, "title": "Hata", "content": f"Web sayfası alınamadı: {str(e)}"}

    def _tool_get_weather(self, city: str) -> Dict[str, Any]:
        try:
            geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={urllib.parse.quote(city)}&count=1&language=en&format=json"
            if REQUESTS_AVAILABLE:
                geo_resp = requests.get(geo_url, timeout=10).json()
            else:
                req = urllib.request.Request(geo_url, headers={"User-Agent": "MCP-Server/1.0"})
                with urllib.request.urlopen(req, timeout=10) as response:
                    geo_resp = json.loads(response.read().decode('utf-8'))

            if not geo_resp.get("results"):
                return {"error": f"'{city}' şehri bulunamadı."}
            
            loc = geo_resp["results"][0]
            lat, lon = loc["latitude"], loc["longitude"]
            country = loc.get("country", "")

            weather_url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true"
            if REQUESTS_AVAILABLE:
                w_resp = requests.get(weather_url, timeout=10).json()
            else:
                req = urllib.request.Request(weather_url, headers={"User-Agent": "MCP-Server/1.0"})
                with urllib.request.urlopen(req, timeout=10) as response:
                    w_resp = json.loads(response.read().decode('utf-8'))

            current = w_resp.get("current_weather", {})

            return {
                "city": loc.get("name", city),
                "country": country,
                "temperature_celsius": current.get("temperature"),
                "windspeed_kmh": current.get("windspeed"),
                "weathercode": current.get("weathercode"),
                "is_day": current.get("is_day")
            }
        except Exception as e:
            return {"error": f"Hava durumu alınamadı: {str(e)}"}

    def _tool_calculate_math(self, expression: str) -> Dict[str, Any]:
        allowed_names = {
            "sin": math.sin, "cos": math.cos, "tan": math.tan,
            "sqrt": math.sqrt, "log": math.log, "log10": math.log10,
            "exp": math.exp, "pow": math.pow, "pi": math.pi, "e": math.e,
            "abs": abs, "round": round
        }
        cleaned = expression.strip()
        result = eval(cleaned, {"__builtins__": {}}, allowed_names)
        return {
            "expression": expression,
            "result": result
        }

    def _tool_get_system_time(self, timezone_offset: int = 3) -> Dict[str, str]:
        now = datetime.now()
        return {
            "datetime": now.strftime("%Y-%m-%d %H:%M:%S"),
            "timezone": f"UTC+{timezone_offset}",
            "day": now.strftime("%A")
        }

    def run_stdio(self):
        """Stdio üzerinden gelen JSON-RPC satırlarını dinler."""
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            response = self.handle_jsonrpc(line)
            sys.stdout.write(response + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    server = MCPServer()
    if len(sys.argv) > 1 and sys.argv[1] == "--stdio":
        server.run_stdio()
    else:
        print("MCP Server Başlatıldı.")
        print("Kayıtlı Araçlar:")
        for t in server.list_tools():
            print(f" - {t['name']}: {t['description']}")
