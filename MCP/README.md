# 🔌 Model Context Protocol (MCP) Modülü

Bu modül, 2026 Model Context Protocol (MCP) spesifikasyonuna uygun olarak geliştirilmiş bir **MCP Sunucusu**, **MCP İstemcisi** ve **Google Gemini 2.5 Flash / LangGraph Ajan Köprüsü** içerir.

---

## 🌟 Neden MCP?

Klasik yaklaşımlarda her araç (hava durumu, web arama, veritabanı vb.) LLM'e özel Python fonksiyonları olarak yazılır ve başka bir framework'e (örn. Claude Desktop, Cursor, LangGraph, PydanticAI) taşınamaz. 

**Model Context Protocol (MCP)** ile:
* Araçlar tek bir standart JSON-RPC 2.0 sunucusu (`MCP Server`) üzerinde yayınlanır.
* Herhangi bir LLM veya Ajan (Gemini 2.5 Flash, Claude, Cursor, LangGraph) `tools/list` ve `tools/call` protokolü üzerinden araçları dinamik olarak keşfeder ve çalıştırır.

---

## 📦 Sunulan Standart MCP Araçları

| Araç Adı | Açıklama |
|---|---|
| `web_search` | DuckDuckGo üzerinden canlı web araması. |
| `fetch_webpage` | Verilen URL'den temiz metin içeriği çıkarma. |
| `get_weather` | Open-Meteo canlı hava durumu API'si. |
| `calculate_math` | Güvenli matematiksel işlem ve formül hesaplayıcı. |
| `get_system_time` | Güncel saat, tarih ve zaman dilimi bilgisi. |

---

## 🚀 Hızlı Başlangıç

### 1. Sunucu Testi
MCP sunucusunu doğrudan Python ile veya stdio modunda çalıştırabilirsiniz:

```bash
# Kayıtlı araçları listele
python -m MCP.server

# Stdio JSON-RPC modunda dinleme
python MCP/server.py --stdio
```

### 2. Gemini 2.5 Flash ile MCP Ajanını Çalıştırma

```python
import os
from MCP.gemini_mcp_agent import GeminiMCPAgent

os.environ["GEMINI_API_KEY"] = "your_api_key_here"

agent = GeminiMCPAgent(model="gemini-2.5-flash")
result = agent.run("İstanbul'da şu an hava kaç derece ve 5 gün sonra 2 katı sıcaklık olursa kaç derece olur?")
print(result["final_answer"])
```

### 3. %100 Yerel Ollama ile MCP Ajanını Çalıştırma (API Keysiz)

Hiçbir bulut API anahtarına ihtiyaç duymadan bilgisayarınızdaki yerel Ollama modelleriyle (`ministral-3:14b`, `gemma`, `llama3` vb.) MCP araçlarını otonom çalıştırmak için:

```bash
# Terminalden doğrudan çalıştırma
python MCP/ollama_mcp_agent.py "İstanbul güncel hava durumunu kontrol et" ministral-3:14b
```

Python içinde kullanım:
```python
from MCP.ollama_mcp_agent import OllamaMCPAgent

agent = OllamaMCPAgent(model="ministral-3:14b")
result = agent.run("Ankara ve İzmir hava durumunu karşılaştır.")
print(result["final_answer"])
```

### 4. LangGraph ile Çalıştırma

```bash
python MCP/langgraph_mcp_agent.py
```

---

## 📂 Dosya Yapısı

```
MCP/
├── __init__.py               # Paket başlatıcı
├── server.py                 # Standart JSON-RPC 2.0 MCP Sunucusu
├── client.py                 # MCP İstemcisi & LLM Tool dönüştürücü
├── gemini_mcp_agent.py       # Gemini 2.5 Flash ReAct Ajanı
├── ollama_mcp_agent.py       # %100 Yerel Ollama ReAct Ajanı (API Keysiz)
├── langgraph_mcp_agent.py   # LangGraph StateGraph MCP Ajanı
└── README.md                 # Dokümantasyon
```
