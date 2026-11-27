"""
Groq Qwen 3.6-27B KPSS Sınav Çözücü Ajanı - 2026 Standartları
Gelişmiş TDK ve Dil Bilgisi Odaklı Akıl Yürütme (Chain-of-Thought Scaffolding) & 429 Hata Toleransı
"""

import os
import re
import json
import time
import random
from typing import Dict, Any, Optional
import openai


class GroqKPSSSolver:
    """TDK ve ÖSYM Kurallarına Göre Yapılandırılmış KPSS Sınav Çözücüsü"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "qwen/qwen3.6-27b",
        temperature: float = 0.0,
        max_retries: int = 5,
        request_delay: float = 1.5
    ):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY ortam değişkeni veya api_key parametresi verilmelidir.")
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self.request_delay = request_delay
        
        self.client = openai.OpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=self.api_key,
            max_retries=0
        )

    def _extract_retry_after(self, error_msg: str) -> Optional[float]:
        match = re.search(r'(?:try again in|retry after|wait)\s+([\d\.]+)\s*s', error_msg, re.IGNORECASE)
        if match:
            try:
                return float(match.group(1)) + 0.5
            except ValueError:
                pass
        return None

    def solve_question(self, question_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Soruyu TDK kuralları çerçevesinde adım adım analiz ederek çözer.
        """
        if self.request_delay > 0:
            time.sleep(self.request_delay)

        options_text = "\n".join([f"{k}) {v}" for k, v in question_data["options"].items()])
        
        system_prompt = """Sen Türkiye'nin en deneyimli KPSS ve ÖSYM Türkçe öğretmenisin. 
Soruları çözerken aşağıdaki ÖSYM ve TDK standartlarını KESİNLİKLE dikkate al:

ÖNEMLİ TDK & ÖSYM DİL BİLGİSİ KURALLARI:
1. NOKTALAMA: 'hem... hem', 'ya... ya', 'ne... ne', 'gerek... gerek' gibi TEKRARLI BAĞLAÇLARIN arasına virgül veya noktalama işareti ASLA konmaz (örn: 'Hem ağlar hem gider' - virgül konursa noktalama yanlışıdır).
2. SES BİLGİSİ: 
   - Ünsüz düşmesi: ufak-cık -> ufacık, minik-cik -> minicik
   - Ünlü daralması: damla-yor -> damlıyor, başla-yor -> başlıyor, de-yor -> diyor
   - Ünlü türemesi: dar-cık -> daracık, az-cık -> azıcık, bir-cik -> biricik
   - Ünsüz benzeşmesi (sertleşme): ayak-da -> ayakta, yap-dı -> yaptı
3. SÖZCÜKTE YAPI: Basit (yalnızca çekim eki alan), Türemiş (yapım eki alan: fiil/isim yapım ekleri, fiilimsiler türemiştir), Birleşik.
4. YAZIM KURALLARI: Özel bayram ve kutlama günleri büyük harfle yazılır (Ramazan Bayramı).
5. CÜMLEDE ANLAM: Sözün derinine in, çeldiricilere dikkat et.

ANALİZ ADIMLARI:
- Adım 1: Soru kökünü ve verilen metni oku.
- Adım 2: Her seçeneği veya numaralandırılmış sözcüğü tek tek kurallara göre analiz et.
- Adım 3: Doğru şıkkı belirle ve EN SONDA şu formatta yaz:
CEVAP: [A/B/C/D/E]
"""

        user_prompt = f"""SORU {question_data['number']} - Alan: {question_data.get('type', 'Genel Yetenek')}
METİN / SORU:
{question_data['text']}

SEÇENEKLER:
{options_text}

Lütfen TDK kurallarına göre analiz ederek doğru seçeneği belirt."""

        attempt = 0
        last_error = None

        while attempt < self.max_retries:
            attempt += 1
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=self.temperature,
                    max_tokens=850,
                    timeout=45.0
                )

                raw_output = response.choices[0].message.content or ""
                
                thinking_process = ""
                final_content = raw_output
                
                think_match = re.search(r'<think>(.*?)</think>', raw_output, re.DOTALL)
                if think_match:
                    thinking_process = think_match.group(1).strip()
                    final_content = re.sub(r'<think>.*?</think>', '', raw_output, flags=re.DOTALL).strip()

                chosen_option = None
                ans_match = re.search(r'CEVAP\s*:\s*([A-E])', final_content, re.IGNORECASE)
                if ans_match:
                    chosen_option = ans_match.group(1).upper()
                else:
                    fb_match = re.search(r'(?:doğru\s+cevap|seçenek|şık|yanıt)\s*(?:ise|:|\s)\s*([A-E])', final_content, re.IGNORECASE)
                    if fb_match:
                        chosen_option = fb_match.group(1).upper()
                    else:
                        end_match = re.findall(r'\b([A-E])\b', final_content)
                        if end_match:
                            chosen_option = end_match[-1].upper()

                return {
                    "question_number": question_data["number"],
                    "model_answer": chosen_option,
                    "thinking": thinking_process,
                    "explanation": final_content,
                    "raw_response": raw_output,
                    "attempts": attempt
                }

            except openai.RateLimitError as e:
                last_error = e
                wait_time = self._extract_retry_after(str(e)) or ((2 ** attempt) + random.uniform(1.0, 2.5))
                print(f"\n   ⚠️ [HTTP 429 Rate Limit] {wait_time:.1f} sn bekleniyor (Deneme {attempt}/{self.max_retries})...")
                time.sleep(wait_time)

            except Exception as e:
                last_error = e
                wait_time = 2.0
                print(f"\n   ⚠️ [Hata: {str(e)[:60]}] {wait_time:.1f} sn bekleniyor...")
                time.sleep(wait_time)

        return {
            "question_number": question_data["number"],
            "model_answer": None,
            "error": str(last_error),
            "explanation": f"Hata: {str(last_error)}",
            "attempts": attempt
        }
