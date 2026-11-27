"""
KPSS Başarı Ölçer ve Değerlendirici Modülü
Modelin verdiği cevapları resmi ÖSYM cevap anahtarı ile kıyaslayıp detaylı metrikler üretir.
"""

from typing import List, Dict, Any


class KPSSEvaluator:
    """KPSS Sınav Değerlendiricisi ve Metrik Hesaplayıcı"""

    def evaluate(self, solved_questions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Çözülen soruları değerlendirir.
        """
        total = len(solved_questions)
        correct_count = 0
        incorrect_count = 0
        empty_count = 0

        details = []

        for item in solved_questions:
            q_num = item["number"]
            q_type = item.get("type", "Bilinmiyor")
            model_ans = item.get("model_answer")
            correct_ans = item.get("correct_answer")

            is_correct = False
            status = "EMPTY"

            if not model_ans:
                empty_count += 1
                status = "BOŞ"
            elif model_ans.upper() == correct_ans.upper():
                correct_count += 1
                is_correct = True
                status = "DOĞRU"
            else:
                incorrect_count += 1
                status = "YANLIŞ"

            details.append({
                "number": q_num,
                "type": q_type,
                "model_answer": model_ans or "Yok",
                "correct_answer": correct_ans,
                "is_correct": is_correct,
                "status": status,
                "explanation": item.get("explanation", "")
            })

        accuracy = (correct_count / total * 100) if total > 0 else 0.0
        # KPSS Net kuralı: 4 yanlış 1 doğruyu götürür
        net_score = max(0.0, correct_count - (incorrect_count * 0.25))

        return {
            "total_questions": total,
            "correct_count": correct_count,
            "incorrect_count": incorrect_count,
            "empty_count": empty_count,
            "accuracy_percent": round(accuracy, 2),
            "kpss_net_score": round(net_score, 2),
            "details": details
        }

    def generate_markdown_report(self, evaluation: Dict[str, Any], model_name: str) -> str:
        """Markdown formatında detaylı sınav değerlendirme raporu üretir."""
        md = f"""# 📊 2021 KPSS Lisans Sınavı - Model Başarı Raporu

**Test Edilen Model:** `{model_name}`  
**Altyapı:** Groq LPU Cloud  
**Soru Havuzu:** Genel Yetenek (Türkçe Bölümü - İlk {evaluation['total_questions']} Soru)  

---

## 🎯 Genel Performans Özeti

| Metrik | Değer |
|---|---|
| **Toplam Soru** | **{evaluation['total_questions']}** |
| **Doğru Sayısı** | **{evaluation['correct_count']}** ✅ |
| **Yanlış Sayısı** | **{evaluation['incorrect_count']}** ❌ |
| **Boş Sayısı** | **{evaluation['empty_count']}** ⚪ |
| **Başarı / Doğruluk Oranı** | **%{evaluation['accuracy_percent']}** |
| **KPSS Net Puanı (4 Yanlış 1 Doğru)** | **{evaluation['kpss_net_score']} Net** |

---

## 📝 Soru Bazlı Detaylı Analiz Tablosu

| Soru No | Konu / Alan | Modelin Cevabı | Doğru Cevap | Durum |
|:---:|:---|:---:|:---:|:---:|
"""
        for d in evaluation["details"]:
            status_icon = "✅ DOĞRU" if d["is_correct"] else ("❌ YANLIŞ" if d["status"] == "YANLIŞ" else "⚪ BOŞ")
            md += f"| **Soru {d['number']}** | {d['type']} | `{d['model_answer']}` | `{d['correct_answer']}` | {status_icon} |\n"

        md += "\n---\n\n## 🔍 Soru Gerekçeleri ve Akıl Yürütme Detayları\n\n"
        for d in evaluation["details"]:
            status_badge = "✅ DOĞRU" if d["is_correct"] else "❌ YANLIŞ"
            md += f"### Soru {d['number']} ({d['type']}) - {status_badge}\n"
            md += f"- **Modelin Seçimi:** `{d['model_answer']}`\n"
            md += f"- **ÖSYM Resmi Cevap:** `{d['correct_answer']}`\n"
            md += f"- **Modelin Açıklaması:**\n\n{d['explanation']}\n\n---\n"

        return md
