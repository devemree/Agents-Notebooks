"""
KPSS Sınav Çözücü ve Başarı Ölçer - Ana Çalıştırıcı (Main)
2021 KPSS GYGK PDF sınavını Groq üzerinde qwen/qwen3.6-27b ile çözer ve doğrular.
"""

import os
import sys
import io
import argparse

# UTF-8 terminal çıktısı ayarı
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

try:
    from pdf_parser import KPSSPDFParser
    from solver import GroqKPSSSolver
    from evaluator import KPSSEvaluator
except ImportError:
    from KPSS_Solver_Groq.pdf_parser import KPSSPDFParser
    from KPSS_Solver_Groq.solver import GroqKPSSSolver
    from KPSS_Solver_Groq.evaluator import KPSSEvaluator


def run_kpss_benchmark(
    pdf_path: str = os.getenv("KPSS_PDF_PATH", "2021_KPSS_Lisans_GYGK.pdf"),
    api_key: str | None = None,
    model: str = "qwen/qwen3.6-27b",
    limit: int = 10,
    delay: float = 1.2,
    retries: int = 5
):
    print("=" * 70)
    print("🇹🇷  2021 KPSS LİSANS GENEL YETENEK SINAV ÇÖZÜCÜ & BAŞARI ÖLÇER")
    print(f"🤖  Model: {model} (Groq LPU)")
    print(f"📄  PDF Dosyası: {pdf_path}")
    print(f"🎯  Çözülecek Soru Sayısı: İlk {limit} Soru")
    print(f"⏱️  Hız Sınırı Koruması (Delay): {delay} sn | Yeniden Deneme (Max Retries): {retries}")
    print("=" * 70)

    # 1. PDF'i Ayrıştır
    print("\n📂 [1/3] PDF ve Resmi Cevap Anahtarı Ayrıştırılıyor...")
    parser = KPSSPDFParser(pdf_path=pdf_path)
    questions = parser.get_first_10_questions()[:limit]
    print(f"✅ {len(questions)} adet soru ve resmi cevap anahtarı başarıyla yüklendi.")

    # 2. Soruları Groq Qwen Modeli ile Çöz
    print(f"\n🧠 [2/3] Sorular {model} ile Groq üzerinde çözülüyor...\n")
    solver = GroqKPSSSolver(
        api_key=api_key,
        model=model,
        request_delay=delay,
        max_retries=retries
    )
    
    solved_questions = []
    for i, q in enumerate(questions, 1):
        print(f"  ⚡ [{i}/{len(questions)}] Soru {q['number']} çözülüyor ({q.get('type')})...", end="", flush=True)
        result = solver.solve_question(q)
        q_data = {**q, **result}
        solved_questions.append(q_data)
        
        # Anlık durum
        status_sym = "✅" if result.get("model_answer") == q.get("correct_answer") else "❌"
        attempts_info = f" (Deneme: {result.get('attempts', 1)})" if result.get('attempts', 1) > 1 else ""
        print(f" -> Model: [{result.get('model_answer')}] | ÖSYM: [{q.get('correct_answer')}] {status_sym}{attempts_info}")

    # 3. Değerlendirme ve Raporlama
    print("\n📊 [3/3] Sonuçlar değerlendiriliyor ve başarı raporu oluşturuluyor...")
    evaluator = KPSSEvaluator()
    evaluation = evaluator.evaluate(solved_questions)

    # Konsol Özeti
    print("\n" + "=" * 70)
    print("🏆  SINAV DEĞERLENDİRME SONUÇLARI")
    print("=" * 70)
    print(f"  Toplam Soru       : {evaluation['total_questions']}")
    print(f"  Doğru Sayısı      : {evaluation['correct_count']} ✅")
    print(f"  Yanlış Sayısı     : {evaluation['incorrect_count']} ❌")
    print(f"  Boş Sayısı        : {evaluation['empty_count']} ⚪")
    print(f"  BAŞARI ORANI      : %{evaluation['accuracy_percent']}")
    print(f"  KPSS NET PUANI    : {evaluation['kpss_net_score']} Net")
    print("-" * 70)
    print(f"{'No':<6} | {'Konu':<28} | {'Model':<6} | {'ÖSYM':<6} | {'Durum':<8}")
    print("-" * 70)
    for d in evaluation["details"]:
        print(f"Soru {d['number']:<2} | {d['type']:<28} | {d['model_answer']:<6} | {d['correct_answer']:<6} | {d['status']:<8}")
    print("=" * 70)

    # Markdown Raporunu Kaydet
    report_md = evaluator.generate_markdown_report(evaluation, model_name=model)
    report_path = os.path.join(os.path.dirname(__file__), "evaluation_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_md)
    print(f"\n📄 Detaylı Markdown başarı raporu kaydedildi: {report_path}\n")

    return evaluation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="KPSS Sınav Çözücü")
    parser.add_argument("--limit", type=int, default=10, help="Çözülecek soru sayısı")
    parser.add_argument("--model", type=str, default="qwen/qwen3.6-27b", help="Groq Model adı")
    parser.add_argument("--delay", type=float, default=1.2, help="İstekler arası bekleme süresi (saniye)")
    parser.add_argument("--retries", type=int, default=5, help="429/Hata durumunda maksimum yeniden deneme sayısı")
    args = parser.parse_args()

    run_kpss_benchmark(
        limit=args.limit,
        model=args.model,
        delay=args.delay,
        retries=args.retries
    )
