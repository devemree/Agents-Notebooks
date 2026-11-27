# 🇹🇷 KPSS Sınav Çözücü & Model Başarı Ölçer (Groq & Qwen 3.6-27B)

Bu proje; **2021 KPSS Lisans Genel Yetenek & Genel Kültür** sınav sorularını ve resmi ÖSYM cevap anahtarını PDF üzerinden ayrıştırarak **Groq API** üzerindeki **`qwen/qwen3.6-27b`** modeline çözdürür ve doğruluk oranını ölçer.

---

## 🌟 Özellikler
* **ÖSYM PDF Parser:** Soru metinlerini, seçenekleri (A-E) ve son sayfadaki resmi cevap anahtarını otomatik okur.
* **Groq LPU Hızı:** Qwen 3.6-27B akıl yürütme (reasoning/thinking) modelini saniyeler içinde çalıştırır.
* **Metrik Değerlendirme:** Doğru, yanlış, boş, doğruluk yüzdesi (%) ve KPSS net puanını (4 yanlış 1 doğruyu götürür kuralı) hesaplar.
* **Raporlama:** Otomatik `evaluation_report.md` dosyası ve konsol tablosu üretir.

---

## 🚀 Çalıştırma

Terminalden (PowerShell veya CMD):

```powershell
$env:GROQ_API_KEY = "your_groq_api_key"
$env:KPSS_PDF_PATH = "path/to/2021_KPSS_Lisans_GYGK.pdf"

# İlk 10 soruyu çözdür ve değerlendir
python KPSS_Solver_Groq/main.py --limit 10

# Farklı bir soru sayısı veya modelle çalıştırmak için
python KPSS_Solver_Groq/main.py --limit 10 --model qwen/qwen3.6-27b
```

---

## 📂 Dosya Yapısı

```
KPSS_Solver_Groq/
├── pdf_parser.py          # PDF ve Cevap Anahtarı Ayrıştırıcı
├── solver.py              # Groq API Qwen 3.6-27B Sınav Çözücü
├── evaluator.py           # Metrik Hesaplayıcı & Markdown Rapor Üretici
├── main.py                # Ana Çalıştırıcı (CLI)
├── evaluation_report.md   # Üretilen Detaylı Başarı Raporu
└── README.md              # Dokümantasyon
```
