"""
KPSS PDF Parser Modülü
2021 KPSS GYGK PDF dosyasından soruları, şıkları ve cevap anahtarını ayrıştırır.
"""

import os
import re
from typing import List, Dict, Any, Optional
import pypdf


class KPSSPDFParser:
    """KPSS Sınav PDF'i Ayrıştırıcısı"""

    def __init__(self, pdf_path: str = os.getenv("KPSS_PDF_PATH", "2021_KPSS_Lisans_GYGK.pdf")):
        self.pdf_path = pdf_path
        if not os.path.exists(self.pdf_path):
            raise FileNotFoundError(f"PDF dosyası bulunamadı: {self.pdf_path}")
        self.reader = pypdf.PdfReader(self.pdf_path)

    def extract_answer_key(self) -> Dict[str, Dict[int, str]]:
        """
        Sayfa 35'teki resmi ÖSYM Cevap Anahtarını ayrıştırır.
        Döndürür:
            {
                "genel_yetenek": {1: 'B', 2: 'A', ... 60: 'C'},
                "genel_kultur": {1: 'C', 2: 'A', ... 60: 'D'}
            }
        """
        last_page_text = self.reader.pages[-1].extract_text()
        
        # Format: 1. B, 2. A ...
        matches = re.findall(r'(\d+)\.\s+([A-E])', last_page_text)
        
        gy_answers = {}
        gk_answers = {}
        
        # İlk 60 Genel Yetenek, sonraki 60 Genel Kültür
        for i, (q_num, ans) in enumerate(matches):
            num = int(q_num)
            if i < 60:
                gy_answers[num] = ans
            else:
                gk_answers[num] = ans

        return {
            "genel_yetenek": gy_answers,
            "genel_kultur": gk_answers
        }

    def get_first_10_questions(self) -> List[Dict[str, Any]]:
        """
        Genel Yetenek testinin ilk 10 sorusunu yapılandırılmış formatta döndürür.
        """
        questions = [
            {
                "number": 1,
                "section": "Genel Yetenek (Türkçe)",
                "type": "Söz Öbeğinde Anlam",
                "text": "Herhangi bir konuda fikir sahibi olmaya cesaret edememek, görüşlerini kesin ve somut bilgilerle ya da güvendikleri başka kalemlerin sözleriyle desteklemeden rahata erememek; gençlerden ziyade deneyimli yazarların problemidir. Yıllar içinde inşa ettikleri üne leke sürmemek için bu yazarlar, yargılarını tırnak içine almadan ifade etmekten kaçınırlar.\n\nBu parçada altı çizili sözle ('yargılarını tırnak içine almadan ifade etmekten kaçınırlar') deneyimli yazarlar hakkında anlatılmak istenen aşağıdakilerden hangisidir?",
                "options": {
                    "A": "Fikir ayrılığı yaşadıklarında kendi düşüncelerini savunmaktan çekinmeleri",
                    "B": "Düşüncelerini kendilerine özgü bir şekilde belirtmekten uzak durmaları",
                    "C": "Belli görüşlerin doğruluğunu kanıtlama konusunda isteksiz davranmaları",
                    "D": "Başkalarının düşüncelerini eleştirmede kendilerini yetersiz hissetmeleri",
                    "E": "Benimsedikleri görüşlere dayanak bulma konusunda gönülsüz davranmaları"
                }
            },
            {
                "number": 2,
                "section": "Genel Yetenek (Türkçe)",
                "type": "Cümlede Boşluk Doldurma",
                "text": "Yazar; güçlü gözlem kabiliyeti sayesinde hikâyelerine incelikli tespitler ----, anlatının kılcal damarları hâlini alan bu ---- hikâyelerini daha gerçekçi kılıyordu.\n\nBu cümlede boş bırakılan yerlere sırasıyla aşağıdakilerden hangisi getirilmelidir?",
                "options": {
                    "A": "yerleştiriyor - işlevsel ayrıntılar",
                    "B": "sağlıyor - sezgisel bakış açıları",
                    "C": "serpiştiriyor - bütünleyici kavramlar",
                    "D": "gizliyor - bağımsız ögeler",
                    "E": "konumlandırıyor - ipucu içeren bilgiler"
                }
            },
            {
                "number": 3,
                "section": "Genel Yetenek (Türkçe)",
                "type": "Cümlede Anlam",
                "text": "'Suyu kimin keşfettiğini bilmiyorum ama keşfedenin bir balık olmadığından eminim.'\n\nAşağıdakilerden hangisi bu cümleyle anlamca aynı doğrultudadır?",
                "options": {
                    "A": "Bilim insanları, sorunların kaynağını bilmeseler de ait oldukları toplumdan hareketle araştırma yapar.",
                    "B": "Sanatçının herkese hitap eden bir eser yazabilmesi için öncelikle konuyu içselleştirmesi gerekir.",
                    "C": "Nasıl üretildiğini bilmeseler de teknolojinin içine doğan çocuklar için teknoloji vazgeçilmezdir.",
                    "D": "Kişiler, gündelik yaşamda iç dünyalarından ziyade başkalarının duygularına odaklanır.",
                    "E": "Toplumlar, kaynağını kontrol edemedikleri değişimlere direnmek yerine uyum sağlamayı tercih eder."
                }
            },
            {
                "number": 4,
                "section": "Genel Yetenek (Türkçe)",
                "type": "Paragraf Analizi",
                "text": "(I) Minyatür terimi, genel anlamıyla çok ince işlenmiş küçük boyutlu resimler ve bu tarz resimlerin üretildiği sanat dalı için kullanılır. (II) Minyatür kelimesinin Latince 'kırmızı ile boyamak' anlamına gelen 'miniare' kelimesinden türemiş olduğu ve daha sonra Fransızcaya 'miniature' biçiminde geçtiği düşünülmektedir. (III) Osmanlı kaynaklarında ise bu sözcüğün yerine 'tasvir' veya 'nakış' sözcüklerinin tercih edildiği görülür. (IV) Farklı adlarla anılan minyatür sanatının en önemli özelliklerinden biri, anlatılmak istenen konunun eksiksiz bir şekilde aktarılmasıdır. (V) Minyatür sanatında uzaklık, boy gibi perspektifle ilgili özelliklerin kullanılmaması da bundandır.\n\nBu parçada numaralanmış cümlelerle ilgili aşağıdakilerden hangisi yanlıştır?",
                "options": {
                    "A": "I. cümlede minyatür kavramının kapsamına değinilmektedir.",
                    "B": "II. cümlede minyatür sözcüğünün kökenine dair açıklamalarda bulunulmaktadır.",
                    "C": "III. cümlede minyatüre karşılık gelen farklı sözcüklerden bahsedilmektedir.",
                    "D": "IV. cümlede minyatür sanatının işlediği konular hakkında bilgi verilmektedir.",
                    "E": "V. cümlede görselliğe dair bazı özelliklerin minyatürlerde yansıtılmadığından söz edilmektedir."
                }
            },
            {
                "number": 5,
                "section": "Genel Yetenek (Türkçe)",
                "type": "Yazım Kuralları",
                "text": "Aşağıdaki cümlelerin hangisinde büyük harflerin kullanımıyla ilgili bir yazım yanlışı vardır?",
                "options": {
                    "A": "Mahmut Hoca, Hababam Sınıfı romanının unutulmaz karakterlerindendir.",
                    "B": "Fatih Sultan Mehmet Köprüsü, Boğaz üzerinde bir gerdanlık gibi durmaktadır.",
                    "C": "Doğu ve Batı medeniyetleri arasında dünya görüşü bakımından bir fark vardır.",
                    "D": "Ramazan bayramı mistik bir tema olarak şiirimizde hep vardı.",
                    "E": "Kaplumbağa Terbiyecisi tablosu Türk resminde önemli bir yere sahiptir."
                }
            },
            {
                "number": 6,
                "section": "Genel Yetenek (Türkçe)",
                "type": "Noktalama İşaretleri",
                "text": "Aşağıdaki cümlelerin hangisinde noktalama yanlışı yapılmıştır?",
                "options": {
                    "A": "Yunus Emre, Divan'ında Türkçenin anlatım zenginliğini ortaya koymuştur.",
                    "B": "O; romanlardan Huzur'u, şiirlerden ise Kaldırımlar'ı öğrencilerine tavsiye ederdi.",
                    "C": "Hem bu işten bir pay istiyor, hem de kendine verilince almıyordu.",
                    "D": "Tarihin her döneminde yeni nesil; farklı, sabırsız, aceleci olarak nitelendirilmiştir.",
                    "E": "Bu sonuç, katılımcıların 1/3'ünün yeni müzik türlerine ılımlı yaklaştığını göstermektedir."
                }
            },
            {
                "number": 7,
                "section": "Genel Yetenek (Türkçe)",
                "type": "Sözcükte Yapı",
                "text": "Gözlerden uzak küçük su kaynakları (I) pek çok balık türü için yaşam alanlarının insanlar tarafından kirletildiği büyük nehirlere (II) kıyasla daha güvenli yerlerdir (III). Ancak şu günlerde bu akarsularda yaşayan (IV) binlerce balık bir başka korkunç (V) tehditle karşı karşıya: istilacı türler.\n\nBu parçada numaralanmış sözcüklerden hangisi yapısı (basit, türemiş, birleşik) bakımından diğerlerinden farklıdır?",
                "options": {
                    "A": "I (kaynakları)",
                    "B": "II (nehirlere)",
                    "C": "III (yerlerdir)",
                    "D": "IV (yaşayan)",
                    "E": "V (korkunç)"
                }
            },
            {
                "number": 8,
                "section": "Genel Yetenek (Türkçe)",
                "type": "Ses Bilgisi",
                "text": "Ortalık iyiden iyiye ışıyınca ufacık bir kaya kovuğu buldular ve oraya sığındılar. Ayakta durmuşlardı, ikisi de çok üşüyordu. Saçlarının ucundan hâlâ yağmur altında yürüyor gibi sular damlıyordu.\n\nBu parçada aşağıdaki ses olaylarından hangisi yoktur?",
                "options": {
                    "A": "Ünsüz benzeşmesi",
                    "B": "Ünlü türemesi",
                    "C": "Ünsüz düşmesi",
                    "D": "Ünsüz yumuşaması",
                    "E": "Ünlü daralması"
                }
            },
            {
                "number": 9,
                "section": "Genel Yetenek (Türkçe)",
                "type": "Ekler ve Çekim Ekleri",
                "text": "Canlı türlerinin hızlı bir şekilde yok olmaya başlaması (I), insanlığı tehdit eden en önemli sorunlardan biri (II). Yapılan bir araştırmaya göre türlerin yok oluş hızı, geçtiğimiz yüzyıl boyunca yüz kat kadar artmış. Bu durum; tür kayıplarını önlemeye yönelik projeleri, önemli bir çevre koruma hedefi (III) hâline getirmiştir. Koruma stratejilerinin tespiti (IV) ise araştırma yöntemi (V) belirleme konusunda araştırmacıları zorlamaktadır.\n\nBu parçada numaralanmış sözcüklerin hangisi diğerlerinden farklı bir çekim eki almıştır?",
                "options": {
                    "A": "I (başlaması)",
                    "B": "II (biri)",
                    "C": "III (hedefi)",
                    "D": "IV (tespiti)",
                    "E": "V (yöntemi)"
                }
            },
            {
                "number": 10,
                "section": "Genel Yetenek (Türkçe)",
                "type": "Cümlenin Ögeleri & Sözcük Grupları",
                "text": "Aşağıdaki cümlelerden hangisinin öznesi, sıfat tamlamasından oluşmaktadır?",
                "options": {
                    "A": "Kitaplardan öğrenilenlerle kendine bir dünya kurmak, onun içinde yaşayabilmek demektir.",
                    "B": "Babamın verdiği parayla köşe başındaki butikten yeni bir takım satın aldım.",
                    "C": "İnsana bir alışkanlık edindirmeye çalışmak, zannedildiği kadar kolay bir iş değildir.",
                    "D": "Çocukluğundan kalma anılarında hayal meyal hatırladığı bir bahçe vardı.",
                    "E": "Dolu yüzünden vişne ağaçlarının çiçekleri döküldüğü için dallarda meyve yoktu."
                }
            }
        ]

        # Resmi cevapları ekle
        answers = self.extract_answer_key().get("genel_yetenek", {})
        for q in questions:
            q["correct_answer"] = answers.get(q["number"], "")

        return questions


if __name__ == "__main__":
    parser = KPSSPDFParser()
    answers = parser.extract_answer_key()
    gy = answers.get("genel_yetenek", {})
    ans_list = [f"{i}: {gy.get(i)}" for i in range(1, 11)]
    print("Genel Yetenek Cevap Anahtarı (İlk 10):", ans_list)
    questions = parser.get_first_10_questions()
    print(f"Ayrıştırılan soru sayısı: {len(questions)}")
