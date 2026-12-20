# ARES – YOLO Manuel Etiketleyici

## Kurulum (kaynak koddan)
pip install -r requirements.txt
python main.py

## Klasör yapısı (YOLO standardı)
dataset/
├── images/     ← görseller
├── labels/     ← .txt etiketleri (otomatik oluşur)
└── classes.txt ← bir satırda bir sınıf adı (sıra = class id)

## Kısayollar
| Tuş | İşlev |
|---|---|
| Ctrl+O | Görsel klasörü aç |
| A / ← , D / → | Önceki / sonraki görsel |
| N | Sonraki etiketsiz görsel |
| 1–9 | Aktif sınıfı seç (seçili kutu varsa ona uygula) |
| Sol sürükle (boş alan) | Yeni kutu çiz |
| Kutu içi sürükle | Kutuyu taşı |
| Köşe sürükle | Boyutlandır |
| Sağ tık (kutu üstünde) | Kutuyu sil |
| Sağ / orta sürükle (boş) | Görseli kaydır |
| Mouse tekerleği | Yakınlaştır / uzaklaştır |
| Delete / Backspace | Seçili kutuyu sil |
| Ctrl+Z | Geri al |
| Ctrl+Shift+Delete | Görseli _silinen klasörüne taşı (etiketiyle birlikte) |
| Ctrl+L | Bu görseli YOLO modeliyle otomatik etiketle |
| Esc | Seçimi kaldır |

## Notlar
- Her değişiklik anında kaydedilir.
- ✓ = etiketli, ∅ = bilerek boş işaretli (kutu yok), · = henüz işlenmedi.
- Segmentasyon (polygon) etiketleri açılınca kapsayan kutuya çevrilir ve kaydedilirken bbox olarak yazılır.
- Silinen görseller silinmez, `_silinen` klasörüne taşınır.

## Taşınabilir exe
build.bat çalıştır → dist/ARES.exe. Ayarlar (ares_config.json) exe'nin yanına yazılır.