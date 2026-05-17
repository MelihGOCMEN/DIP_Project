# DIP Projesi Kurulum ve Çalıştırma Rehberi

Bu rehber, projeyi sıfırdan kurup YOLO tabanlı otopark doluluk analizini çalıştırmak için hazırlanmıştır.

## 1. Proje Mantığı

Projede üç temel parça vardır:

1. `yolo_parking_counter.py`
   - YOLO ile araçları tespit eder.
   - Video üzerinde araçları takip eder.
   - Duran araçları `parked`, hareket edenleri `moving` olarak ayırır.
   - Slot JSON dosyası varsa araçları bu slotlarla eşleştirir.

2. `parking_slots.json`
   - Manuel seçilmiş park yerlerini tutar.
   - Her slot 4 noktalı polygon olarak kaydedilir.
   - Eski `CarParkPos` dosyasından üretilebilir.

3. `Makefile`
   - Uzun komutları kısa `make` komutlarına çevirir.
   - Örneğin `make run-hybrid` tüm analiz komutunu çalıştırır.

## 2. Gerekenler

Önerilen ortam:

- Python virtual environment: `.venv`
- Python paketleri:
  - `opencv-python`
  - `ultralytics`
  - `lap`
- Video dosyası:
  - Varsayılan: `parking_lot.mp4`

Projede `.venv` varsa onu kullanmak yeterlidir.

## 3. Sanal Ortamı Aktifleştirme

Linux/macOS terminalinde:

```bash
source .venv/bin/activate
```

Aktif olup olmadığını kontrol etmek için:

```bash
which python
```

Çıktı buna benzemelidir:

```text
/home/.../DIP_Project/.venv/bin/python
```

## 4. Bağımlılık Kurulumu

Kısa yol:

```bash
make install
```

Alternatif doğrudan komut:

```bash
.venv/bin/python -m pip install -r requirements.txt
```

Kurulumdan sonra kontrol:

```bash
make check
```

Bu komut hata vermeden bitmelidir.

## 5. En Hızlı Çalıştırma Akışı

Genel önerilen akış:

```bash
make import-legacy
make edit-slots
make run-hybrid
```

Bu üç komut şunu yapar:

1. Eski `CarParkPos` koordinatlarını `parking_slots.json` dosyasına aktarır.
2. Manuel slot editorünü açar.
3. YOLO + slot eşleştirme ile video çıktısı üretir.

## 6. Eski `CarParkPos` Dosyasını JSON’a Aktarma

Eski projedeki manuel seçimler `CarParkPos` pickle dosyasında durur. Bunu yeni sisteme çevirmek için:

```bash
make import-legacy
```

Bu komut varsayılan olarak şunu yapar:

```bash
.venv/bin/python yolo_parking_counter.py \
  --source parking_lot.mp4 \
  --slots-json parking_slots.json \
  --import-carparkpos CarParkPos \
  --slot-width 15 \
  --slot-height 20
```

Slot boyutunu değiştirmek için:

```bash
make import-legacy SLOT_WIDTH=20 SLOT_HEIGHT=25
```

## 7. Manuel Slot Düzenleme

Manuel editorü açmak için:

```bash
make edit-slots
```

Bu komut eski picker tarzında çalışır.

Kontroller:

- Sol tık: sabit boyutlu yeni slot ekler.
- Sağ tık: tıklanan slotu siler.
- `Ctrl+Z`, `z` veya `u`: geri alır.
- `s`: slotları `parking_slots.json` dosyasına kaydeder.
- `q`: editorden çıkar.
- Üstteki butonlar:
  - `Undo`
  - `Save`
  - `Clear`
  - `Quit`

Slot boyutunu değiştirmek için:

```bash
make edit-slots SLOT_WIDTH=20 SLOT_HEIGHT=25
```

## 8. OpenCV ile Otomatik Slot Adayı Üretme

OpenCV çizgi tespiti ile ilk frame’den slot adayı üretmek için:

```bash
make detect-slots
```

Bu yöntem her zaman kusursuz değildir. Araç üstlerini, çizgileri veya görüntüdeki başka parlak nesneleri yanlış slot sanabilir. Bu yüzden önerilen kullanım:

```bash
make detect-slots
make edit-slots
```

Yani önce aday üret, sonra manuel editor ile düzelt.

Sadece belirli bir bölgeden slot üretmek için ROI verilebilir:

```bash
make detect-slots OPENCV_ROI=0,500,1364,1020 OPENCV_MAX_SLOTS=25
```

ROI formatı:

```text
x1,y1,x2,y2
```

## 9. Hibrit Analizi Çalıştırma

Ana komut:

```bash
make run-hybrid
```

Bu komut:

- YOLO modelini yükler.
- Videodaki araçları tespit eder.
- Araçları takip eder.
- Duran araçları `parked`, hareket edenleri `moving` olarak ayırır.
- `parking_slots.json` içindeki slotlarla parked araçları eşleştirir.
- Annotated video çıktısı üretir.
- CSV metrik dosyası üretir.

Varsayılan çıktı:

```text
output_yolo_parking_step30_640w.mp4
parking_metrics.csv
```

## 10. Çıktı Dosya Adı Ne Anlama Geliyor?

Örnek:

```text
output_yolo_parking_step30_640w.mp4
```

Anlamı:

- `step30`: her 30 frame’den biri işlenmiştir.
- `640w`: frame’ler 640 piksel genişliğe düşürülmüştür.

Başka örnek:

```text
output_yolo_parking_step1_full.mp4
```

Anlamı:

- `step1`: her frame işlenmiştir.
- `full`: orijinal çözünürlük kullanılmıştır.

## 11. Progress Bar ve FPS Bilgisi

Çalıştırma sırasında terminalde buna benzer bilgi görünür:

```text
Processing parking_lot.mp4: 317 output frames, step=30, source_fps=30.00, output_fps=1.00, size=640x360
[##############--------------] 150/317 (47.3%) 0.5 fps ETA 05:30
```

Buradaki önemli alanlar:

- `source_fps`: orijinal videonun FPS değeri.
- `output_fps`: çıktı videosunun FPS değeri.
- `step`: kaç frame’de bir işlem yapıldığı.
- `ETA`: tahmini kalan süre.

## 12. Hızlı Test

Tüm videoyu beklemeden kısa test almak için:

```bash
make run-hybrid-short MAX_FRAMES=80
```

Daha da kısa:

```bash
make run-hybrid-short MAX_FRAMES=20
```

Bu komutlar çıktı dosyası ve CSV üretir ama sadece ilk N işlenen frame’i kullanır.

## 13. Hız ve Kalite Ayarları

Varsayılan hızlı CPU ayarı:

```bash
make run-hybrid
```

Varsayılan olarak:

- `FRAME_STEP=30`
- `RESIZE_WIDTH=640`

Daha akıcı video için:

```bash
make run-hybrid FRAME_STEP=10
```

Daha kaliteli ama daha yavaş:

```bash
make run-hybrid FRAME_STEP=3 RESIZE_WIDTH=960
```

Tam kalite, en yavaş:

```bash
make run-hybrid FRAME_STEP=1 RESIZE_WIDTH=
```

GPU varsa:

```bash
make run-hybrid DEVICE=0
```

Bu makinede CUDA yoksa CPU ile çalışır ve işlem uzun sürebilir.

## 14. Parked/Moving Ayarları

Duran araç bazen moving sayılıyorsa:

```bash
make run-hybrid MOVEMENT_THRESHOLD=0.05
```

Daha hızlı parked kabul etmek için:

```bash
make run-hybrid STATIONARY_SECONDS=3
```

Manual slot ile parked araç eşleşmiyorsa:

```bash
make run-hybrid SLOT_MATCH_DISTANCE=120
```

Bu değer piksel cinsindendir. Büyük değer daha toleranslıdır ama yanlış slot eşleşmesi riskini artırır.

## 15. Farklı Video ile Çalıştırma

Varsayılan video:

```text
parking_lot.mp4
```

Başka video için:

```bash
make run-hybrid SOURCE=parking_lot_1.mp4
```

Slot editörü de aynı şekilde:

```bash
make edit-slots SOURCE=parking_lot_1.mp4
```

## 16. Sık Kullanılan Make Komutları

Tüm komutları görmek için:

```bash
make help
```

Bağımlılık kur:

```bash
make install
```

Kod kontrolü:

```bash
make check
```

Eski koordinatları aktar:

```bash
make import-legacy
```

Manuel slot düzenle:

```bash
make edit-slots
```

Hibrit analiz çalıştır:

```bash
make run-hybrid
```

Kısa analiz çalıştır:

```bash
make run-hybrid-short MAX_FRAMES=80
```

Temizlik:

```bash
make clean
```

## 17. Sorun Giderme

### Video çıktısı çok yavaş üretiliyor

Daha hızlı ayarlar:

```bash
make run-hybrid FRAME_STEP=60 RESIZE_WIDTH=480
```

Daha kısa test:

```bash
make run-hybrid-short MAX_FRAMES=30
```

### Çıktı videosu oluşmuyor gibi görünüyor

Terminalde progress bar görünmelidir. Görünmüyorsa:

```bash
make check
```

Sonra kısa test:

```bash
make run-hybrid-short MAX_FRAMES=5
```

### Slotlar yanlış yerde görünüyorsa

Eğer `RESIZE_WIDTH` ile çalışıyorsan script slotları otomatik ölçekler. Yine de sorun varsa tam çözünürlükte deneyebilirsin:

```bash
make run-hybrid FRAME_STEP=30 RESIZE_WIDTH=
```

### Parked araçlar slotlarla eşleşmiyorsa

Eşleşme mesafesini artır:

```bash
make run-hybrid SLOT_MATCH_DISTANCE=140
```

### Duran araç moving kalıyorsa

Hareket toleransını artır:

```bash
make run-hybrid MOVEMENT_THRESHOLD=0.05
```

veya daha kısa sürede parked kabul et:

```bash
make run-hybrid STATIONARY_SECONDS=3
```

### OpenCV çok kötü slot adayı üretiyorsa

OpenCV sonucunu doğrudan final kabul etme. Şu akışı kullan:

```bash
make detect-slots OPENCV_ROI=0,500,1364,1020 OPENCV_MAX_SLOTS=20
make edit-slots
```

Gerekirse sadece manuel slot seç:

```bash
make edit-slots
```

## 18. Final Demo İçin Önerilen Komutlar

Hızlı ve sunumluk çıktı:

```bash
make import-legacy
make edit-slots
make run-hybrid FRAME_STEP=30 RESIZE_WIDTH=640
```

Daha akıcı çıktı:

```bash
make run-hybrid FRAME_STEP=10 RESIZE_WIDTH=640
```

Daha kaliteli çıktı:

```bash
make run-hybrid FRAME_STEP=3 RESIZE_WIDTH=960
```

Tam kalite çıktı:

```bash
make run-hybrid FRAME_STEP=1 RESIZE_WIDTH=
```

Tam kalite CPU’da uzun sürebilir.
