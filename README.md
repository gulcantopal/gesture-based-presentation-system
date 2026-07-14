# Jest Tabanlı Akıllı Sunum ve Çizim Sistemi

Bu proje, kullanıcıların PDF ve PowerPoint sunumlarını kamera üzerinden algılanan el hareketleriyle temassız şekilde kontrol edebilmesi amacıyla geliştirilmiştir. Sistem, el jestlerini algılayarak sayfa geçişi yapabilir, PDF üzerinde çizim yapılmasını sağlayabilir ve sunum sürecini daha etkileşimli hale getirir.

## Özellikler

- PDF sunumlarını uygulama içerisinde açma ve kontrol etme
- PowerPoint sunumlarını açık slayt gösterisi üzerinden kontrol etme
- Klasik mod: Açık el ile sonraki sayfa, yumruk ile önceki sayfa
- Sihirli mod: Elin sağ/sol bölgelere hareketiyle sayfa geçişi
- PDF üzerinde temassız çizim yapma
- Kamera önizleme ekranı
- Sunum ekranı desteği
- Türkçe arayüz
- Ayarlar bölümü ile kamera, el tercihi, hassasiyet ve çizim ayarlarını yönetme

## Kullanılan Teknolojiler

- Python
- PySide6
- OpenCV
- MediaPipe
- PyMuPDF
- pywin32

## Kurulum

Öncelikle gerekli kütüphaneleri yükleyin:

```bash
pip install -r requirements.txt