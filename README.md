# Face Detection and People Counting Under Challenging Imaging Conditions

Bu klasör, Sayısal Görüntü İşleme projesinin çalıştırılabilir proje paketidir. Grup öğrenci numaraları: `221015034`, `221015053`, `221015014`.

## GitHub'da paylaşım ve yerel veri seti

Veri seti GitHub deposuna dahil edilmez. `.gitignore`, aşağıdaki dosya ve klasörleri Git dışında tutar; bilgisayardaki dosyalar silinmez:

- `data/`: fotoğraflar, gerçek etiketler, içe aktarılan ve deney dışında bırakılan fotoğraflar.
- `src/labellar/`: fotoğraflara ait YOLO etiketleri.
- `outputs/`, `tight_previews/`, `tmp/`, `runs/`: deney sonuçları, fotoğraf kopyaları ve geçici dosyalar.
- `Project_Report_*.docx`, `Project_Report_*.pdf`, `DIP_Face_Detection_Report_*.docx`, `DIP_Face_Detection_Report_*.pdf`: fotoğraf içerebilen oluşturulmuş raporlar.
- `.venv/`, Python önbellekleri, yerel `.env` dosyaları ve arşivler (`.zip`, `.7z`, `.rar`, `.tar`, `.tar.gz`, `.tgz`).

Kaynak kod, testler, bağımlılık listeleri, akış şeması ve `models/` altındaki modeller paylaşılır. Depoyu indiren kişi aşağıdaki ortam kurulumunu tamamlamalı ve kendi fotoğraflarını `data/images/` veya `data/test_images/` altına koymalıdır. Etiketli deney için ayrıca `data/annotations.csv` hazırlanmalıdır. Veri seti ve deney sonuçları paylaşılmadığından rapor oluşturma araçları da bu yerel dosyalar hazırlanmadan çalışmaz.

İlk yükleme için GitHub'da boş bir depo oluşturun; oluştururken README, `.gitignore` veya lisans eklemeyin. Proje klasöründeki terminalde aşağıdaki komutları çalıştırın. `KULLANICI/REPO` bölümünü kendi GitHub kullanıcı adınız ve depo adınızla değiştirin:

```powershell
git init
git add .
git status --short
```

Listede veri seti, fotoğraf kopyaları veya oluşturulmuş rapor bulunmadığını kontrol ettikten sonra:

```powershell
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/KULLANICI/REPO.git
git push -u origin main
```

Sonraki yüklemelerde de dosya eklemek için Git kullanın; `.gitignore` GitHub'ın tarayıcıdaki dosya yükleme ekranına uygulanmaz. `git add -f` kullanmayın; bu seçenek ignore kurallarını aşar. İlk yüklemeden önce bu klasörde bir Git deposu bulunmuyordu; veri seti yerel Git geçmişine eklenmemişti.

## Gerekenler

- Python 3.10 veya üzeri (bu bilgisayarda Python 3.12.10, 64 bit ile doğrulandı)
- OpenCV
- Ultralytics
- pandas, numpy
- Yüz için eğitilmiş YOLO ağırlığı: `models/yolov8n-face.pt`
- Haar Cascade: OpenCV paketindeki `haarcascade_frontalface_default.xml`

## Windows'ta hazır ortamla çalıştırma

### Test arayüzü

Hocanın test fotoğraflarını bir pencereden seçip çalıştırmak için `run_gui.cmd` dosyasına çift tıklayın veya proje terminalinde çalıştırın:

```powershell
.\run_gui.cmd
```

Arayüz tamamen İngilizcedir ve `data/test_images` klasöründeki fotoğrafları otomatik yükler. Ekran, dersin mock-up düzenine göre üç adımdan oluşur:

1. **Image source** – **Camera** veya **From file** seçin. **Connect camera** ile kamera numarasından tek bir kare alınır. Dosya modunda **Select photos**, **Open folder** veya **Open ZIP** ile bir test grubu yükleyin; üstteki combobox ve ◀ ▶ oklarıyla fotoğraflar arasında geçiş yapın.
2. **Preprocessing** – **Histogram equalization** ve **Adaptive histogram equalization (CLAHE)** onay kutularını, ayrıca **Brightness** ve **Contrast** kaydırıcılarını ayarlayın. Seçim değiştiğinde **Preprocessed result** paneli anında güncellenir.
3. **Detection** – **YOLO** veya **Viola-Jones** yöntemini seçip yeşil **Detect** düğmesine basın. İki dedektör de aynı görüntü üzerinde çalışır.

Dört panel sırasıyla **Original image**, **Preprocessed result**, **YOLO result** ve **Viola-Jones result** görüntülerini gösterir. YOLO kutuları kırmızı ve güven değeriyle, Viola-Jones kutuları yeşil çizilir. Herhangi bir panele tıklayınca **Captured view** penceresinde büyük hâli açılır (Escape ile kapanır). Alttaki **Result information** şeridi **Face count**, **YOLO time** ve **Viola-Jones time** değerlerini ve tamamlanma mesajını gösterir; ölçülen süre yalnızca dedektör çıkarımını kapsar (görüntü okuma ve iyileştirme hariç). Eşikler tüm görüntülerde sabittir; bir ayar değiştirilirse yeni tespit için **Detect** düğmesine yeniden basın.

Seçilen tekil dosyalar ve ZIP fotoğrafları `data/gui_imports/` altına kopyalanır; orijinal dosyalar değiştirilmez. Arayüz mevcut Python'un Tkinter desteğini ve kurulu Pillow paketini kullanır; web sunucusu, ek eklenti veya internet bağlantısı gerektirmez.

### Canlı kamera ile tek kare tespiti

**Image source** alanından **Camera** seçin, kamera numarasını girin (dahili kamera genellikle `0`) ve **Connect camera** düğmesine basın. Uygulama kameradan tek bir kare alır ve **Original image** panelinde gösterir; ardından **Detect** ile bu kare üzerinde iki dedektörü çalıştırırsınız. Kamera bağlanamazsa başka uygulamanın kamerayı kullanmadığını kontrol edin ve gerekirse farklı bir numara deneyin. Windows bir kamera izin penceresi gösterirse erişim iznini kendiniz verin. Kameradan sürekli video kaydı yapılmaz ve hiçbir görüntü dosyaya yazılmaz.

### Terminalden etiketli deney

Bu bilgisayarda gerekli paketler proje içindeki `.venv` ortamına kurulmuştur. Proje klasöründe PowerShell veya Komut İstemi açıp çalıştırın:

```powershell
.\run_project.cmd
```

Başlatıcı doğru Python ortamını ve proje çalışma dizinini otomatik kullanır. Ortamı etkinleştirmek veya PowerShell yürütme ilkesini değiştirmek gerekmez. Program sonuçları `outputs/` klasörüne yazar.

VS Code'da bu klasörü proje olarak açıp **F5** ile **Yuz algilama deneyini calistir** yapılandırmasını da kullanabilirsiniz. `.vscode/launch.json` doğrudan projenin `.venv` Python'unu seçer. Microsoft Python, Python Debugger ve Pylance eklentileri bu bilgisayarda kuruludur; programın terminalden çalışması için editör eklentisi gerekmez.

## Ortamı yeniden kurma

Yeni bir bilgisayarda veya `.venv` silinirse, proje klasöründe Python 3.12, 64 bit kullanarak:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

`requirements.txt` projenin paket aralıklarını, `requirements-lock.txt` ise bu bilgisayarda doğrulanan tam sürümleri içerir. Kilit dosyası PyTorch'un CPU paketleri için resmi PyTorch paket kaynağını da tanımlar. CUDA kurulumu gerekmez.

YOLO ağırlığını `models/yolov8n-face.pt` konumuna koyun. Ağırlık, yüz tespiti için eğitilmiş olmalı; genel `person` sınıfı kullanılmayacaktır. Kullanılan ağırlığın adı, sürümü ve indirme adresi `MODEL_CARD.md` dosyasına yazılmalıdır.

## Veri hazırlama

### Hocanın etiketsiz test fotoğrafları

ZIP'i açın ve test fotoğraflarını `data/test_images/` klasörüne kopyalayın. JPG, JPEG, JFIF, PNG, BMP, WEBP ve TIFF desteklenir; alt klasörler de taranır. Proje klasöründeki terminalde:

```powershell
.\run_test.cmd
```

Bu komut dört görüntü koşulunda Haar ve YOLO'yu çalıştırır. Yüz sayıları `outputs/teacher-test/counts.csv`, kutular `outputs/teacher-test/detections.json` dosyasına yazılır. Orijinal fotoğrafların kutulu halleri `outputs/teacher-test/previews/original/haar/` ve `outputs/teacher-test/previews/original/yolo/` klasörlerindedir. Diğer üç koşulun görselleri de `previews/` altında bulunur.

Bu mod `annotations.csv` gerektirmez ve mevcut deney verilerini değiştirmez. Gerçek etiketler olmadığından accuracy, precision, recall veya F1 hesaplanmaz. Yeni bir test grubu için farklı bir çıktı klasörü seçilebilir:

```powershell
.\run_test.cmd --images "data/test_images" --output "outputs/teacher-test-2"
```

### Etiketli deney verisi

1. En az 15 adet, grup üyelerinin rızası alınmış fotoğrafı `data/images/` içine koyun.
2. En az 5 fotoğrafı `normal`, 5 fotoğrafı `low_light`, 5 fotoğrafı `challenging` olarak ayırın.
3. `data/annotations.csv` dosyasına her görünür yüz için bir satır ekleyin. Aynı görüntüde birden fazla yüz varsa aynı `image` adıyla birden fazla satır kullanın.
4. Koordinatlar piksel cinsindendir: `x1,y1,x2,y2`.

## Çalıştırma

```powershell
.\.venv\Scripts\python.exe src\run_experiment.py --images data/images --annotations data/annotations.csv --output outputs
```

Başlatıcıya ek parametre de verilebilir; örneğin sonuçları başka klasöre yazmak için:

```powershell
.\run_project.cmd --output outputs/new-run
```

Program her görüntü için dört koşulda (original, brightness_contrast, manual_histogram, clahe) iki dedektörü çalıştırır; kutuları JSON olarak, özet metrikleri CSV olarak kaydeder.

## Etik ve yeniden üretilebilirlik

Yalnızca rıza alınmış yetişkin görüntüleri kullanılmalıdır. Kimlik tanıma yapılmaz; kişi isimleri kaydedilmez. Eşikler ve deney ayarları tüm görüntülerde sabittir. AI yardımı ve kullanılan dış kaynaklar raporda açıkça belirtilmelidir.

## Proje akışı

`FLOWCHART.mmd` kaynak akış şemasıdır; `FLOWCHART.png` ise rapora eklenen görsel sürümdür. Rapor; yöntem, deney ayarları, sonuç tabloları, şekiller, hata analizi ve “görüntü görsel olarak iyileşince doğruluk her zaman artar mı?” sorusuna dayalı tartışmayı içerir.
