# Nhận diện biển số xe (YOLO26 + CRNN/CTC)

    Pipeline :
        Video-> yolo detected plate -> giữ lại các biển số trong vùng ZONES -> dùng crnn nhận diện chữ 
        -> tracking bouling box theo id -> show.

## Tải về

```bash
git clone https://github.com/anhkhoa-ledinh/Automatic_VietNam_License_Plate_Recognition
cd Automatic_VietNam_License_Plate_Recognition
```

Hoặc bấm **Code → Download ZIP** trên trang GitHub rồi giải nén. Video không kèm theo, bạn tự chép video của mình vào thư mục `data/`.

## 1. Cài đặt

Cần Python 3.12, cài bằng `uv`. Chọn **một** trong hai cách theo hệ điều hành.

### Linux (CachyOS/Arch)

```bash
sudo pacman -S uv
cd ALPR_project
uv venv --python 3.12
source .venv/bin/activate.fish     # bash/zsh: source .venv/bin/activate
```

### Windows (PowerShell)

```powershell
winget install --id=astral-sh.uv -e
```

Đóng rồi mở lại PowerShell để nhận lệnh `uv`, sau đó:

```powershell
cd ALPR_project
uv venv --python 3.12
.\.venv\Scripts\Activate.ps1
```

Nếu PowerShell báo không được phép chạy script, chạy lệnh này rồi kích hoạt lại (chỉ có tác dụng trong cửa sổ đang mở):

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Với Command Prompt (cmd) thì kích hoạt bằng `.venv\Scripts\activate.bat`.

### Cài thư viện (cả hai hệ điều hành)

Thư viện để chạy chương trình:

```bash
uv pip install -r requirements.txt
```


## 2. Chuẩn bị model và video

```
ALPR_project/
├── main.py
├── pipeline.py
├── Models/
│   ├── detector.py
│   ├── CRNN_CTCLoss/        recognizer.py, crnn_f16.xml, crnn_f16.bin
│   └── yolo26s/             best_fp32_openvino_model/
├── process_image/           preprocess.py, processor.py, choose_zones.py
├── tracking/                tracker.py
└── data/                    video_01.mp4
```

Mọi lệnh phải chạy từ thư mục `ALPR_project`, vì đường dẫn model và video tính từ đó.

## 3. Chọn vùng nhận diện (chạy trước)

```bash
python main.py --choose-zones --video video_01.mp4 --start 150
```

Trong cửa sổ hiện ra:

| Thao tác | Tác dụng |
|---|---|
| Bấm chuột trái | thêm một đỉnh (bấm theo một vòng quanh làn) |
| `u` | bỏ đỉnh vừa bấm |
| `n` | xong một vùng, vẽ vùng tiếp theo |
| `q` | kết thúc, chạy video với các vùng vừa vẽ |

Vùng vừa vẽ chỉ dùng cho lần chạy đó. Muốn dùng lại, ghi toạ độ (tỉ lệ 0 đến 1) vào `ZONES` trong `main.py`.

## 4. Chạy nhận diện

```bash
python main.py --video video_01.mp4 --start 150
```

Lệnh này dùng `ZONES` có sẵn trong `main.py`. Nhấn **Space** để tạm dừng, **q** để thoát.

| Tùy chọn | Mặc định | Ý nghĩa |
|---|---|---|
| `--video` | `video_01.mp4` | tên video trong `data/` |
| `--start` | `0` | bắt đầu từ giây thứ mấy |
| `--every` | `1` | chạy model 1 khung trong mỗi N khung (tăng nếu máy chậm) |
| `--conf` | `0.3` | ngưỡng tin cậy của YOLO |
| `--choose-zones` | tắt | vẽ vùng bằng chuột trước khi chạy |

Box xanh là biển đã đọc trùng ít nhất 2 lần, box vàng là chưa chắc.

## 5. Lỗi thường gặp

| Lỗi | Cách xử lý |
|---|---|
| `ModuleNotFoundError` | kiểm tra đã kích hoạt `.venv` và đang đứng ở `ALPR_project` |
| Cảnh báo Qt `wayland` (chỉ Linux) | `set -x QT_QPA_PLATFORM xcb` (bash: `export QT_QPA_PLATFORM=xcb`) |
| Không mở được video | kiểm tra tên file trong `data/`, không thêm `data/` vào `--video` |
| Box sai cỡ hoặc biển xa bị sót | model OpenVINO chạy ở cỡ ảnh lúc xuất, muốn đổi phải xuất lại |

## 6. Ước lượng thông số tracking từ quãng đường pixel
 
Các số nằm ở `tracking/tracker.py` (`BOOST`, `MAX_LIFE`, `GRACE`) và `--every`.
 
### Cách dự án đang dùng: theo thời gian xe ở trong hình
 
Đo `T` = số khung từ lúc YOLO thấy biển **sớm nhất** đến lúc xe **ra khỏi khung hình** (hoặc khỏi vùng). Đo vài xe rồi lấy số ở giữa.
 
```
MAX_LIFE = T                        giữ được box suốt thời gian xe đi qua
BOOST    = 0.55 × MAX_LIFE
GRACE    = 1.25 × MAX_LIFE
```
 
Ví dụ `T = 100` thì `MAX_LIFE = 100`, `BOOST = 55`, `GRACE = 125`.
 
Ưu điểm là box ít chớp và chỉ cần đo một con số. Đổi lại, box nhận nhầm hoặc mất dấu có thể nán lại lâu nếu còn nằm trong vùng. Nếu gặp box ma, giảm `BOOST` trước, hoặc dùng cách tính theo số lần YOLO lỡ liên tiếp ở dưới.
 
### Bước 1: đo trên video của bạn
 
Chọn một xe, ghi vị trí **tâm biển số** (pixel trên ảnh gốc) ở lúc vào vùng và lúc ra khỏi vùng.
 
| Ký hiệu | Ý nghĩa | Cách tính |
|---|---|---|
| `D` | quãng đường biển đi (px) | `√((x2−x1)² + (y2−y1)²)` |
| `T` | số khung xe ở trong vùng | `n2 − n1` |
| `v` | tốc độ (px/khung) | `D / T` |
| `w` | bề rộng biển lúc nhỏ nhất (px) | đo trên ảnh |
| `E` | `--every` | |
| `t` | thời gian xử lý một khung (giây) | đo trên máy |
| `m1` | số lần YOLO được lỡ liên tiếp khi xe mới thấy | chọn, thường là 1 |
| `m2` | như trên, khi đã thấy từ 3 lần | chọn, thường là 3 đến 6 |
 
### Bước 2: công thức
 
```
E          >= làm tròn lên (t × fps)        để máy xử lý kịp video
E          <= T / 3                         để một xe được thấy ít nhất 3 lần
E          <= 3 × max(w, 80) / v            để xe mới còn ghép được ID
 
BOOST      >= (m1 + 1) × E + 1
MAX_LIFE   >= (m2 + 1) × E + 1
BOOST      <= MAX_LIFE <= T
 
GRACE       = số khung muốn nhớ ID sau khi box đã ẩn (thường bằng fps)
```
 
`3` và `80` là hệ số và mức sàn trong hàm `match_score`.
 
Box của xe đã mất dấu còn hiện tối đa `MAX_LIFE − 1` khung, trừ khi nó ra khỏi vùng trước. Trong thời gian đó box trôi theo tốc độ đoán, sai lệch xấp xỉ `Δv × số khung`, nên chọn `MAX_LIFE` nhỏ nhất mà box chưa chớp.
 
### Ví dụ (số minh họa)
 
`D = 1500 px`, `T = 100 khung`, `w = 120 px`, `E = 3`, `m1 = 1`, `m2 = 5`
 
```
v         = 1500 / 100            = 15 px/khung
E tối đa  = min(100/3, 3×120/15)  = 24        → E = 3 hợp lệ
BOOST    >= (1+1)×3 + 1           = 7         → chọn 8
MAX_LIFE >= (5+1)×3 + 1           = 19        → chọn 20
```
 
### Tính nhanh bằng Python
 
```python
import math
 
x1, y1, n1 = 2600, 700, 0        # tâm biển và số khung lúc vào vùng
x2, y2, n2 = 1700, 1900, 100     # lúc ra khỏi vùng
w, fps, t = 120, 30, 0.08
E, m1, m2 = 3, 1, 5
 
T = n2 - n1
v = math.dist((x1, y1), (x2, y2)) / T
print("v =", round(v, 1), "px/khung")
print("E từ", math.ceil(t * fps), "đến", int(min(T / 3, 3 * max(w, 80) / v)))
print("BOOST    >=", (m1 + 1) * E + 1)
print("MAX_LIFE >=", (m2 + 1) * E + 1, "và <=", T)
```
 
Đây là ước lượng ban đầu. Biển ở gần chạy nhanh và to hơn biển ở xa, nên hãy chạy lại video để kiểm tra.


## Giới hạn

- Bộ ký tự CRNN không có chữ `R` (biển rơ-moóc).
- Biển nhỏ, mờ hoặc nghiêng nhiều có thể bị đọc sai.
- Camera phải đứng yên, vì vùng nhận diện cố định theo khung hình.
- Mô hình chỉ được huấn luyện trên tập dữ liệu là biển số xe Việt Nam (loại biển ngắn: 330 × 165 mm theo Thông tư 81/2024/TT-BCA) nên khi nhận diện kiểu biển dài nước ngoài thì sẽ không nhận diện được hoặc nhận diện yếu
- Và vì hệ dùng ý tưởng tracking nên sẽ có những khung yolo không nhẫn diện đc vẫn vẽ box từ khung trước . Nên sẽ có tình trạng box đôi khi sẽ ôm vào biển , hoặc xuất hiện những box không ôm biển nào vì thời gian sống của id đó vẫn còn , bạn có thể điều chỉnh MAX_LIFE , BOOST để giảm tình trạng này. 