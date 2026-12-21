# ThesisAI Backend

Hệ thống máy chủ API cho **ThesisAI** — nền tảng hỗ trợ sinh viên luyện tập bảo vệ đồ án tốt nghiệp ứng dụng **AI cục bộ (Local-First)**, **tương tác giọng nói (Voice-First)** và **bảo mật theo thiết kế (Privacy-by-Design)**.

- **Link demo:** https://thesisai-self.vercel.app/
- **Frontend repository**: [thesisai-fe](https://github.com/justAchillGuy8386/thesisai-fe)
- **Mục tiêu hạ tầng**: Vận hành hoàn toàn cục bộ trên máy cá nhân 16 GB RAM (không bắt buộc API LLM đám mây).

---

## 1. Tính năng cốt lõi

- **Quản lý đề tài & tài liệu đa phiên bản**: Hỗ trợ tải lên `.pdf`, `.docx`, `.pptx` (tối đa 50 MB), tự động bóc tách theo trang/slide, kiểm tra trùng lặp theo hash, lưu trữ phiên bản cũ (`is_archived`) và chống truy vấn dữ liệu cũ (`is_active = True`).
- **Local RAG & Hồ sơ tri thức đồ án**: Lập chỉ mục vector 1024 chiều (`bge-m3`) trên PostgreSQL + `pgvector` (HNSW Cosine), tổng hợp Hồ sơ tri thức đồ án (tóm tắt, mục tiêu, phương pháp/công nghệ, điểm yếu phản biện, câu hỏi dự đoán) và hỗ trợ hỏi đáp có trích dẫn số trang/mục.
- **Chế độ Mode A — Phản biện hỏi đáp 12 câu bằng giọng nói**:
  - Sinh bộ 12 câu hỏi cân bằng độ khó (Dễ / Trung bình / Khó) bám sát nội dung đồ án, lọc trang thủ tục, chống trùng ngữ nghĩa bằng embedding, giữ nháp khi quá thời gian để sinh bổ sung.
  - Thu âm từng câu trả lời, gỡ băng bằng `faster-whisper`, phân tích âm học bằng `librosa` (tốc độ nói WPM, số lần ngập ngừng ≥ 1.5s, tỷ lệ im lặng) và chấm điểm Rubric đa chiều (**80% nội dung + 20% phong thái**).
- **Chế độ Mode B — Thuyết trình slide toàn buổi**:
  - Chuyển đổi `.pptx`/`.ppt` sang PDF một lần bằng LibreOffice (hoặc đọc trực tiếp `.pdf`), render ảnh PNG từng slide bằng `pypdfium2`, bảo toàn nguyên thứ tự với cả slide chỉ có hình ảnh.
  - Thu âm liên tục toàn buổi kèm nhật ký chuyển slide (hỗ trợ quay lại slide cũ), chạy Whisper một lần và ghép lời nói theo khoảng thời gian giao nhau lớn nhất (`max-overlap`).
  - Báo cáo có bằng chứng 3 phần: thống kê thời gian theo slide, đối chiếu từng slide với tài liệu đồ án kèm mốc nghe lại, và nhận xét toàn bài (xác thực JSON nghiêm ngặt bằng Pydantic, không tự sinh điểm giả khi AI lỗi).
- **Không gian Giảng viên hướng dẫn**: Theo dõi danh sách đồ án được phân công, xem báo cáo chi tiết và đường cong tiến bộ qua các phiên luyện tập, ghi nhận xét đồng hành cùng sinh viên.
- **Độ tin cậy & Privacy-by-Design**:
  - Dùng chung khóa hàng đợi AI tuần tự (`AI_WORKER_LOCK`) giữa Mode A và Mode B để tránh tràn RAM.
  - Chống nộp chồng / chạy lại đồng thời trên phiên Mode B đang xử lý (`HTTP 409`) bằng câu lệnh `UPDATE` có điều kiện.
  - Tự động phục hồi các phiên Mode B bị gián đoạn khi backend khởi động lại (FastAPI `lifespan`) mà không làm mất bản ghi âm hay transcript đã lưu.
  - Tự động tiêu hủy tệp ghi âm quá hạn (`AUDIO_RETENTION_HOURS`, mặc định 24 giờ) cho cả Mode A và Mode B mỗi 60 phút, bảo toàn 100% transcript và kết quả đánh giá; endpoint dọn toàn hệ thống giới hạn quyền `admin`.

---

## 2. Công nghệ sử dụng

| Thành phần | Công nghệ |
|---|---|
| Web Framework | FastAPI, Uvicorn, Pydantic v2, Pydantic Settings |
| Cơ sở dữ liệu & ORM | PostgreSQL 16 + `pgvector`, SQLAlchemy 2.x, Alembic |
| Xác thực & Bảo mật | JWT (`PyJWT` HS256), `bcrypt`, RBAC (`student` / `lecturer` / `admin`) |
| LLM & Embedding cục bộ | Ollama (`qwen2.5:3b`, `bge-m3`) |
| Giọng nói & Âm học | `faster-whisper` (`large-v3-turbo`), `librosa`, `soundfile`, `ffmpeg` |
| Tài liệu & Render Slide | `pypdf`, `python-docx`, `python-pptx`, LibreOffice Impress, `pypdfium2` |
| Đóng gói & Kiểm thử | Docker, Docker Compose, `pytest` |

---

## 3. Cấu trúc thư mục

```text
thesisai-be/
├── alembic/                  # Migration CSDL PostgreSQL + pgvector
├── app/
│   ├── api/
│   │   ├── deps.py           # Xác thực JWT & phân quyền (student/lecturer/admin)
│   │   ├── api_router.py     # Gom các router API dưới tiền tố /api
│   │   └── routes/           # health, auth, projects, documents, knowledge_profiles,
│   │                         # rag, practice_sessions, answers, lecturer
│   ├── core/                 # config.py (Settings), security.py (JWT/bcrypt)
│   ├── db/                   # session.py (Base, Engine, SessionLocal, get_db)
│   ├── models/               # 12 ORM models (User, ThesisProject, Document, ...)
│   ├── repositories/         # Lớp truy vấn CSDL
│   ├── schemas/              # Pydantic request/response schemas
│   ├── services/             # RAG, Question Generator, STT, Audio Analysis,
│   │                         # Evaluation, Mode B Pipeline, Slide Render, Privacy
│   ├── storage/              # Lưu trữ cục bộ (tài liệu, slide PNG, audio)
│   └── main.py               # Khởi tạo FastAPI, CORS, lifespan (P0 recovery + P1 purge)
├── tests/                    # Bộ kiểm thử tự động (conftest.py + 18 file test)
├── Dockerfile                # Image Python 3.11-slim + ffmpeg + LibreOffice + font tiếng Việt
├── docker-compose.yml        # Dịch vụ PostgreSQL (pgvector:pg16) & Ollama
├── requirements.txt
└── .env.example
```

---

## 4. Nhóm API chính

Tài liệu OpenAPI tương tác có sẵn khi chạy server tại `http://localhost:8000/api/docs`.

| Nhóm | Tiền tố / Endpoint tiêu biểu | Chức năng |
|---|---|---|
| Health | `GET /api/health` | Kiểm tra trạng thái backend & kết nối CSDL |
| Auth | `POST /api/auth/register`, `POST /api/auth/login`, `GET /api/auth/me` | Đăng ký, đăng nhập JWT, thông tin tài khoản |
| Projects | `/api/projects`, `/api/projects/my-project`, `/api/projects/lecturers` | Quản lý đề tài đồ án và chọn GVHD |
| Documents | `/api/projects/{id}/documents/upload`, `/api/projects/{id}/documents` | Tải lên PDF/DOCX/PPTX, lập chỉ mục RAG nền |
| Knowledge Profile | `/api/projects/{id}/knowledge-profile`, `.../generate` | Sinh và xem Hồ sơ tri thức đồ án |
| RAG | `POST /api/projects/{id}/rag/query` | Hỏi đáp có trích dẫn theo phạm vi đề tài |
| Practice (Mode A & B) | `/api/projects/{id}/practice/sessions`, `/api/practice/sessions/{id}`, `.../slides/{idx}`, `.../presentation/submit`, `.../presentation/retry`, `.../presentation/report`, `.../report`, `.../purge-all-audio` | Tạo phiên Mode A/B, nộp bài thuyết trình, báo cáo chi tiết, xóa audio phiên |
| Answers & Privacy | `/api/sessions/{sid}/questions/{qid}/answer`, `.../evaluation`, `.../purge-audio`, `POST /api/privacy/purge-expired-audios` *(Admin)* | Nộp ghi âm Mode A, chấm điểm, tiêu hủy audio |
| Lecturer | `/api/lecturer/projects`, `/api/lecturer/projects/{id}`, `PATCH /api/practice/sessions/{id}/lecturer-note` | Theo dõi sinh viên hướng dẫn và ghi nhận xét |

---

## 5. Cài đặt và chạy cục bộ

### Yêu cầu trước khi chạy
- Python **3.11+** (khuyến nghị 3.11 hoặc 3.13)
- Docker & Docker Compose (để chạy PostgreSQL `pgvector` và Ollama)
- `ffmpeg` có trong `PATH`
- **LibreOffice** (`soffice`) nếu chạy trực tiếp trên Windows/macOS/Linux và muốn mở Mode B từ file `.pptx` *(file `.pdf` không cần LibreOffice; bản Docker image đã cài sẵn `libreoffice-impress` + font tiếng Việt)*.

### Bước 1: Khởi chạy PostgreSQL và Ollama bằng Docker Compose

```bash
docker compose up -d
```

Tải hai mô hình cục bộ vào Ollama (chạy một lần):

```bash
docker exec -it thesisai-ollama ollama pull qwen2.5:3b
docker exec -it thesisai-ollama ollama pull bge-m3
```

### Bước 2: Cấu hình biến môi trường

Sao chép `.env.example` thành `.env` và điều chỉnh phù hợp với máy của bạn:

```bash
cp .env.example .env
```

Các biến môi trường chính (đối chiếu [app/core/config.py](./app/core/config.py)):

| Biến | Mặc định | Mô tả |
|---|---|---|
| `DATABASE_URL` | `postgresql://postgres:postgres@localhost:5432/thesisai` | Chuỗi kết nối PostgreSQL |
| `SECRET_KEY` | *(đổi khi triển khai)* | Khóa ký JWT |
| `CORS_ORIGINS` | `["http://localhost:3000"]` | Danh sách origin frontend được phép |
| `CORS_ORIGIN_REGEX` | `""` | Regex origin tùy chọn (ví dụ preview domain Vercel) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Địa chỉ máy chủ Ollama |
| `LLM_MODEL` | `qwen2.5:3b` | Mô hình LLM sinh câu hỏi & chấm điểm |
| `EMBEDDING_MODEL` | `bge-m3` | Mô hình embedding 1024 chiều |
| `WHISPER_MODEL` | `large-v3-turbo` | Mô hình `faster-whisper` cho tiếng Việt |
| `STORAGE_DIR` | `./storage` | Thư mục lưu tài liệu, slide PNG và audio tạm |
| `AUDIO_RETENTION_HOURS` | `24` | Thời hạn lưu tệp ghi âm (giờ) trước khi tự động xóa |
| `MAX_UPLOAD_SIZE_MB` | `50` | Giới hạn dung lượng tài liệu |
| `MAX_AUDIO_SIZE_MB` | `10` | Giới hạn ghi âm từng câu Mode A |
| `MAX_PRESENTATION_AUDIO_SIZE_MB` | `30` | Giới hạn ghi âm toàn buổi Mode B |
| `LIBREOFFICE_PATH` | `""` | Đường dẫn tới `soffice` nếu không nằm trong vị trí mặc định |

### Bước 3: Cài đặt Python venv, chạy migration và khởi động server

```bash
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
alembic upgrade head
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

> **Lưu ý cấu hình tiến trình**: Thiết kế local-first sử dụng `AI_WORKER_LOCK` trong tiến trình và cơ chế phục hồi Mode B lúc khởi động cho **một tiến trình backend duy nhất** (không chạy `--workers > 1` trên cùng một máy 16 GB RAM).

### Chạy Backend trong Docker (đã tích hợp sẵn LibreOffice + font tiếng Việt)

```bash
docker build -t thesisai-be:latest .
docker run --rm -p 8000:8000 --env-file .env thesisai-be:latest
```

---

## 6. Kiểm thử tự động

Toàn bộ test suite sử dụng SQLite cô lập theo từng ca test và thư mục tạm được quản lý trong [`tests/conftest.py`](./tests/conftest.py) — không đụng vào dữ liệu PostgreSQL thật.

```bash
pip install pytest

# Chạy toàn bộ test suite
python -m pytest -q --tb=short tests

# Chạy riêng từng nhóm trọng tâm
python -m pytest -q tests/test_question_generator.py tests/test_question_policy.py
python -m pytest -q tests/test_presentation_mode_12_1.py tests/test_presentation_mode_12_2.py tests/test_presentation_mode_12_3.py tests/test_presentation_mode_12_4.py
python -m pytest -q tests/test_mode_b_startup_recovery.py tests/test_audio_privacy_d2.py
```

*(Ca test convert `.pptx` bằng LibreOffice thật trong `test_presentation_mode_12_1.py` tự động chạy khi máy có `soffice` và tự bỏ qua an toàn nếu máy host chưa cài LibreOffice.)*

---

## 7. Giấy phép

Dự án được phát hành theo giấy phép **Apache License 2.0** — xem chi tiết tại file [LICENSE](./LICENSE).

