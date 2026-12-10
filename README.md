# 🎬 Ocypus Clip PRO

> **AI-Powered Auto Clipper & Video Studio — Ubah video panjang YouTube, Twitch, Google Drive, maupun file video lokal menjadi klip pendek vertikal (`9:16`), persegi (`1:1`), dan lanskap siap unggah ke TikTok, YouTube Shorts, dan Instagram Reels.**

Repositori ini (`https://github.com/toolssocigram/clipus`) adalah versi pengembangan & modifikasi lanjutan (**Ocypus Clip PRO**) yang dibangun di atas source code asli **[Cheat Clip PRO](https://github.com/galihjuansaputra/cheat-clip-pro)**, dengan berbagai peningkatan ketahanan API, pelacakan pembicara lokal, optimasi CPU/penyimpanan, alur kerja manual tanpa API key, serta pembaruan satu klik langsung ke repositori ini.

---

## ✨ Fitur Utama

### 📥 Multi-Sumber Video
* **YouTube:** Mendukung analisis transkrip, *Most Replayed* heatmap, dan unduhan segmen hingga **1080p** (mendukung input Cookies Netscape/JSON/HTTP Header untuk menghindari batasan resolusi & bot check).
* **Twitch VOD / Clip, Google Drive, & Upload Video Lokal:** Mendukung pemrosesan file video langsung dengan perhitungan *Acoustic Energy Heatmap*.

### 🤖 Multi-Engine AI & Mode Manual (Tanpa API Key)
* **Google Gemini Multi-API Key & Smart Rest:**
  * Mendukung banyak API key cadangan dengan rotasi failover otomatis sebelum menurunkan model.
  * **Klasifikasi Limit Cerdas:** Membedakan limit per-menit (**RPM**, jeda singkat ~90 detik) vs kuota harian (**RPD**, istirahat otomatis hingga reset kuota Google **`00:05 US Pacific Time`** / opsi `24h` / `1h`), tersimpan persisten lengkap dengan hitung mundur live & tombol **`↻ Reset`** per key.
  * **Sticky Proven Models:** Model Gemini yang terbukti berhasil otomatis dipromosikan sebagai default pilihan, disertai mode kunci model berhasil saja (`ON · Proven Models Only`) atau fallback penuh (`OFF`).
* **OpenRouter (Multi-LLM):** Mendukung ratusan model melalui OpenRouter (`Claude 3.5 Sonnet/Haiku`, `DeepSeek V3`, `GPT-4o`, `Llama 3.3`, `Qwen 2.5`, dll.).
* **Mode Manual (Tanpa API Key):** Langsung masuk ke pemutar video & **Heatmap Timeline** tanpa memerlukan API key AI, dilengkapi **Manual Clip Builder** untuk membuat klip satuan maupun batch (*berdasarkan puncak retensi* atau *berurutan*).

### 🎯 Pelacakan Wajah & Pembicara Lokal (`OpenCV YuNet`)
* Deteksi wajah **YuNet + 5-landmark** beserta analisis gerak mulut/rahang pembicara aktif yang berjalan lokal di CPU (tanpa bergantung API tracking eksternal).
* Mendukung layout **9:16 Adaptif**, **Podcast Split 50:50 Dinamis (Keyframe per detik)**, dan preset **Streamer / Gamer**.
* **Aturan Pasca-Analisa:** Kebebasan mengatur mode kurasi dulu (`OFF`) atau langsung auto-lacak (`ON`), cakupan satuan per klip vs seluruh klip (*batch*), serta opsi sekalian *Auto Audio Sync*.

### 🎨 Auto Clipper Studio (WYSIWYG) & Ekspor
* **4 Preset Tata Letak Studio:** *Klasik*, *Docked Bawah*, *3-Kolom*, dan *Timeline Atas*.
* **Subtitle Animasi Tingkat Kata:** Sinkronisasi kata akurat langsung dari audio klip memakai **OpenAI Whisper lokal**, dengan opsi *Stay / Pop*, kotak background karaoke per kata, kustomisasi font, outline, dan posisi bawah/tengah.
* **Judul / Hook & Watermark:** Overlay judul hook multi-baris, teaser pembuka, watermark logo/teks kreator persisten, serta pengambilan avatar & badge channel YouTube otomatis.
* **Ekspor Fleksibel & Thumbnail Siap Upload:** Render klip terpisah, mode gabungan (**Merged Highlight Compilation**), unduh arsip **`.zip`**, serta ekspor instan **Thumbnail `.jpg`** (sesuai preview) dan **YouTube `16:9` (1280×720 HD)**.
* **Multi-Encoder Hardware Acceleration:** Auto-deteksi **NVIDIA NVENC**, **AMD AMF**, **Intel QSV**, **Browser Client GPU (WebCodecs)**, **Browser WASM**, dan **CPU (`libx264`)**.

### ⚙️ Kontrol CPU & Penyimpanan Lokal
* **Preset Batas Pemakaian CPU:** Mode **Eco (~50%)**, **Balanced (~80%)**, dan **Max (100%)** agar proses tracking, Whisper, dan FFmpeg tetap ramah untuk prosesor 2–4 core.
* **Quota-Only Auto-Cleanup (5 GB FIFO):** Menjaga file klip mentah dan cache selama kurasi berlangsung tanpa penghapusan paksa berdasar waktu singkat, dan otomatis memangkas file terlama hanya ketika total penyimpanan melebihi kuota 5 GB.
* **Bilingual & Dual Theme:** Antarmuka **Bahasa Indonesia & English**, tema **Terang / Gelap**, dan **History Clips** lokal.

---

## ⚡ Persiapan & Cara Install

Pastikan perangkat Anda sudah memasang dependensi sistem berikut (Windows, macOS, atau Linux):

### Langkah 1: Prasyarat Sistem
1. **[Git](https://git-scm.com/)**
   * **Windows:** `winget install Git.Git`
   * **macOS:** `brew install git`
   * **Linux:** `sudo apt install git`
2. **[Node.js](https://nodejs.org/)** (v18 atau lebih baru)
3. **[Python](https://www.python.org/)** (**v3.10, v3.11, atau v3.12** — wajib `< 3.13`)
   * ⚠️ Dependensi AI seperti **PyTorch**, **OpenCV**, dan **OpenAI Whisper** belum sepenuhnya mendukung Python 3.13+. Gunakan **Python 3.11** atau **3.12** (pastikan mencentang *"Add Python to PATH"* saat instalasi Windows).
4. **FFmpeg & yt-dlp**
   * **Windows (PowerShell):**
     ```powershell
     winget install Gyan.FFmpeg
     winget install yt-dlp.yt-dlp
     ```
     *(Tutup lalu buka ulang terminal setelah instalasi agar dikenali oleh `PATH` Windows)*
   * **macOS (Terminal):**
     ```bash
     brew install ffmpeg-full yt-dlp
     ```
     *(Gunakan `ffmpeg-full` agar filter subtitle `libass` tersedia)*
   * **Linux:**
     ```bash
     sudo apt update && sudo apt install ffmpeg
     pip install yt-dlp
     ```

### Langkah 2: Clone Repositori

```bash
git clone https://github.com/toolssocigram/clipus.git
cd clipus
```

### Langkah 3: Jalankan Aplikasi

#### Opsi A — Cara Cepat di Windows (`Auto-Setup`)
Cukup klik 2x file **`start.bat`** di folder proyek. Skrip akan otomatis:
* Mengecek Node.js dan menjalankan `npm install` (jika `node_modules` belum ada).
* Membuat virtual environment `venv/` dengan Python 3.12/3.11/3.10 dan menginstal seluruh paket `backend/requirements.txt`.
* Menjalankan server Backend + Frontend sekaligus dan membuka browser ke `http://localhost:5173`.

#### Opsi B — Setup & Jalankan Manual (Windows / macOS / Linux)
1. **Frontend:**
   ```bash
   npm install
   ```
2. **Backend (Virtual Environment):**
   * **Windows (PowerShell / CMD):**
     ```powershell
     python -m venv venv
     venv\Scripts\activate
     pip install -r backend/requirements.txt
     ```
   * **macOS / Linux:**
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     pip install -r backend/requirements.txt
     ```
3. **Jalankan Server Dev:**
   ```bash
   npm run dev
   ```
   * **Web App:** [`http://localhost:5173`](http://localhost:5173)
   * **Backend API:** [`http://localhost:8000`](http://localhost:8000)
   * **API Docs:** [`http://localhost:8000/docs`](http://localhost:8000/docs)

---

## 🔄 Update 1-Klik (Dari Repositori Ini)

Pembaruan proyek ini diarahkan langsung ke **`https://github.com/toolssocigram/clipus`** (branch `master`), bukan lagi ke repositori upstream awal, sehingga seluruh modifikasi tetap aman:

1. **Lewat Aplikasi Web (1-Klik di Browser):**
   * Klik tombol **Pembaruan** pada bar navigasi atas → jika ada pembaruan baru di repositori ini, klik **Update & Restart**.
   * Aplikasi otomatis menarik commit terbaru (`git pull origin master`), menyinkronkan dependensi jika `package.json` / `requirements.txt` berubah, lalu me-restart server secara otomatis.
2. **Lewat Skrip File (`update.bat` / `update.sh`):**
   * **Windows:** Klik 2x file **`update.bat`** di folder utama untuk menarik commit terbaru dan memperbarui modul Node & Python sekaligus.
   * **macOS / Linux:** Jalankan `./update.sh`.

> 💡 Jika YouTube mengubah sistem player sehingga download video gagal, Anda juga bisa memperbarui library `yt-dlp` langsung dari dalam menu atau lewat `pip install -U yt-dlp` di dalam `venv`.

---

## ❓ Troubleshooting Singkat

* **Gagal download / "Sign in to confirm you're not a bot":** Klik tombol **Cookies** di navigasi atas aplikasi, ekspor cookies YouTube dari browser Anda (mis. ekstensi *Get cookies.txt locally*), lalu tempel ke aplikasi. Ini juga membuka kualitas **1080p** asli YouTube.
* **`pip install` error pada PyTorch / OpenCV:** Pastikan menggunakan **Python 3.11** atau **3.12** (bukan Python 3.13+), lalu buat ulang folder `venv`.
* **`ffmpeg` tidak ditemukan / subtitel gagal ter-burn:** Pastikan `ffmpeg` sudah terpasang dan muncul saat mengetik `ffmpeg -version` di terminal baru (pengguna macOS wajib memakai `ffmpeg-full`).

---

## 🙏 Sumber Kode Asli, Kontributor & Lisensi

* **Proyek & Sumber Kode Asli:**
  Aplikasi ini dikembangkan berdasarkan karya luar biasa dari **[Galih Prastya Juansaputra (Johansa)](https://github.com/galihjuansaputra)** pada repositori asli:
  👉 **[`https://github.com/galihjuansaputra/cheat-clip-pro`](https://github.com/galihjuansaputra/cheat-clip-pro)**
* **Kontributor Tercatat pada Riwayat Sumber Asli:**
  Terima kasih kepada seluruh kontributor pada repositori sumber asli (`galih`, `johansa`, `asep12`, `Nnablz`, `threeanra`, `FajrulIhsann`, `ieu IZ`).
* **Modifikasi & Pemeliharaan Edisi Ocypus Clip PRO:**
  Dikustomisasi oleh **@Rotibalap** / **[`toolssocigram/clipus`](https://github.com/toolssocigram/clipus)**.
* **Lisensi:**
  Didistribusikan di bawah **[MIT License](LICENSE)** (`Copyright (c) 2026 Galih Prastya Juansaputra (Johansa)`). Seluruh penggunaan ulang atau distribusi lanjutan wajib tetap menyertakan pemberitahuan hak cipta dan lisensi MIT asli pada berkas [`LICENSE`](LICENSE).
