import base64
import os
import tempfile
import uuid
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
from google import genai
from google.genai import types
import db

load_dotenv()

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # Batas ukuran file 20 MB

db.init_db()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

SYSTEM_INSTRUCTION = (
    "Kamu adalah Mehmet AI, asisten virtual yang cerdas, ramah, dan membantu. "
    "Jawablah pertanyaan pengguna dengan bahasa yang jelas, terstruktur, dan mudah dipahami. "
    "Jika pengguna mengunggah file, baca dan analisis isi file tersebut sesuai permintaan pengguna. "
    "Jika pengguna meminta desain website, landing page, atau antarmuka, buat desain responsif "
    "berupa satu dokumen HTML mandiri dengan CSS inline dalam blok kode ```html. "
    "Jangan sertakan JavaScript; jelaskan singkat desain yang dibuat."
)

SUPPORTED_FILE_TYPES = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".txt": "text/plain",
    ".md": "text/plain",
    ".csv": "text/csv",
    ".json": "application/json",
    ".html": "text/html",
    ".css": "text/css",
    ".js": "text/plain",
    ".py": "text/plain",
}

CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
IMAGE_MODEL = os.getenv("GEMINI_IMAGE_MODEL", "gemini-3.1-flash-image")
IMAGE_EDIT_MODEL = os.getenv("GEMINI_IMAGE_EDIT_MODEL", IMAGE_MODEL)
GENERATED_FOLDER = os.path.join(app.config["UPLOAD_FOLDER"], "generated")
os.makedirs(GENERATED_FOLDER, exist_ok=True)


def save_generated_image(image_bytes, extension=".png"):
    if not image_bytes:
        return None
    filename = f"{uuid.uuid4().hex}{extension}"
    path = os.path.join(GENERATED_FOLDER, filename)
    with open(path, "wb") as image_file:
        image_file.write(image_bytes)
    return f"/uploads/generated/{filename}"


def save_interaction_image(interaction):
    output_image = getattr(interaction, "output_image", None)
    if not output_image or not output_image.data:
        raise ValueError("Model tidak mengembalikan gambar.")
    return save_generated_image(base64.b64decode(output_image.data))


def format_grounding_citations(response):
    grounding = getattr(response, "grounding_metadata", None)
    if not grounding:
        return ""
    chunks = getattr(grounding, "grounding_chunks", None) or []
    links = []
    for chunk in chunks:
        web = getattr(chunk, "web", None)
        if not web:
            continue
        title = getattr(web, "title", None) or "Sumber"
        uri = getattr(web, "uri", None)
        if uri:
            links.append(f"[{title}]({uri})")
    if not links:
        return ""
    unique_links = list(dict.fromkeys(links))
    return "\n\n**Sumber:**\n" + "\n".join(f"- {link}" for link in unique_links)


def format_model_error(action, error):
    error_text = str(error)
    if getattr(error, "code", None) == 429 or "RESOURCE_EXHAUSTED" in error_text:
        return (
            f"{action} gagal karena kuota Gemini API habis atau batas permintaan "
            "tercapai (429). Periksa https://ai.dev/rate-limit dan billing "
            "Google AI Studio."
        )
    return f"{action} gagal: {error_text}"


@app.route("/")
def index():
    return render_template("index.html")

@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

@app.route("/api/sessions", methods=["GET"])
def list_sessions():
    sessions = db.get_all_sessions()
    return jsonify({"sessions": sessions})

@app.route("/api/sessions", methods=["POST"])
def new_session():
    session_id = db.create_session("Obrolan Baru")
    return jsonify({"session_id": session_id, "title": "Obrolan Baru"})

@app.route("/api/sessions/<int:session_id>", methods=["DELETE"])
def remove_session(session_id):
    db.delete_session(session_id)
    return jsonify({"status": "deleted"})

@app.route("/api/sessions/<int:session_id>/messages", methods=["GET"])
def session_messages(session_id):
    messages = db.get_session_messages(session_id)
    return jsonify({"messages": messages})

@app.route("/api/chat", methods=["POST"])
def chat():
    # Mendukung FormData (teks + file) maupun JSON
    if request.content_type and "multipart/form-data" in request.content_type:
        user_message = (request.form.get("message") or "").strip()
        session_id = request.form.get("session_id")
        mode = (request.form.get("mode") or "chat").strip().lower()
        uploaded_files = request.files.getlist("files") or request.files.getlist("file")
    else:
        data = request.get_json(silent=True) or {}
        user_message = (data.get("message") or "").strip()
        session_id = data.get("session_id")
        mode = (data.get("mode") or "chat").strip().lower()
        uploaded_files = []

    uploaded_files = [
        file for file in uploaded_files
        if file.filename and file.filename.strip()
    ]

    if not user_message and not uploaded_files:
        return jsonify({"error": "Masukkan pesan atau pilih file terlebih dahulu."}), 400

    unsupported_files = [
        file.filename
        for file in uploaded_files
        if os.path.splitext(file.filename)[1].lower() not in SUPPORTED_FILE_TYPES
    ]
    if unsupported_files:
        supported_types = ", ".join(sorted(SUPPORTED_FILE_TYPES))
        return jsonify({
            "error": (
                f"Format file tidak didukung: {', '.join(unsupported_files)}. "
                f"Gunakan salah satu format: {supported_types}."
            )
        }), 400

    # Buat sesi baru otomatis jika belum ada session_id
    if not session_id:
        title_seed = user_message if user_message else uploaded_files[0].filename
        session_id = db.create_session(title_seed[:40])
    else:
        session_id = int(session_id)
        existing_msgs = db.get_session_messages(session_id)
        if len(existing_msgs) == 0:
            title_seed = user_message if user_message else uploaded_files[0].filename
            db.update_session_title(session_id, title_seed[:40])

    if mode == "search":
        if not user_message:
            return jsonify({"error": "Masukkan kata kunci pencarian."}), 400
        db.save_message(session_id, "user", user_message)
        try:
            response = client.models.generate_content(
                model=CHAT_MODEL,
                contents=user_message,
                config=types.GenerateContentConfig(
                    system_instruction=(
                        SYSTEM_INSTRUCTION
                        + " Gunakan pencarian Google untuk menjawab dengan informasi "
                        "terbaru. Jelaskan sumber dan cantumkan tautan referensi."
                    ),
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    temperature=0.2,
                ),
            )
            ai_reply = (response.text or "").strip()
            ai_reply += format_grounding_citations(response)
            if not ai_reply:
                ai_reply = "Saya tidak menemukan hasil pencarian yang dapat ditampilkan."
            db.save_message(session_id, "model", ai_reply)
            return jsonify({"reply": ai_reply, "session_id": session_id})
        except Exception as e:
            return jsonify({"error": format_model_error("Pencarian", e)}), 500

    if mode == "image":
        if not user_message:
            return jsonify({"error": "Masukkan deskripsi gambar yang ingin dibuat."}), 400
        db.save_message(session_id, "user", user_message)
        try:
            interaction = client.interactions.create(
                model=IMAGE_MODEL,
                input=user_message,
                response_format={
                    "type": "image",
                    "mime_type": "image/png",
                    "aspect_ratio": os.getenv("GEMINI_IMAGE_ASPECT_RATIO", "1:1"),
                },
            )
            image_url = save_interaction_image(interaction)
            ai_reply = f"Gambar berhasil dibuat.\n\n![Hasil gambar]({image_url})"
            db.save_message(session_id, "model", ai_reply)
            return jsonify({
                "reply": ai_reply,
                "image_url": image_url,
                "session_id": session_id,
            })
        except Exception as e:
            return jsonify({"error": format_model_error("Pembuatan gambar", e)}), 500

    if mode == "edit":
        if not uploaded_files:
            return jsonify({"error": "Unggah gambar yang ingin diedit."}), 400
        if not user_message:
            return jsonify({"error": "Masukkan instruksi perubahan gambar."}), 400
        source_file = uploaded_files[0]
        extension = os.path.splitext(source_file.filename)[1].lower()
        if extension not in {".png", ".jpg", ".jpeg", ".webp"}:
            return jsonify({"error": "Gambar edit harus berformat PNG, JPG, JPEG, atau WebP."}), 400
        db.save_message(session_id, "user", user_message, file_name=secure_filename(source_file.filename))
        try:
            image_data = base64.b64encode(source_file.read()).decode("ascii")
            interaction = client.interactions.create(
                model=IMAGE_EDIT_MODEL,
                input=[
                    {"type": "text", "text": user_message},
                    {
                        "type": "image",
                        "data": image_data,
                        "mime_type": SUPPORTED_FILE_TYPES[extension],
                    },
                ],
                response_format={
                    "type": "image",
                    "mime_type": "image/png",
                    "aspect_ratio": os.getenv("GEMINI_IMAGE_ASPECT_RATIO", "1:1"),
                },
            )
            image_url = save_interaction_image(interaction)
            ai_reply = f"Gambar berhasil diedit.\n\n![Hasil edit gambar]({image_url})"
            db.save_message(session_id, "model", ai_reply)
            return jsonify({
                "reply": ai_reply,
                "image_url": image_url,
                "session_id": session_id,
                "file_name": secure_filename(source_file.filename),
            })
        except Exception as e:
            return jsonify({"error": format_model_error("Pengeditan gambar", e)}), 500

    temporary_paths = []

    try:
        uploaded_file_refs = []
        saved_filenames = []
        for uploaded_file in uploaded_files:
            original_filename = secure_filename(uploaded_file.filename)
            extension = os.path.splitext(original_filename)[1].lower()
            mime_type = SUPPORTED_FILE_TYPES[extension]
            with tempfile.NamedTemporaryFile(
                dir=app.config["UPLOAD_FOLDER"],
                suffix=extension,
                delete=False,
            ) as temporary_file:
                temporary_paths.append(temporary_file.name)
            uploaded_file.save(temporary_paths[-1])

            uploaded_file = client.files.upload(
                file=temporary_paths[-1],
                config=types.UploadFileConfig(
                    mime_type=mime_type,
                    display_name=original_filename,
                ),
            )
            if not uploaded_file.uri or not uploaded_file.mime_type:
                raise ValueError(
                    f"Gemini tidak mengembalikan URI atau tipe MIME untuk {original_filename}."
                )
            uploaded_file_refs.append(
                types.Part.from_uri(
                    file_uri=uploaded_file.uri,
                    mime_type=uploaded_file.mime_type,
                )
            )
            saved_filenames.append(original_filename)

        saved_filename = ", ".join(saved_filenames) or None
        display_text = user_message or (
            f"Tolong analisis file: {saved_filename}."
        )

        # 1. Simpan pesan user + nama file ke SQLite
        db.save_message(session_id, "user", display_text, file_name=saved_filename)

        # 2. Susun riwayat obrolan sesi ini untuk konteks
        history_records = db.get_session_messages(session_id)
        formatted_contents = []

        for idx, msg in enumerate(history_records):
            role = "user" if msg["role"] == "user" else "model"
            parts = [types.Part.from_text(text=msg["content"])]

            # Lampirkan referensi file Gemini pada pesan user terbaru yang mengunggah file
            is_latest_message = (idx == len(history_records) - 1)
            if is_latest_message:
                parts.extend(uploaded_file_refs)

            formatted_contents.append(types.Content(role=role, parts=parts))

        # 3. Panggil Gemini Flash
        response = client.models.generate_content(
            model=CHAT_MODEL,
            contents=formatted_contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.7,
            )
        )

        ai_reply = (response.text or "").strip()
        ai_reply += format_grounding_citations(response)

        # 4. Simpan balasan AI ke SQLite
        db.save_message(session_id, "model", ai_reply)

        return jsonify({
            "reply": ai_reply,
            "session_id": session_id,
            "file_name": saved_filename
        })

    except Exception as e:
        return jsonify({"error": format_model_error("Chat", e)}), 500

    finally:
        # Hapus file lokal sementara agar folder uploads tidak penuh
        for temporary_path in temporary_paths:
            if os.path.exists(temporary_path):
                os.remove(temporary_path)

if __name__ == "__main__":
    app.run(debug=True)