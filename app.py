import os
import uuid
import threading
import whisper
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

UPLOAD_DIR = "/tmp/whisper_jobs"
os.makedirs(UPLOAD_DIR, exist_ok=True)

jobs = {}  # jobId -> { status, srt_path, error }


def format_time(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def run_transcription(job_id, audio_path, model_size, language, words_per_subtitle):
    try:
        jobs[job_id]["status"] = "processing"
        model = whisper.load_model(model_size)
        result = model.transcribe(
            audio_path,
            word_timestamps=True,
            language=language if language else None,
        )

        words = []
        for segment in result["segments"]:
            for w in segment.get("words", []):
                words.append({"word": w["word"].strip(), "start": w["start"], "end": w["end"]})

        srt_lines = []
        idx = 1
        for i in range(0, len(words), words_per_subtitle):
            chunk = words[i:i + words_per_subtitle]
            start = chunk[0]["start"]
            end = chunk[-1]["end"]
            text = " ".join(w["word"] for w in chunk)
            srt_lines.append(f"{idx}\n{format_time(start)} --> {format_time(end)}\n{text}\n")
            idx += 1

        srt_path = os.path.join(UPLOAD_DIR, f"{job_id}.srt")
        with open(srt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(srt_lines))

        jobs[job_id]["status"] = "done"
        jobs[job_id]["srt_path"] = srt_path
    except Exception as e:
        jobs[job_id]["status"] = "error"
        jobs[job_id]["error"] = str(e)
    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)


@app.route("/api/transcribe", methods=["POST"])
def transcribe():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file"}), 400

    file = request.files["audio"]
    model_size = request.form.get("model", "base")
    language = request.form.get("language", "")
    words_per_subtitle = int(request.form.get("words_per_subtitle", 2))

    job_id = str(uuid.uuid4())
    audio_path = os.path.join(UPLOAD_DIR, f"{job_id}_{file.filename}")
    file.save(audio_path)

    jobs[job_id] = {"status": "queued", "srt_path": None, "error": None}

    thread = threading.Thread(
        target=run_transcription,
        args=(job_id, audio_path, model_size, language, words_per_subtitle),
        daemon=True,
    )
    thread.start()

    return jsonify({"jobId": job_id}), 202


@app.route("/api/status/<job_id>", methods=["GET"])
def status(job_id):
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    return jsonify({"status": job["status"], "error": job.get("error")})


@app.route("/api/download/<job_id>", methods=["GET"])
def download(job_id):
    job = jobs.get(job_id)
    if not job or job["status"] != "done":
        return jsonify({"error": "Not ready"}), 404
    return send_file(job["srt_path"], as_attachment=True, download_name=f"{job_id}.srt")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"ok": True})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    app.run(host="0.0.0.0", port=port)
