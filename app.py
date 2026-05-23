import os
from flask import Flask, render_template, request
from ultralytics import YOLO
from werkzeug.utils import secure_filename

app = Flask(__name__)

# ================= CONFIG =================
UPLOAD_FOLDER = "static/uploads"
CONF_THRESHOLD = 0.4

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ================= DATA REKOMENDASI =================
def get_recommendation(label):

    data = {

        "Anthracnoce": {
            "nama": "Antraknosa",
            "deskripsi": "Antraknosa adalah penyakit pada tanaman mangga yang disebabkan oleh jamur Colletotrichum gloeosporioides. Penyakit ini umumnya menyerang daun, bunga, dan buah, dengan gejala berupa bercak hitam atau coklat yang dapat meluas dan menyebabkan jaringan membusuk.",
            "penanganan": [
                "Penyemprotan fungisida seperti mancozeb, carbendazim, atau azoxystrobin.",
                "Pengendalian biologis menggunakan agen hayati.",
                "Perlakuan panas pascapanen.",
                "Sanitasi tanaman yang terinfeksi."
            ]
        },

        "Bacterial Canker": {
            "nama": "Bacterial Canker",
            "deskripsi": "Bacterial canker merupakan penyakit akibat bakteri yang menyerang daun, batang, dan buah mangga.",
            "penanganan": [
                "Pemangkasan bagian tanaman yang terinfeksi.",
                "Sanitasi kebun secara berkala.",
                "Penggunaan bakterisida.",
                "Pengendalian biologis."
            ]
        },

        "Powdery Mildew": {
            "nama": "Powdery Mildew",
            "deskripsi": "Powdery mildew adalah penyakit jamur yang menyebabkan lapisan putih seperti tepung pada daun.",
            "penanganan": [
                "Penyemprotan fungisida sulfur.",
                "Mengurangi kelembapan lingkungan.",
                "Memastikan sinar matahari cukup.",
                "Membuang bagian yang terinfeksi."
            ]
        }

    }

    return data.get(label)


# ================= HALAMAN UTAMA =================
@app.route("/")
def index():
    return render_template("index.html")


# ================= DETEKSI =================
@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return "Tidak ada file yang diupload"

    file = request.files["image"]

    if file.filename == "":
        return "File belum dipilih"

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    file.save(filepath)

    label = "Tidak Terdeteksi"
    confidence = 0

    try:

        # LOAD MODEL DI DALAM FUNCTION
        model = YOLO("best.pt")

        results = model.predict(
            source=filepath,
            conf=CONF_THRESHOLD
        )

        boxes = results[0].boxes

        if boxes is not None and len(boxes) > 0:

            confs = boxes.conf.cpu().numpy()
            classes = boxes.cls.cpu().numpy()

            best_index = confs.argmax()
            best_conf = confs[best_index]

            if best_conf >= CONF_THRESHOLD:

                label_index = int(classes[best_index])
                label = model.names[label_index]
                confidence = float(best_conf)

        print("Hasil Deteksi:", label, confidence)

    except Exception as e:
        return f"Terjadi error saat prediksi: {e}"

    disease = get_recommendation(label)

    return render_template(
        "result.html",
        image=filename,
        disease=disease,
        label=label,
        confidence=round(confidence * 100, 2)
    )


# ================= RUN APP =================
if __name__ == "__main__":
    app.run(debug=True)