import os
from flask import Flask, render_template, request, send_from_directory
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from werkzeug.utils import secure_filename

# 🔹 Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# 🔹 Choisir le modèle à charger
# Pour MobileNetV2
model = load_model('mobilenet_mask.h5')  

# Pour CNN simple, décommentez cette ligne et commentez la précédente
# model = load_model('simple_cnn_mask.h5')

# 🔹 Fonctions utilitaires
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def predict_mask(img_path):
    # Ajuster la taille selon le modèle
    input_shape = model.input_shape  # (None, H, W, 3)
    target_size = (input_shape[1], input_shape[2])

    # Charger et prétraiter l'image
    img = image.load_img(img_path, target_size=target_size)
    x = image.img_to_array(img)/255.0
    x = np.expand_dims(x, axis=0)
    
    # Prédiction
    pred = model.predict(x)
    classes = ['With Mask', 'Without Mask']
    return classes[np.argmax(pred)]

# 🔹 Route pour servir les images uploadées
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

# 🔹 Route principale
@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    color = None
    filename = None
    if request.method == 'POST':
        if 'file' not in request.files:
            return render_template('index.html', result=result)
        file = request.files['file']
        if file.filename == '':
            return render_template('index.html', result=result)
        if file and allowed_file(file.filename):
            os.makedirs(UPLOAD_FOLDER, exist_ok=True)
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            result = predict_mask(filepath)
            # Définir couleur selon la prédiction
            if result == 'With Mask':
                color = 'green'
            else:
                color = 'red'
    return render_template('index.html', filename=filename, result=result, color=color)

if __name__ == '__main__':
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    app.run(debug=True)
