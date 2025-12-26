import os
import numpy as np
import cv2
import joblib
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from skimage.feature import graycomatrix, graycoprops
from skimage import feature
import json

# Inisialisasi Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# Buat folder uploads jika belum ada
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('models', exist_ok=True)

# Allowed extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'gif'}

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Fungsi ekstraksi fitur (sama seperti di notebook)
def extract_texture_features(image_gray):
    """Ekstraksi fitur tekstur menggunakan GLCM"""
    image_gray = (image_gray * 255).astype(np.uint8)
    
    glcm = graycomatrix(image_gray, 
                        distances=[1], 
                        angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                        symmetric=True, 
                        normed=True)
    
    contrast = graycoprops(glcm, 'contrast').mean()
    correlation = graycoprops(glcm, 'correlation').mean()
    energy = graycoprops(glcm, 'energy').mean()
    homogeneity = graycoprops(glcm, 'homogeneity').mean()
    
    return [contrast, correlation, energy, homogeneity]

def extract_color_features(image):
    """Ekstraksi fitur warna menggunakan histogram RGB dan HSV"""
    # RGB Histogram
    rgb_features = []
    for i in range(3):
        hist = cv2.calcHist([image], [i], None, [16], [0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        rgb_features.extend(hist)
    
    # Convert to HSV
    hsv_image = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    
    # HSV Histogram
    hsv_features = []
    for i in range(3):
        hist = cv2.calcHist([hsv_image], [i], None, [16], [0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        hsv_features.extend(hist)
    
    # Color moments
    hsv_mean = np.mean(hsv_image, axis=(0, 1))
    hsv_std = np.std(hsv_image, axis=(0, 1))
    color_moments = np.concatenate([hsv_mean, hsv_std])
    
    return rgb_features + hsv_features + list(color_moments)

def extract_symmetry_features(image_gray):
    """Ekstraksi fitur simetri menggunakan analisis Fourier"""
    f_transform = np.fft.fft2(image_gray)
    f_shift = np.fft.fftshift(f_transform)
    magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1)
    
    height, width = image_gray.shape
    center_h, center_w = height // 2, width // 2
    
    # Horizontal symmetry
    left_half = magnitude_spectrum[:, :center_w]
    right_half = magnitude_spectrum[:, center_w:]
    right_half_flipped = np.fliplr(right_half)
    horizontal_sym = np.corrcoef(left_half.flatten(), 
                                 right_half_flipped.flatten())[0, 1]
    
    # Vertical symmetry
    top_half = magnitude_spectrum[:center_h, :]
    bottom_half = magnitude_spectrum[center_h:, :]
    bottom_half_flipped = np.flipud(bottom_half)
    vertical_sym = np.corrcoef(top_half.flatten(), 
                               bottom_half_flipped.flatten())[0, 1]
    
    return [horizontal_sym, vertical_sym]

def extract_shape_features(image_gray):
    """Ekstraksi fitur bentuk menggunakan edge detection"""
    edges = feature.canny(image_gray, sigma=2)
    edge_density = np.sum(edges) / edges.size
    
    edges_uint8 = (edges * 255).astype(np.uint8)
    contours, _ = cv2.findContours(edges_uint8, 
                                   cv2.RETR_EXTERNAL, 
                                   cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) > 0:
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        perimeter = cv2.arcLength(largest_contour, True)
        hu_moments = cv2.HuMoments(cv2.moments(largest_contour)).flatten()
        
        if perimeter > 0:
            circularity = 4 * np.pi * area / (perimeter ** 2)
        else:
            circularity = 0
            
        shape_features = [edge_density, area, perimeter, circularity]
        shape_features.extend(hu_moments)
    else:
        shape_features = [edge_density] + [0] * 11
    
    return shape_features

def extract_all_features(image_path):
    """Ekstraksi semua fitur dari gambar"""
    try:
        image = cv2.imread(image_path)
        if image is None:
            return None
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        image_gray = image_gray / 255.0
        
        texture_features = extract_texture_features(image_gray)
        color_features = extract_color_features(image)
        symmetry_features = extract_symmetry_features(image_gray)
        shape_features = extract_shape_features(image_gray)
        
        all_features = (texture_features + color_features + 
                       symmetry_features + shape_features)
        
        return np.array(all_features)
    except Exception as e:
        print(f"Error extracting features: {e}")
        return None

# Load model
# Di bagian load_model() di app.py, ubah menjadi:

def load_model():
    """Load model SVM dan komponen pendukung"""
    try:
        # Coba load dari file lengkap
        model_path = 'web_model/complete_batik_model.pkl'
        if os.path.exists(model_path):
            complete_model = joblib.load(model_path)
            
            # Ekstraksi komponen
            model = complete_model['svm_model']
            feature_extractor = complete_model['feature_extractor']
            label_encoder_info = complete_model['label_encoder']
            
            return {
                'model': model,
                'scaler': feature_extractor['scaler'],
                'pca': feature_extractor['pca'],
                'label_encoder': label_encoder_info['encoder'],
                'feature_names': feature_extractor['feature_names'],
                'best_params': complete_model['model_metadata']['best_params'],
                'accuracy': complete_model['model_metadata']['accuracy']
            }
        else:
            # Fallback ke file lama
            print("Complete model not found, trying separate files...")
            feature_extractor = joblib.load('feature_extractor.pkl')
            label_encoder_info = joblib.load('label_encoder.pkl')
            
            # Untuk model SVM, perlu load dari file lain
            # Anda perlu menyimpan model SVM terpisah juga
            return {
                'scaler': feature_extractor['scaler'],
                'pca': feature_extractor['pca'],
                'label_encoder': label_encoder_info['encoder'],
                'feature_names': feature_extractor['feature_names']
            }
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

# Load model saat aplikasi dimulai
model_data = load_model()

# Route utama
@app.route('/')
def index():
    return render_template('index.html')

# Route untuk klasifikasi
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        try:
            # Simpan file
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Ekstraksi fitur
            features = extract_all_features(filepath)
            
            if features is None:
                return jsonify({'error': 'Could not process image'}), 400
            
            # Prediksi
            if model_data:
                scaler = model_data['scaler']
                pca = model_data['pca']
                model = model_data['model']
                label_encoder = model_data['label_encoder']
                
                # Preprocessing
                features_scaled = scaler.transform([features])
                features_pca = pca.transform(features_scaled)
                
                # Prediksi
                prediction_encoded = model.predict(features_pca)[0]
                prediction_proba = model.predict_proba(features_pca)[0]
                
                # Get class name
                predicted_class = label_encoder.inverse_transform([prediction_encoded])[0]
                
                # Get top 3 predictions
                top_3_indices = np.argsort(prediction_proba)[-3:][::-1]
                top_3_classes = label_encoder.inverse_transform(top_3_indices)
                top_3_probs = prediction_proba[top_3_indices]
                
                # Format response
                result = {
                    'success': True,
                    'predicted_class': predicted_class,
                    'confidence': float(prediction_proba[prediction_encoded]),
                    'top_predictions': [
                        {'class': cls, 'probability': float(prob)}
                        for cls, prob in zip(top_3_classes, top_3_probs)
                    ],
                    'filename': filename
                }
                
                return jsonify(result)
            else:
                return jsonify({'error': 'Model not loaded'}), 500
                
        except Exception as e:
            print(f"Prediction error: {e}")
            return jsonify({'error': str(e)}), 500
    
    return jsonify({'error': 'File type not allowed'}), 400

# Route untuk informasi model
@app.route('/model-info')
def model_info():
    if model_data:
        info = {
            'model_type': 'SVM with RBF Kernel',
            'best_params': model_data.get('best_params', {}),
            'accuracy': model_data.get('accuracy', 0),
            'timestamp': model_data.get('timestamp', ''),
            'classes': model_data.get('feature_names', [])
        }
        return jsonify(info)
    return jsonify({'error': 'Model not loaded'}), 500

# Route untuk info batik
@app.route('/batik-info/<class_name>')
def batik_info(class_name):
    # Informasi tentang jenis batik
    batik_info = {
        'batik-parang': {
            'name': 'Batik Parang',
            'origin': 'Jawa Tengah & Yogyakarta',
            'meaning': 'Melambangkan panjatan doa untuk keselamatan',
            'characteristics': 'Motif seperti ombak laut, diagonal',
            'colors': 'Coklat, hitam, putih'
        },
        'batik-kawung': {
            'name': 'Batik Kawung',
            'origin': 'Yogyakarta',
            'meaning': 'Melambangkan kesempurnaan dan keabadian',
            'characteristics': 'Motif bulat seperti buah aren',
            'colors': 'Coklat, krem, hitam'
        },
        'batik-megamendung': {
            'name': 'Batik Megamendung',
            'origin': 'Cirebon',
            'meaning': 'Melambangkan kesuburan dan kemakmuran',
            'characteristics': 'Motif awan dengan warna cerah',
            'colors': 'Biru, merah, hijau'
        }
        # Tambahkan info untuk kelas lainnya
    }
    
    if class_name in batik_info:
        return jsonify(batik_info[class_name])
    return jsonify({'error': 'Class not found'}), 404

# Route untuk demo dengan gambar sample
@app.route('/demo-samples')
def demo_samples():
    samples = []
    samples_dir = 'static/samples'
    
    if os.path.exists(samples_dir):
        for filename in os.listdir(samples_dir):
            if allowed_file(filename):
                samples.append({
                    'name': filename,
                    'path': f'/static/samples/{filename}',
                    'type': filename.split('-')[0] if '-' in filename else 'unknown'
                })
    
    return jsonify({'samples': samples[:6]})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)