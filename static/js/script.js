// DOM Elements
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const imagePreview = document.getElementById('imagePreview');
const previewContainer = document.getElementById('previewContainer');
const removeBtn = document.getElementById('removeBtn');
const predictBtn = document.getElementById('predictBtn');
const demoBtn = document.getElementById('demoBtn');
const resultContent = document.getElementById('resultContent');
const resultDetails = document.getElementById('resultDetails');
const batikInfo = document.getElementById('batikInfo');
const sampleModal = document.getElementById('sampleModal');
const closeModal = document.getElementById('closeModal');
const sampleGrid = document.getElementById('sampleGrid');
const loadingOverlay = document.getElementById('loadingOverlay');
const modelAccuracy = document.getElementById('modelAccuracy');
const modelClasses = document.getElementById('modelClasses');

// Event Listeners
document.addEventListener('DOMContentLoaded', () => {
    loadModelInfo();
    loadBatikInfo();
});

// Upload area click
uploadArea.addEventListener('click', () => {
    fileInput.click();
});

// File input change
fileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) {
        handleFileSelect(file);
    }
});

// Drag and drop
uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.style.backgroundColor = 'rgba(210, 105, 30, 0.1)';
    uploadArea.style.borderColor = 'var(--primary-color)';
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.style.backgroundColor = '';
    uploadArea.style.borderColor = '';
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.style.backgroundColor = '';
    uploadArea.style.borderColor = '';
    
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
        handleFileSelect(file);
    } else {
        showNotification('Silakan unggah file gambar', 'error');
    }
});

// Remove image
removeBtn.addEventListener('click', () => {
    clearPreview();
});

// Predict button
predictBtn.addEventListener('click', async () => {
    const file = fileInput.files[0];
    if (file) {
        await predictImage(file);
    }
});

// Demo button
demoBtn.addEventListener('click', async () => {
    await loadSampleImages();
    sampleModal.classList.add('active');
});

// Close modal
closeModal.addEventListener('click', () => {
    sampleModal.classList.remove('active');
});

// Close modal on outside click
sampleModal.addEventListener('click', (e) => {
    if (e.target === sampleModal) {
        sampleModal.classList.remove('active');
    }
});

// Functions
function handleFileSelect(file) {
    if (!file.type.match('image.*')) {
        showNotification('Silakan unggah file gambar', 'error');
        return;
    }
    
    if (file.size > 5 * 1024 * 1024) {
        showNotification('Ukuran file maksimal 5MB', 'error');
        return;
    }
    
    const reader = new FileReader();
    reader.onload = (e) => {
        imagePreview.src = e.target.result;
        previewContainer.style.display = 'block';
        predictBtn.disabled = false;
    };
    reader.readAsDataURL(file);
}

function clearPreview() {
    imagePreview.src = '';
    previewContainer.style.display = 'none';
    fileInput.value = '';
    predictBtn.disabled = true;
    resultDetails.style.display = 'none';
    resultContent.querySelector('.empty-state').style.display = 'block';
}

async function predictImage(file) {
    showLoading(true);
    
    const formData = new FormData();
    formData.append('file', file);
    
    try {
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });
        
        const result = await response.json();
        
        if (result.success) {
            displayResult(result);
            await loadBatikInfo(result.predicted_class);
        } else {
            showNotification(result.error || 'Terjadi kesalahan', 'error');
        }
    } catch (error) {
        console.error('Prediction error:', error);
        showNotification('Gagal menghubungi server', 'error');
    } finally {
        showLoading(false);
    }
}

function displayResult(result) {
    resultContent.querySelector('.empty-state').style.display = 'none';
    resultDetails.style.display = 'block';
    
    // Confidence level
    let confidenceClass = 'low';
    if (result.confidence > 0.7) confidenceClass = 'high';
    else if (result.confidence > 0.5) confidenceClass = 'medium';
    
    // Build result HTML
    let resultHTML = `
        <div class="prediction-result">
            <div class="result-header">
                <div class="result-title">
                    <h3>${result.predicted_class}</h3>
                    <p>Jenis batik terprediksi</p>
                </div>
                <div class="confidence ${confidenceClass}">
                    ${(result.confidence * 100).toFixed(1)}% Keyakinan
                </div>
            </div>
            
            <div class="prediction-list">
    `;
    
    // Add top predictions
    result.top_predictions.forEach((pred, index) => {
        const isMain = index === 0;
        const barWidth = pred.probability * 100;
        
        resultHTML += `
            <div class="prediction-item ${isMain ? 'main' : ''}">
                <span class="class-name">${pred.class}</span>
                <div class="probability-bar">
                    <div class="probability-fill" style="width: ${barWidth}%"></div>
                </div>
                <span class="probability-value">${(pred.probability * 100).toFixed(1)}%</span>
            </div>
        `;
    });
    
    resultHTML += `
            </div>
        </div>
    `;
    
    resultDetails.innerHTML = resultHTML;
}

async function loadModelInfo() {
    try {
        const response = await fetch('/model-info');
        const data = await response.json();
        
        if (!data.error) {
            modelAccuracy.textContent = `${(data.accuracy * 100).toFixed(1)}%`;
            modelClasses.textContent = `${data.classes.length} jenis batik`;
        }
    } catch (error) {
        console.error('Error loading model info:', error);
    }
}

async function loadBatikInfo(selectedClass = null) {
    try {
        let infoHTML = '';
        
        if (selectedClass) {
            // Load info for specific class
            const response = await fetch(`/batik-info/${selectedClass}`);
            const data = await response.json();
            
            if (!data.error) {
                infoHTML = `
                    <div class="info-card">
                        <h3>${data.name}</h3>
                        <p><span class="label">Asal:</span> ${data.origin}</p>
                        <p><span class="label">Makna:</span> ${data.meaning}</p>
                        <p><span class="label">Ciri Khas:</span> ${data.characteristics}</p>
                        <p><span class="label">Warna Dominan:</span> ${data.colors}</p>
                    </div>
                `;
            }
        } else {
            // Load general batik info
            const classes = ['batik-parang', 'batik-kawung', 'batik-megamendung'];
            
            for (const className of classes) {
                const response = await fetch(`/batik-info/${className}`);
                const data = await response.json();
                
                if (!data.error) {
                    infoHTML += `
                        <div class="info-card">
                            <h3>${data.name}</h3>
                            <p><span class="label">Asal:</span> ${data.origin}</p>
                            <p><span class="label">Makna:</span> ${data.meaning}</p>
                        </div>
                    `;
                }
            }
        }
        
        batikInfo.innerHTML = infoHTML;
    } catch (error) {
        console.error('Error loading batik info:', error);
    }
}

async function loadSampleImages() {
    try {
        const response = await fetch('/demo-samples');
        const data = await response.json();
        
        if (data.samples && data.samples.length > 0) {
            let sampleHTML = '';
            
            data.samples.forEach(sample => {
                sampleHTML += `
                    <div class="sample-item" onclick="useSampleImage('${sample.path}', '${sample.type}')">
                        <img src="${sample.path}" alt="${sample.name}">
                        <p>${sample.type}</p>
                    </div>
                `;
            });
            
            sampleGrid.innerHTML = sampleHTML;
        } else {
            sampleGrid.innerHTML = '<p>Tidak ada sample gambar tersedia</p>';
        }
    } catch (error) {
        console.error('Error loading samples:', error);
    }
}

function useSampleImage(imagePath, type) {
    // Create a file object from sample image
    fetch(imagePath)
        .then(response => response.blob())
        .then(blob => {
            const file = new File([blob], `sample-${type}.jpg`, { type: 'image/jpeg' });
            
            // Create a DataTransfer object to set the file input
            const dataTransfer = new DataTransfer();
            dataTransfer.items.add(file);
            fileInput.files = dataTransfer.files;
            
            // Update preview
            imagePreview.src = imagePath;
            previewContainer.style.display = 'block';
            predictBtn.disabled = false;
            
            // Close modal
            sampleModal.classList.remove('active');
            
            showNotification(`Menggunakan sample ${type}`, 'success');
        })
        .catch(error => {
            console.error('Error loading sample:', error);
            showNotification('Gagal memuat sample', 'error');
        });
}

function showLoading(show) {
    if (show) {
        loadingOverlay.classList.add('active');
    } else {
        loadingOverlay.classList.remove('active');
    }
}

function showNotification(message, type = 'info') {
    // Remove existing notification
    const existingNotification = document.querySelector('.notification');
    if (existingNotification) {
        existingNotification.remove();
    }
    
    // Create notification
    const notification = document.createElement('div');
    notification.className = `notification ${type}`;
    notification.innerHTML = `
        <i class="fas fa-${type === 'success' ? 'check-circle' : type === 'error' ? 'exclamation-circle' : 'info-circle'}"></i>
        <span>${message}</span>
    `;
    
    // Add styles
    notification.style.cssText = `
        position: fixed;
        top: 20px;
        right: 20px;
        background: ${type === 'success' ? 'var(--success-color)' : type === 'error' ? 'var(--danger-color)' : 'var(--primary-color)'};
        color: white;
        padding: 15px 20px;
        border-radius: var(--border-radius);
        display: flex;
        align-items: center;
        gap: 10px;
        box-shadow: var(--shadow);
        z-index: 10000;
        animation: slideIn 0.3s ease;
    `;
    
    document.body.appendChild(notification);
    
    // Remove after 3 seconds
    setTimeout(() => {
        notification.style.animation = 'slideOut 0.3s ease';
        setTimeout(() => notification.remove(), 300);
    }, 3000);
    
    // Add keyframes for animation
    if (!document.querySelector('#notification-styles')) {
        const style = document.createElement('style');
        style.id = 'notification-styles';
        style.textContent = `
            @keyframes slideIn {
                from { transform: translateX(100%); opacity: 0; }
                to { transform: translateX(0); opacity: 1; }
            }
            @keyframes slideOut {
                from { transform: translateX(0); opacity: 1; }
                to { transform: translateX(100%); opacity: 0; }
            }
        `;
        document.head.appendChild(style);
    }
}

// Initialize
loadBatikInfo();