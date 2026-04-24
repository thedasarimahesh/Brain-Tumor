/**
 * Brain Tumor Detection - Frontend JavaScript
 * Handles file upload, API communication, and result display
 */

// API Configuration
const API_URL = 'http://localhost:5000/api';

// DOM Elements
const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const previewContainer = document.getElementById('previewContainer');
const previewImage = document.getElementById('previewImage');
const removeBtn = document.getElementById('removeBtn');
const analyzeBtn = document.getElementById('analyzeBtn');
const loadingOverlay = document.getElementById('loadingOverlay');
const resultsSection = document.getElementById('resultsSection');
const statusBadge = document.getElementById('statusBadge');
const diagnosisIcon = document.getElementById('diagnosisIcon');
const diagnosisText = document.getElementById('diagnosisText');
const confidenceBar = document.getElementById('confidenceBar');
const confidenceValue = document.getElementById('confidenceValue');
const warningMessage = document.getElementById('warningMessage');
const warningText = document.getElementById('warningText');
const newScanBtn = document.getElementById('newScanBtn');

// State
let selectedFile = null;

/**
 * Initialize event listeners
 */
function init() {
    // Click to upload
    dropZone.addEventListener('click', () => {
        fileInput.click();
    });
    
    // File input change
    fileInput.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (file) {
            handleFileSelect(file);
        }
    });
    
    // Drag and drop events
    dropZone.addEventListener('dragover', handleDragOver);
    dropZone.addEventListener('dragleave', handleDragLeave);
    dropZone.addEventListener('drop', handleDrop);
    
    // Remove button
    removeBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        resetUpload();
    });
    
    // Analyze button
    analyzeBtn.addEventListener('click', analyzeImage);
    
    // New scan button
    newScanBtn.addEventListener('click', resetAnalysis);
}

/**
 * Handle drag over event
 */
function handleDragOver(e) {
    e.preventDefault();
    e.stopPropagation();
    dropZone.classList.add('drag-over');
}

/**
 * Handle drag leave event
 */
function handleDragLeave(e) {
    e.preventDefault();
    e.stopPropagation();
    dropZone.classList.remove('drag-over');
}

/**
 * Handle drop event
 */
function handleDrop(e) {
    e.preventDefault();
    e.stopPropagation();
    dropZone.classList.remove('drag-over');
    
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFileSelect(files[0]);
    }
}

/**
 * Handle file selection
 */
function handleFileSelect(file) {
    // Validate file type
    const validTypes = ['image/jpeg', 'image/jpg', 'image/png'];
    if (!validTypes.includes(file.type)) {
        showError('Invalid file type. Please upload a JPG or PNG image.');
        return;
    }
    
    // Validate file size (10MB)
    const maxSize = 10 * 1024 * 1024;
    if (file.size > maxSize) {
        showError('File too large. Maximum size is 10MB.');
        return;
    }
    
    // Store the file
    selectedFile = file;
    
    // Display preview
    displayPreview(file);
}

/**
 * Display image preview
 */
function displayPreview(file) {
    const reader = new FileReader();
    
    reader.onload = (e) => {
        previewImage.src = e.target.result;
        previewContainer.style.display = 'block';
        analyzeBtn.disabled = false;
    };
    
    reader.onerror = () => {
        showError('Error reading file. Please try again.');
    };
    
    reader.readAsDataURL(file);
}

/**
 * Reset upload state
 */
function resetUpload() {
    selectedFile = null;
    fileInput.value = '';
    previewImage.src = '';
    previewContainer.style.display = 'none';
    analyzeBtn.disabled = true;
}

/**
 * Analyze the uploaded image
 */
async function analyzeImage() {
    if (!selectedFile) {
        showError('Please select an image first.');
        return;
    }
    
    // Show loading overlay
    showLoading(true);
    
    // Prepare form data
    const formData = new FormData();
    formData.append('file', selectedFile);
    
    try {
        // Send request to API
        const response = await fetch(`${API_URL}/predict`, {
            method: 'POST',
            body: formData
        });
        
        // Parse response
        const data = await response.json();
        
        // Hide loading
        showLoading(false);
        
        // Handle response
        if (response.ok) {
            displayResults(data);
        } else {
            showError(data.error || 'An error occurred during analysis.');
        }
        
    } catch (error) {
        showLoading(false);
        console.error('Error:', error);
        
        if (error.name === 'TypeError' && error.message.includes('fetch')) {
            showError('Cannot connect to the server. Please make sure the backend is running on port 5000.');
        } else {
            showError('An unexpected error occurred. Please try again.');
        }
    }
}

/**
 * Display analysis results
 */
function displayResults(data) {
    // Hide upload section results, show results section
    resultsSection.style.display = 'block';
    resultsSection.scrollIntoView({ behavior: 'smooth' });
    
    // Update status badge
    if (data.has_tumor) {
        statusBadge.textContent = 'Tumor Detected';
        statusBadge.className = 'status-badge has-tumor';
    } else {
        statusBadge.textContent = 'No Tumor';
        statusBadge.className = 'status-badge no-tumor';
    }
    
    // Update diagnosis icon
    diagnosisIcon.innerHTML = data.has_tumor ? 
        getIconSVG('alert', '#ef4444') : 
        getIconSVG('check', '#10b981');
    
    // Update diagnosis text
    diagnosisText.textContent = data.diagnosis;
    
    // Update confidence bar
    const confidence = data.confidence;
    confidenceBar.style.width = `${confidence}%`;
    confidenceValue.textContent = `${confidence.toFixed(1)}%`;
    
    // Color confidence bar based on result and confidence level
    confidenceBar.className = 'confidence-bar-fill';
    if (data.has_tumor) {
        confidenceBar.classList.add('has-tumor');
    } else if (confidence >= 70) {
        confidenceBar.classList.add('high-confidence');
    } else if (confidence < 60) {
        confidenceBar.classList.add('low-confidence');
    }
    
    // Show warning if present
    if (data.warning) {
        warningText.textContent = data.warning;
        warningMessage.style.display = 'flex';
    } else {
        warningMessage.style.display = 'none';
    }
}

/**
 * Reset for new analysis
 */
function resetAnalysis() {
    // Hide results
    resultsSection.style.display = 'none';
    
    // Reset upload
    resetUpload();
    
    // Reset confidence bar
    confidenceBar.style.width = '0%';
    
    // Scroll to top
    window.scrollTo({ top: 0, behavior: 'smooth' });
}

/**
 * Show/hide loading overlay
 */
function showLoading(show) {
    loadingOverlay.style.display = show ? 'flex' : 'none';
}

/**
 * Show error message
 */
function showError(message) {
    alert(message);
}

/**
 * Get icon SVG
 */
function getIconSVG(type, color) {
    const icons = {
        check: `
            <svg width="80" height="80" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                <circle cx="12" cy="12" r="10" stroke="${color}" stroke-width="2" fill="none"/>
                <path d="M8 12L11 15L16 9" stroke="${color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
        `,
        alert: `
            <svg width="80" height="80" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                <circle cx="12" cy="12" r="10" stroke="${color}" stroke-width="2" fill="none"/>
                <path d="M12 8V12M12 16H12.01" stroke="${color}" stroke-width="2" stroke-linecap="round"/>
            </svg>
        `
    };
    
    return icons[type] || '';
}

/**
 * Check API health on page load
 */
async function checkAPIHealth() {
    try {
        const response = await fetch(`${API_URL}/health`);
        const data = await response.json();
        
        if (data.status === 'healthy') {
            console.log('✅ API is healthy');
            console.log('Model loaded:', data.model_loaded);
            
            if (!data.model_loaded) {
                console.warn('⚠️  Model not loaded yet. It will load on first prediction.');
            }
        }
    } catch (error) {
        console.warn('⚠️  Could not connect to API. Make sure the backend is running.');
        console.log('Start the backend with: python app.py');
    }
}

// Initialize on page load
document.addEventListener('DOMContentLoaded', () => {
    init();
    checkAPIHealth();
    console.log('Brain Tumor Detection System - Frontend Loaded');
});
