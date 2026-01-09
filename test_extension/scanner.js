// CONFIGURATION
const CONFIG = {
    INDEX_FAKE: 0,
    PEAK_THRESHOLD: 0.80,
    GLOBAL_THRESHOLD: 0.50,
    SEQ_LEN: 20,
    IMG_SIZE: 112,
    SKIP_FRAMES: 2,
    MEAN: [0.485, 0.456, 0.406],
    STD: [0.229, 0.224, 0.225]
};

// GLOBAL STATE
let session = null;
let frameBuffer = [];
let maxPeak = 0;
let frameCount = 0;
let isProcessing = false;

// DOM ELEMENTS
const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('video-upload');
const videoPlayer = document.getElementById('main-video');
const overlay = document.getElementById('overlay');
const engineBadge = document.getElementById('engine-status');

// 1. INITIALIZE WASM ENGINE
async function init() {
    try {
        // CRITICAL: Disable Web Workers (they don't work in Chrome Extensions due to CSP)
        ort.env.wasm.numThreads = 1;
        ort.env.wasm.proxy = false;
        
        // Set WASM paths to extension directory
        ort.env.wasm.wasmPaths = chrome.runtime.getURL("lib/");
        
        console.log("🔧 ONNX Config:", {
            threads: ort.env.wasm.numThreads,
            proxy: ort.env.wasm.proxy,
            wasmPaths: ort.env.wasm.wasmPaths
        });

        const modelPath = chrome.runtime.getURL('models/deepfake_temporal_20.onnx');
        console.log("📦 Loading model from:", modelPath);
        
        // First, verify the model file exists and is accessible
        engineBadge.innerText = "DOWNLOADING MODEL...";
        const response = await fetch(modelPath);
        
        if (!response.ok) {
            throw new Error(`Model file not found (HTTP ${response.status}). Make sure 'models/deepfake_temporal_20.onnx' exists in your extension folder.`);
        }
        
        const modelBuffer = await response.arrayBuffer();
        const sizeInMB = (modelBuffer.byteLength / 1024 / 1024).toFixed(2);
        console.log(`✅ Model downloaded: ${sizeInMB} MB`);
        
        if (modelBuffer.byteLength < 1000) {
            throw new Error(`Model file too small (${modelBuffer.byteLength} bytes). File may be corrupted or empty.`);
        }
        
        // Check WASM files
        console.log("🔍 Checking WASM files...");
        const wasmPath = chrome.runtime.getURL('lib/ort-wasm.wasm');
        const wasmCheck = await fetch(wasmPath);
        if (!wasmCheck.ok) {
            throw new Error(`WASM file not found: lib/ort-wasm.wasm (HTTP ${wasmCheck.status}). Make sure WASM files are in the lib/ folder.`);
        }
        console.log("✅ WASM files accessible");
        
        // Now load the model
        engineBadge.innerText = "LOADING MODEL...";
        console.log("🔄 Creating inference session...");
        session = await ort.InferenceSession.create(modelBuffer, {
            executionProviders: ['wasm'],
            graphOptimizationLevel: 'all',
            executionMode: 'sequential'
        });

        console.log("📊 Model Info:", {
            inputs: session.inputNames,
            outputs: session.outputNames
        });

        engineBadge.innerText = "READY (WASM)";
        engineBadge.className = "badge success";
        console.log("✅ Engine Ready - Model loaded successfully");

    } catch (e) {
        console.error("❌ WASM LOAD ERROR:", e);
        console.error("Error type:", e.constructor.name);
        console.error("Error message:", e.message);
        console.error("Error stack:", e.stack);
        console.error("Full error object:", JSON.stringify(e, Object.getOwnPropertyNames(e)));
        
        engineBadge.innerText = "LOAD FAILED";
        engineBadge.style.background = "red";
        
        let errorMsg = "Model Load Failed!\n\n";
        errorMsg += "Error Code: " + (e.code || "unknown") + "\n";
        errorMsg += "Error Type: " + e.constructor.name + "\n\n";
        
        if (e.message) {
            errorMsg += "Message: " + e.message + "\n\n";
        }
        
        errorMsg += "Possible issues:\n";
        errorMsg += "1. Model file missing or corrupted\n";
        errorMsg += "2. WASM files missing from lib/ folder\n";
        errorMsg += "3. Model incompatible with ONNX Runtime Web\n";
        errorMsg += "4. Model opset version too new\n\n";
        errorMsg += "Check Console (F12) for full details.";
        
        alert(errorMsg);
    }
}

// 2. FILE UPLOAD HANDLERS
dropZone.addEventListener('click', () => fileInput.click());

dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.style.borderColor = '#fff';
});

dropZone.addEventListener('dragleave', (e) => {
    e.preventDefault();
    dropZone.style.borderColor = '#444';
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.style.borderColor = '#444';
    handleFile(e.dataTransfer.files[0]);
});

fileInput.addEventListener('change', (e) => {
    handleFile(e.target.files[0]);
});

function handleFile(file) {
    if (!file || !file.type.startsWith('video/')) {
        alert("Please upload a valid video file (MP4, WebM, MOV)");
        return;
    }
    
    if (!session) {
        alert("Model is still loading. Please wait...");
        return;
    }
    
    // Reset State
    frameBuffer = [];
    maxPeak = 0;
    frameCount = 0;
    
    // UI Swap
    dropZone.style.display = 'none';
    document.getElementById('video-wrapper').style.display = 'block';
    document.getElementById('metrics').style.display = 'flex';
    
    // Load Video Blob
    const url = URL.createObjectURL(file);
    videoPlayer.src = url;
    videoPlayer.play();
}

// 3. PREPROCESSING
function preprocess(ctx) {
    const imageData = ctx.getImageData(0, 0, CONFIG.IMG_SIZE, CONFIG.IMG_SIZE).data;
    const float32Data = new Float32Array(3 * CONFIG.IMG_SIZE * CONFIG.IMG_SIZE);

    for (let i = 0, j = 0; i < imageData.length; i += 4, j++) {
        float32Data[j] = ((imageData[i] / 255.0) - CONFIG.MEAN[0]) / CONFIG.STD[0]; 
        float32Data[j + 12544] = ((imageData[i+1] / 255.0) - CONFIG.MEAN[1]) / CONFIG.STD[1];
        float32Data[j + 25088] = ((imageData[i+2] / 255.0) - CONFIG.MEAN[2]) / CONFIG.STD[2];
    }
    return float32Data;
}

// 4. SCANNING LOOP
async function scanFrame() {
    if (videoPlayer.paused || videoPlayer.ended || !session) return;

    frameCount++;
    if (frameCount % CONFIG.SKIP_FRAMES !== 0) {
        requestAnimationFrame(scanFrame);
        return;
    }

    if (isProcessing) {
        requestAnimationFrame(scanFrame);
        return;
    }

    isProcessing = true;

    try {
        // Capture Frame
        const canvas = new OffscreenCanvas(CONFIG.IMG_SIZE, CONFIG.IMG_SIZE);
        const ctx = canvas.getContext('2d', { willReadFrequently: true });
        ctx.drawImage(videoPlayer, 0, 0, CONFIG.IMG_SIZE, CONFIG.IMG_SIZE);
        
        // Process
        const tensorData = preprocess(ctx);
        frameBuffer.push(tensorData);
        if (frameBuffer.length > CONFIG.SEQ_LEN) frameBuffer.shift();

        // Inference
        if (frameBuffer.length === CONFIG.SEQ_LEN) {
            const batchData = new Float32Array(CONFIG.SEQ_LEN * 3 * CONFIG.IMG_SIZE * CONFIG.IMG_SIZE);
            for (let i = 0; i < CONFIG.SEQ_LEN; i++) {
                batchData.set(frameBuffer[i], i * (3 * CONFIG.IMG_SIZE * CONFIG.IMG_SIZE));
            }

            const input = new ort.Tensor('float32', batchData, [1, CONFIG.SEQ_LEN, 3, CONFIG.IMG_SIZE, CONFIG.IMG_SIZE]);
            
            const results = await session.run({ [session.inputNames[0]]: input });
            const logits = results[session.outputNames[0]].data;
            
            // Softmax
            const exps = [Math.exp(logits[0]), Math.exp(logits[1])];
            const sum = exps[0] + exps[1];
            const probFake = exps[CONFIG.INDEX_FAKE] / sum;

            // Metrics Update
            if (probFake > maxPeak) maxPeak = probFake;
            updateUI(probFake);
        } else {
            updateUI(-1); // Buffering
        }
    } catch (e) {
        console.error("Inference error:", e);
    }

    isProcessing = false;
    requestAnimationFrame(scanFrame);
}

// 5. METRICS UPDATE
function updateUI(score) {
    const liveScoreEl = document.getElementById('live-score');
    const peakScoreEl = document.getElementById('peak-score');
    const verdictEl = document.getElementById('verdict-text');

    if (score === -1) {
        overlay.innerText = `BUFFERING (${frameBuffer.length}/${CONFIG.SEQ_LEN})`;
        overlay.style.borderLeftColor = 'orange';
        liveScoreEl.innerText = "BUFFERING";
    } else {
        // Overlay Logic
        const isFake = score > CONFIG.GLOBAL_THRESHOLD;
        const color = isFake ? '#ff4444' : '#00C851';
        
        overlay.style.borderLeftColor = color;
        overlay.style.color = color;
        overlay.innerText = isFake ? `⚠️ FAKE: ${(score*100).toFixed(0)}%` : `✅ REAL: ${((1-score)*100).toFixed(0)}%`;

        // Dashboard Logic
        liveScoreEl.innerText = `${(score*100).toFixed(1)}%`;
        liveScoreEl.style.color = color;

        peakScoreEl.innerText = `${(maxPeak*100).toFixed(1)}%`;
        if (maxPeak > CONFIG.PEAK_THRESHOLD) {
            peakScoreEl.style.color = '#ff4444';
            verdictEl.innerText = "DEEPFAKE DETECTED";
            verdictEl.style.color = '#ff4444';
        } else {
            peakScoreEl.style.color = '#fff';
            verdictEl.innerText = "ANALYZING...";
            verdictEl.style.color = '#aaa';
        }
    }
}

// EVENT LISTENERS
videoPlayer.addEventListener('play', () => scanFrame());

// STARTUP
init();