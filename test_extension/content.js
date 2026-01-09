// =========================================================
// 🛡️ DEEPFAKE DEFENSE: WASM CLIENT (MANUAL TRIGGER)
// =========================================================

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

// Global State
let session = null;
// We map video elements to their specific frame buffers so we can scan multiple videos
const videoStateMap = new WeakMap(); 

// 1. INITIALIZE ONNX RUNTIME (WASM BACKEND)
async function initWasmEngine() {
    try {
        // CRITICAL: Disable Web Workers for Chrome Extension compatibility
        ort.env.wasm.numThreads = 1;
        ort.env.wasm.proxy = false;
        
        const modelPath = chrome.runtime.getURL('models/deepfake_temporal_20.onnx');
        
        // Set WASM path
        ort.env.wasm.wasmPaths = chrome.runtime.getURL('lib/');
        
        session = await ort.InferenceSession.create(modelPath, {
            executionProviders: ['wasm'], 
            graphOptimizationLevel: 'all',
            enableCpuMemArena: true,
            executionMode: 'sequential'
        });
        console.log("✅ Deepfake Defense: AI Engine Ready");
    } catch (e) {
        console.error("❌ Engine Init Failed:", e);
    }
}

// 2. PREPROCESSING
function getTensorFromVideo(videoCtx) {
    const imageData = videoCtx.getImageData(0, 0, CONFIG.IMG_SIZE, CONFIG.IMG_SIZE).data;
    const float32Data = new Float32Array(3 * CONFIG.IMG_SIZE * CONFIG.IMG_SIZE);

    for (let i = 0, j = 0; i < imageData.length; i += 4, j++) {
        float32Data[j] = ((imageData[i] / 255.0) - CONFIG.MEAN[0]) / CONFIG.STD[0]; 
        float32Data[j + (112*112)] = ((imageData[i+1] / 255.0) - CONFIG.MEAN[1]) / CONFIG.STD[1];
        float32Data[j + (112*112*2)] = ((imageData[i+2] / 255.0) - CONFIG.MEAN[2]) / CONFIG.STD[2];
    }
    return float32Data;
}

// 3. SCANNING LOGIC
async function scanFrame(video, statusLabel) {
    if (!session) return;

    // Retrieve state for THIS specific video
    let state = videoStateMap.get(video);
    if (!state) return; // Should not happen if initialized correctly

    if (state.isProcessing) return;
    
    state.frameCounter++;
    if (state.frameCounter % CONFIG.SKIP_FRAMES !== 0) return;

    state.isProcessing = true;

    try {
        // Fast Capture
        const canvas = new OffscreenCanvas(CONFIG.IMG_SIZE, CONFIG.IMG_SIZE);
        const ctx = canvas.getContext('2d', { willReadFrequently: true });
        ctx.drawImage(video, 0, 0, CONFIG.IMG_SIZE, CONFIG.IMG_SIZE);
        
        const tensorData = getTensorFromVideo(ctx);

        // Update Buffer
        state.buffer.push(tensorData);
        if (state.buffer.length > CONFIG.SEQ_LEN) state.buffer.shift();

        // Inference
        if (state.buffer.length === CONFIG.SEQ_LEN) {
            const batchData = new Float32Array(CONFIG.SEQ_LEN * 3 * CONFIG.IMG_SIZE * CONFIG.IMG_SIZE);
            for (let i = 0; i < CONFIG.SEQ_LEN; i++) {
                batchData.set(state.buffer[i], i * (3 * CONFIG.IMG_SIZE * CONFIG.IMG_SIZE));
            }

            const input = new ort.Tensor('float32', batchData, [1, CONFIG.SEQ_LEN, 3, CONFIG.IMG_SIZE, CONFIG.IMG_SIZE]);
            const feeds = { [session.inputNames[0]]: input };
            const output = await session.run(feeds);
            const logits = output[session.outputNames[0]].data;

            // Softmax
            const exps = [Math.exp(logits[0]), Math.exp(logits[1])];
            const sum = exps[0] + exps[1];
            const probFake = exps[CONFIG.INDEX_FAKE] / sum;

            updateStatusUI(statusLabel, probFake, false);
        } else {
            updateStatusUI(statusLabel, -1, false); // Buffering
        }
    } catch (e) {
        console.error("Frame Error:", e);
    }

    state.isProcessing = false;
}

// 4. UI MANAGERS
function updateStatusUI(label, score, isBuffering) {
    if (score === -1) {
        label.style.backgroundColor = 'rgba(255, 165, 0, 0.9)'; // Orange
        label.innerText = `⏳ FILLING BUFFER...`;
    } else {
        if (score > CONFIG.PEAK_THRESHOLD) {
            label.style.backgroundColor = 'rgba(255, 0, 0, 0.95)'; // Red
            label.innerText = `⚠️ DEEPFAKE DETECTED (${(score*100).toFixed(0)}%)`;
        } else if (score > CONFIG.GLOBAL_THRESHOLD) {
            label.style.backgroundColor = 'rgba(200, 0, 0, 0.8)'; // Dark Red
            label.innerText = `SUSPICIOUS (${(score*100).toFixed(0)}%)`;
        } else {
            label.style.backgroundColor = 'rgba(0, 200, 0, 0.8)'; // Green
            label.innerText = `✅ REAL (${((1-score)*100).toFixed(0)}%)`;
        }
    }
}

function attachInterface(video) {
    if (video.hasAttribute('data-dd-attached')) return;
    video.setAttribute('data-dd-attached', 'true');

    // Container for our UI
    const wrapper = document.createElement('div');
    wrapper.className = 'dd-ui-wrapper';
    wrapper.style.cssText = `
        position: absolute; top: 15px; left: 15px; z-index: 2147483647;
        font-family: 'Segoe UI', sans-serif; pointer-events: auto;
    `;

    // 1. The "Start Scan" Button
    const btn = document.createElement('button');
    btn.innerText = "🛡️ SCAN VIDEO";
    btn.style.cssText = `
        background: #007bff; color: white; border: none; padding: 8px 16px;
        border-radius: 4px; font-weight: bold; cursor: pointer;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3); transition: all 0.2s;
        font-size: 13px; text-transform: uppercase; letter-spacing: 0.5px;
    `;
    
    // Hover effect
    btn.onmouseover = () => btn.style.transform = 'scale(1.05)';
    btn.onmouseout = () => btn.style.transform = 'scale(1)';

    // 2. The Result Label (Hidden initially)
    const statusLabel = document.createElement('div');
    statusLabel.style.cssText = `
        display: none; padding: 6px 12px; border-radius: 4px; color: white;
        font-weight: bold; font-size: 13px; text-shadow: 1px 1px 2px black;
        box-shadow: 0 2px 4px rgba(0,0,0,0.4);
    `;

    wrapper.appendChild(btn);
    wrapper.appendChild(statusLabel);

    // Ensure parent is positioned relatively so absolute positioning works
    const parent = video.parentElement || video.parentNode;
    if (getComputedStyle(parent).position === 'static') {
        parent.style.position = 'relative';
    }
    parent.appendChild(wrapper);

    // CLICK HANDLER
    btn.onclick = (e) => {
        e.preventDefault();
        e.stopPropagation(); // Don't pause the video when clicking button

        if (!session) {
            alert("AI Engine is still loading. Please wait...");
            return;
        }

        // Initialize State for this video
        videoStateMap.set(video, {
            buffer: [],
            isProcessing: false,
            frameCounter: 0
        });

        // UI Swap
        btn.style.display = 'none';
        statusLabel.style.display = 'block';
        statusLabel.innerText = "🔄 INITIALIZING...";
        statusLabel.style.backgroundColor = '#666';

        // Start Scanning
        video.crossOrigin = "anonymous";
        video.addEventListener('timeupdate', () => scanFrame(video, statusLabel));
        
        console.log("Scanner activated for video.");
    };
}

// 5. OBSERVER
initWasmEngine();

const observer = new MutationObserver(mutations => {
    document.querySelectorAll('video').forEach(video => {
        // Only attach if the video is visible and substantial size
        if (video.offsetWidth > 200 && video.offsetHeight > 150) {
            attachInterface(video);
        }
    });
});

observer.observe(document.body, { childList: true, subtree: true });