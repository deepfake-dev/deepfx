// ============================================================================
// 1. INLINE WORKER CODE (The "Brain")
// ============================================================================
// We define this as a string so we don't have to fetch an external file.
const WORKER_SOURCE = `
// 1. Define constants
const MAX_FRAMES = 20;
const STRIDE = 4;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

let session = null;
let frameBuffer = [];
let framesSinceLastRun = 0;

// 2. Math Helpers
function softmax(logits) {
    const maxLogit = Math.max(...logits);
    const exps = logits.map(l => Math.exp(l - maxLogit));
    const sumExps = exps.reduce((a, b) => a + b, 0);
    return exps.map(e => e / sumExps);
}

function preprocess(pixelData, width, height) {
    // Standard ImageNet Normalization (HWC -> CHW)
    const float32Data = new Float32Array(3 * width * height);
    for (let i = 0; i < width * height; i++) {
        const r = pixelData[i * 4] / 255.0;
        const g = pixelData[i * 4 + 1] / 255.0;
        const b = pixelData[i * 4 + 2] / 255.0;

        float32Data[i] = (r - MEAN[0]) / STD[0];                   
        float32Data[width * height + i] = (g - MEAN[1]) / STD[1];       
        float32Data[2 * width * height + i] = (b - MEAN[2]) / STD[2];   
    }
    return float32Data;
}

// 3. Message Handler
self.onmessage = async (e) => {
    const { action, payload } = e.data;

    if (action === 'init') {
        try {
            // Import ONNX Runtime from the absolute URL passed by the main thread
            importScripts(payload.libUrl);
            
            // Configure WASM path
            ort.env.wasm.wasmPaths = payload.wasmPath;
            ort.env.wasm.numThreads = 1; 

            // Load Session
            session = await ort.InferenceSession.create(payload.modelPath, {
                executionProviders: ['wasm'],
                graphOptimizationLevel: 'disabled'
            });
            
            self.postMessage({ action: 'ready', success: true });
        } catch (err) {
            self.postMessage({ action: 'ready', success: false, error: err.toString() });
        }
    }

    else if (action === 'process_frame') {
        if (!session) return;

        const { pixels, width, height } = payload;
        const tensor = preprocess(pixels, width, height);
        
        frameBuffer.push(tensor);
        if (frameBuffer.length > MAX_FRAMES) frameBuffer.shift();

        framesSinceLastRun++;

        if (frameBuffer.length === MAX_FRAMES && framesSinceLastRun >= STRIDE) {
            framesSinceLastRun = 0;
            
            try {
                // Flatten buffer: [1, 20, 3, 112, 112]
                const totalSize = MAX_FRAMES * 3 * width * height;
                const flatInput = new Float32Array(totalSize);
                
                for (let i = 0; i < MAX_FRAMES; i++) {
                    flatInput.set(frameBuffer[i], i * (3 * width * height));
                }

                const inputTensor = new ort.Tensor('float32', flatInput, [1, MAX_FRAMES, 3, width, height]);
                const feeds = { [session.inputNames[0]]: inputTensor };
                
                const results = await session.run(feeds);
                const output = results[session.outputNames[0]].data;
                const probs = softmax(output);

                self.postMessage({ action: 'result', fakeProb: probs[1] }); 
            } catch (err) {
                // Silent fail on inference error to keep UI smooth
            }
        }
    }
};
`;

// ============================================================================
// 2. MAIN CONTENT SCRIPT
// ============================================================================

console.log('[Debug] Content script loaded');

const processedIds = new Set();
const activeTimers = new Map();

// Global State
let currentSession = {
    target: null,
    hiddenVideo: null,
    worker: null,       
    cancel: null,
    overlay: null
};

// --- WORKER MANAGER ---
class AIWorkerManager {
    constructor(overlayElement) {
        this.worker = null;
        this.overlay = overlayElement;
        this.allPredictions = [];
        this.isReady = false;
    }

    async init(modelPath) {
        try {
            // 1. Create the Worker Blob URL from the constant string above
            const blob = new Blob([WORKER_SOURCE], { type: 'application/javascript' });
            const blobUrl = URL.createObjectURL(blob);

            this.worker = new Worker(blobUrl);

            // 2. Add error listener immediately to catch CSP/Startup errors
            this.worker.onerror = (err) => {
                console.error("Worker Error:", err.message);
                this.updateUI("Worker Blocked", "red");
            };

            this.worker.onmessage = (e) => {
                const { action, success, fakeProb, error } = e.data;
                if (action === 'ready') {
                    this.isReady = success;
                    if (!success) {
                        console.error("Worker Init Failed:", error);
                        this.updateUI("Init Failed", "gray");
                    }
                } 
                else if (action === 'result') {
                    this.handleResult(fakeProb);
                }
            };

            // 3. Send Init Data (Passing the library URL explicitly)
            this.worker.postMessage({
                action: 'init',
                payload: {
                    modelPath: modelPath,
                    // Pass the FULL URL to ort.min.js so importScripts works
                    libUrl: chrome.runtime.getURL('libs/ort.min.js'),
                    wasmPath: chrome.runtime.getURL('libs/') 
                }
            });

            // Wait for ready
            let attempts = 0;
            while (!this.isReady && attempts < 40) { 
                await new Promise(r => setTimeout(r, 100));
                attempts++;
            }
            return this.isReady;

        } catch (e) {
            console.error("Failed to construct worker:", e);
            return false;
        }
    }

    sendFrame(pixelData, width, height) {
        if (!this.isReady || !this.worker) return;
        // Zero-Copy transfer
        this.worker.postMessage({
            action: 'process_frame',
            payload: { pixels: pixelData, width, height }
        }, [pixelData.buffer]); 
    }

    handleResult(fakeProb) {
        this.allPredictions.push(fakeProb);
        if (this.overlay) {
            this.overlay.innerText = `Scanning... ${this.allPredictions.length}`;
        }
    }

    terminate() {
        if (this.worker) this.worker.terminate();
    }

    finalizeVerdict() {
        if (this.allPredictions.length === 0) {
            this.updateUI("NO DATA", "gray");
            return;
        }
        const sum = this.allPredictions.reduce((a, b) => a + b, 0);
        const avgFakeProb = sum / this.allPredictions.length;
        const avgRealProb = 1.0 - avgFakeProb;

        const isFake = avgFakeProb > 0.5;
        const confidence = Math.max(avgFakeProb, avgRealProb) * 100;
        
        const label = isFake ? "FAKE" : "REAL";
        const color = isFake ? "#ff4444" : "#00ba7c"; 

        console.log(`[FINAL VERDICT] ${label} (${confidence.toFixed(1)}%)`);
        this.updateUI(`${label} ${confidence.toFixed(0)}%`, color);
    }

    updateUI(text, color) {
        if (this.overlay) {
            this.overlay.innerText = text;
            this.overlay.style.backgroundColor = color;
            this.overlay.style.display = 'block';
        }
    }
}

// --- OVERLAY & SESSION ---

function createVideoOverlay(originalVideoElement) {
    const parent = originalVideoElement.parentNode;
    if (getComputedStyle(parent).position === 'static') parent.style.position = 'relative';

    const existing = parent.querySelector('.ai-badge');
    if (existing) existing.remove();

    const badge = document.createElement('div');
    badge.className = 'ai-badge';
    badge.style.position = 'absolute';
    badge.style.top = '10px';
    badge.style.right = '10px';
    badge.style.padding = '8px 12px';
    badge.style.backgroundColor = 'rgba(0,0,0,0.7)';
    badge.style.color = 'white';
    badge.style.fontFamily = 'sans-serif';
    badge.style.fontWeight = 'bold';
    badge.style.borderRadius = '20px';
    badge.style.zIndex = '9999';
    badge.style.pointerEvents = 'none';
    badge.style.display = 'none';
    badge.innerText = 'Initializing...';
    
    parent.appendChild(badge);
    return badge;
}

async function startStreamProcessing(mp4Url, modelPath, originalUiElement) {
    // Override logic
    if (currentSession.cancel) {
        console.log("[Scanner] Overriding previous session...");
        currentSession.cancel();
    }

    console.log("[Scanner] Starting Session...");
    const overlay = createVideoOverlay(originalUiElement);
    overlay.style.display = 'block';

    const aiManager = new AIWorkerManager(overlay);
    const success = await aiManager.init(modelPath);
    
    if (!success) {
        overlay.innerText = "Worker Failed";
        overlay.style.backgroundColor = "gray";
        return;
    }

    // Cancellation
    const sessionCancel = () => {
        aiManager.terminate();
        if (currentSession.hiddenVideo) currentSession.hiddenVideo.remove();
        currentSession = { target: null, hiddenVideo: null, worker: null, cancel: null };
    };

    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    canvas.width = 112; 
    canvas.height = 112;

    await new Promise((resolve) => {
        const video = document.createElement('video');
        video.src = mp4Url; 
        video.muted = true;
        video.volume = 0;
        video.playsInline = true;
        video.autoplay = true; 
        video.crossOrigin = "anonymous";

        // Invisible settings
        video.style.position = 'fixed';
        video.style.bottom = '0';
        video.style.right = '0';
        video.style.width = '1px';
        video.style.height = '1px';
        video.style.opacity = '0.01';
        video.style.pointerEvents = 'none';
        video.style.zIndex = '99999';
        document.body.appendChild(video);

        currentSession = {
            target: originalUiElement,
            hiddenVideo: video,
            worker: aiManager,
            cancel: sessionCancel,
            overlay: overlay
        };

        video.onended = () => {
            console.log("[AI] Video Playback Finished.");
            aiManager.finalizeVerdict();
            cleanup();
        };

        video.onerror = (e) => {
            console.error("[AI] Video Error:", video.error);
            overlay.innerText = "Error";
            cleanup();
        };

        function cleanup() {
            if (document.body.contains(video)) video.remove();
            if (currentSession.hiddenVideo === video) {
                currentSession.hiddenVideo = null;
                currentSession.cancel = null;
            }
            resolve();
        }

        let lastFrameTime = -1;

        const processVideoFrames = async () => {
            if (!document.body.contains(video)) return;

            // Only process if frame changed (avoids static duplicates)
            if (video.readyState >= 2 && !video.paused && !video.ended && video.currentTime !== lastFrameTime) {
                lastFrameTime = video.currentTime;

                ctx.drawImage(video, 0, 0, 112, 112);
                const imageData = ctx.getImageData(0, 0, 112, 112);
                
                aiManager.sendFrame(imageData.data, 112, 112);
            }
            
            if (!video.ended) requestAnimationFrame(processVideoFrames);
        };

        video.addEventListener('playing', () => {
            console.log("[AI] Analysis Started.");
            overlay.innerText = "Scanning..."; 
            processVideoFrames();
        });

        // Kickstarter
        const startAttempt = setInterval(() => {
            if (!document.body.contains(video)) { clearInterval(startAttempt); return; }
            if (video.readyState >= 2 && video.paused) video.play().catch(() => {});
            if (!video.paused) clearInterval(startAttempt);
        }, 800);
    });
}

// 2. FETCH LOGIC
async function saveVideoId(id, url, element) {
  if (processedIds.has(id)) return;
  processedIds.add(id);
  console.log(`[Collector] Starting ID: ${id}`);

  chrome.runtime.sendMessage(
    { action: "fetchTweetData", tweetId: id }, 
    (response) => {
        if (chrome.runtime.lastError || !response || !response.success) return;
        const apiData = response.data;
        try {
            const tweet = apiData.tweets[0];
            const variants = tweet.extendedEntities.media[0].video_info.variants;
            const bestVideo = variants
                .filter(v => v.content_type === 'video/mp4')
                .sort((a, b) => (b.bitrate || 0) - (a.bitrate || 0))[0];

            if (bestVideo) {
                const modelPath = chrome.runtime.getURL('deepfake_temporal_20_nondynamo.onnx'); 
                startStreamProcessing(bestVideo.url, modelPath, element);
            }
        } catch (e) {
            console.warn("No video media found.");
        }
    }
);
}

function getTweetIdFromVideo(videoNode) {
  const article = videoNode.closest('article');
  if (!article) return null;
  const links = article.querySelectorAll('a[href*="/status/"]');
  for (let link of links) {
    const parts = link.href.split('/');
    const statusIndex = parts.indexOf('status');
    if (statusIndex !== -1 && parts[statusIndex + 1]) {
      return { id: parts[statusIndex + 1].split('?')[0], url: link.href.split('?')[0] };
    }
  }
  return null;
}

// 3. OBSERVERS
const observerCallback = (entries) => {
  entries.forEach(entry => {
    const video = entry.target;
    
    if (entry.isIntersecting) {
      if (currentSession.target === video && currentSession.hiddenVideo) {
          console.log("[Scanner] Resuming...");
          currentSession.hiddenVideo.play().catch(()=>{});
          if (currentSession.overlay) currentSession.overlay.innerText = "Resumed";
          return; 
      }
      if (!activeTimers.has(video)) {
        const timerId = setTimeout(() => {
          const info = getTweetIdFromVideo(video);
          if (info) saveVideoId(info.id, info.url, video);
        }, 3000); 
        activeTimers.set(video, timerId);
      }
    } else {
      if (currentSession.target === video && currentSession.hiddenVideo) {
          console.log("[Scanner] Pausing...");
          currentSession.hiddenVideo.pause();
          if (currentSession.overlay) currentSession.overlay.innerText = "Paused";
      }
      if (activeTimers.has(video)) {
        clearTimeout(activeTimers.get(video));
        activeTimers.delete(video);
      }
    }
  });
};

const intersectionObserver = new IntersectionObserver(observerCallback, { threshold: 0.5 });

const mutationObserver = new MutationObserver((mutations) => {
  for (const mutation of mutations) {
    for (const node of mutation.addedNodes) {
      if (node.nodeType === 1) { 
        const videos = node.tagName === 'VIDEO' ? [node] : node.querySelectorAll('video');
        videos.forEach(video => {
          if (video.dataset.xCollector !== "true") {
            video.dataset.xCollector = "true";
            intersectionObserver.observe(video);
          }
        });
      }
    }
  }
});

const targetNode = document.querySelector('body');
mutationObserver.observe(targetNode, { childList: true, subtree: true });

setTimeout(() => {
  document.querySelectorAll('video').forEach(video => {
    if (video.dataset.xCollector !== "true") {
      video.dataset.xCollector = "true";
      intersectionObserver.observe(video);
    }
  });
}, 1500);

console.log("[Collector] Inline-Worker Scanner Running...");