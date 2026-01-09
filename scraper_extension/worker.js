// --- WORKER MANAGER ---
class AIWorkerManager {
    constructor(overlayElement) {
        this.worker = null;
        this.overlay = overlayElement;
        this.allPredictions = [];
        this.isReady = false;
        
        // We defer worker creation to the init() method to handle the async fetch
    }

    async init(modelPath) {
        try {
            // 1. Get the absolute URLs for the worker and library
            const workerUrl = chrome.runtime.getURL('libs/worker.js');
            const libUrl = chrome.runtime.getURL('libs/ort.min.js');

            // 2. Fetch the worker code as text
            const response = await fetch(workerUrl);
            let workerCode = await response.text();

            // 3. CRITICAL FIX: Replace relative import with absolute URL
            // The worker will run as a "Blob", so it loses the notion of "relative path"
            workerCode = workerCode.replace(
                "importScripts('ort.min.js');", 
                `importScripts('${libUrl}');`
            );

            // 4. Create a Blob from the modified code
            const blob = new Blob([workerCode], { type: 'application/javascript' });
            const blobUrl = URL.createObjectURL(blob);

            // 5. Initialize Worker from Blob
            this.worker = new Worker(blobUrl);

            // 6. Set up listeners
            this.worker.onmessage = (e) => {
                const { action, success, fakeProb, error } = e.data;
                
                if (action === 'ready') {
                    this.isReady = success;
                    if (!success) {
                        console.error("Worker Init Failed:", error);
                        this.updateUI("Worker Failed", "gray");
                    }
                } 
                else if (action === 'result') {
                    this.handleResult(fakeProb);
                }
            };

            // 7. Initialize the internal session inside the worker
            this.worker.postMessage({
                action: 'init',
                payload: {
                    modelPath: modelPath,
                    // We still pass this just in case, though the worker uses the Blob's scope
                    wasmPath: chrome.runtime.getURL('libs/') 
                }
            });

            // Wait for ready signal
            let attempts = 0;
            while (!this.isReady && attempts < 40) { // Wait up to 4s
                await new Promise(r => setTimeout(r, 100));
                attempts++;
            }
            return this.isReady;

        } catch (e) {
            console.error("Failed to start worker:", e);
            return false;
        }
    }

    sendFrame(pixelData, width, height) {
        if (!this.isReady || !this.worker) return;
        
        // Transfer pixelData to worker (Zero-Copy transfer)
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