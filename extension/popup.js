// ==========================================
// 1. CONFIGURATION & SETUP
// ==========================================
const VIDEO_MODEL = 'deepfake_int8.onnx';
const AUDIO_MODEL = 'audio_deepfake.onnx';

ort.env.wasm.wasmPaths = chrome.runtime.getURL("");

// ==========================================
// 2. UI & EVENT HANDLERS
// ==========================================
function log(msg) {
    const el = document.getElementById('logs');
    if (el) {
        el.innerHTML += `> ${msg}<br>`;
        el.scrollTop = el.scrollHeight;
    }
}

document.addEventListener('DOMContentLoaded', () => {
    chrome.storage.local.get(['twitterApiKey'], (result) => {
        if (result.twitterApiKey) {
            document.getElementById('apiKey').value = result.twitterApiKey;
        }
    });
});

document.getElementById('scanBtn').addEventListener('click', async () => {
    const apiKey = document.getElementById('apiKey').value;
    const fileInput = document.getElementById('videoInput').files[0];
    const btn = document.getElementById('scanBtn');
    
    if(apiKey) chrome.storage.local.set({ twitterApiKey: apiKey });

    // Reset UI
    btn.disabled = true;
    document.getElementById('results-area').classList.add('hidden');
    document.getElementById('evidence-panel').classList.add('hidden');
    document.getElementById('evidence-grid').innerHTML = "";
    document.getElementById('logs').innerHTML = "";

    try {
        let videoBlob = null;

        if (fileInput) {
            log("Source: Local File Upload");
            videoBlob = fileInput;
        } else {
            log("Source: Twitter API Detection");
            
            if (!apiKey) throw new Error("Please enter a TwitterAPI Key.");

            const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
            const tweetId = extractTweetId(tab.url);
            
            if (!tweetId) throw new Error("No Tweet ID found. Open a specific tweet.");
            
            log(`Tweet ID: ${tweetId}`);
            log("Fetching video link from API...");
            
            const videoUrl = await fetchTwitterVideoUrl(tweetId, apiKey);
            log("Video found! Downloading...");
            
            const response = await fetch(videoUrl);
            videoBlob = await response.blob();
        }

        // --- AI PROCESSING (WASM) ---
        log("Initializing WASM Neural Networks...");
        const options = { executionProviders: ['wasm'] }; 
        
        const [sessionVideo, sessionAudio] = await Promise.all([
            ort.InferenceSession.create(VIDEO_MODEL, options),
            ort.InferenceSession.create(AUDIO_MODEL, options)
        ]);
        log("Models Loaded.");

        log("Analyzing Audio Stream...");
        const audioScore = await processAudio(videoBlob, sessionAudio);
        log(`Audio Verdict: ${(audioScore * 100).toFixed(1)}% Fake`);

        log("Analyzing Visual Frames...");
        const videoReport = await processVideo(videoBlob, sessionVideo);
        log(`Video Verdict: ${(videoReport.avgScore * 100).toFixed(1)}% Fake`);

        const finalScore = (videoReport.avgScore * 0.85) + (audioScore * 0.15);
        displayResults(finalScore, videoReport.evidence);

    } catch (e) {
        log(`❌ Error: ${e.message}`);
        console.error(e);
    }
    
    btn.disabled = false;
});

// ==========================================
// 3. ROBUST TWITTER API LOGIC
// ==========================================
function extractTweetId(url) {
    const match = url.match(/status\/(\d+)/);
    return match ? match[1] : null;
}

async function fetchTwitterVideoUrl(tweetId, apiKey) {
    const url = `https://api.twitterapi.io/twitter/tweets?tweet_ids=${tweetId}`;
    
    const options = {
        method: 'GET',
        headers: { 'X-API-Key': apiKey }
    };

    const response = await fetch(url, options);
    if (!response.ok) throw new Error(`API Error: ${response.status}`);
    const data = await response.json();
    
    if (!data.tweets || data.tweets.length === 0) {
        throw new Error("Tweet not found in API response.");
    }

    const tweet = data.tweets[0];
    
    // --- KEY FIX: Check both snake_case AND CamelCase properties ---
    const variants = recursiveFindMedia(tweet);

    if (!variants || variants.length === 0) {
        throw new Error("No video media found in this tweet object.");
    }

    // Filter MP4 and Sort by Highest Bitrate
    const mp4s = variants.filter(v => v.content_type === 'video/mp4');
    mp4s.sort((a, b) => (b.bitrate || 0) - (a.bitrate || 0));

    if (mp4s.length === 0) throw new Error("Media found, but no MP4 source available.");
    
    return mp4s[0].url;
}

function recursiveFindMedia(tweet) {
    if (!tweet) return null;

    // 1. Try to find media in various property names (Camel vs Snake case)
    let media = tweet.extendedEntities?.media || 
                tweet.extended_entities?.media || 
                tweet.entities?.media;

    if (media && media[0]) {
        // 2. Try to find video info (sometimes snake_case, sometimes camelCase)
        let info = media[0].video_info || media[0].videoInfo;
        if (info && info.variants) {
            return info.variants;
        }
    }

    // 3. Check Quote/Retweet (Recursive)
    // Also check for camelCase variants like "quotedStatus" just in case
    if (tweet.quoted_status) return recursiveFindMedia(tweet.quoted_status);
    if (tweet.quotedStatus) return recursiveFindMedia(tweet.quotedStatus);
    
    if (tweet.retweeted_status) return recursiveFindMedia(tweet.retweeted_status);
    if (tweet.retweetedStatus) return recursiveFindMedia(tweet.retweetedStatus);

    return null;
}

// ==========================================
// 4. RESULT DISPLAY
// ==========================================
function displayResults(score, evidenceFrames) {
    const area = document.getElementById('results-area');
    const status = document.getElementById('status');
    const panel = document.getElementById('evidence-panel');
    const grid = document.getElementById('evidence-grid');

    area.classList.remove('hidden');

    if (score > 0.40) {
        status.innerText = `DEEPFAKE DETECTED (${(score*100).toFixed(0)}%)`;
        status.className = "verdict fake";
        
        if (evidenceFrames && evidenceFrames.length > 0) {
            panel.classList.remove('hidden');
            evidenceFrames.forEach(frame => {
                const card = document.createElement('div');
                card.className = 'evidence-card';
                card.innerHTML = `
                    <img src="${frame.image}" class="evidence-img">
                    <div class="evidence-meta">
                        <span>Time: ${frame.time}s</span>
                        <span class="score-bad">${(frame.score*100).toFixed(0)}% FAKE</span>
                    </div>
                `;
                grid.appendChild(card);
            });
        }
    } else {
        status.innerText = `GENUINE VIDEO (${((1-score)*100).toFixed(0)}%)`;
        status.className = "verdict real";
    }
}

// ==========================================
// 5. VIDEO PROCESSING (WASM)
// ==========================================
async function processVideo(blob, session) {
    return new Promise((resolve) => {
        const video = document.getElementById('hiddenPlayer');
        const canvas = document.getElementById('frameCanvas');
        const ctx = canvas.getContext('2d');
        
        video.crossOrigin = "anonymous";
        video.src = URL.createObjectURL(blob);
        
        let totalScore = 0;
        let count = 0;
        let evidence = [];
        const INTERVAL = 1.5; 

        video.onloadeddata = async () => {
            canvas.width = 224;
            canvas.height = 224;

            for (let time = 0.5; time < video.duration; time += INTERVAL) {
                video.currentTime = time;
                await new Promise(r => video.onseeked = r);

                const size = Math.min(video.videoWidth, video.videoHeight);
                const startX = (video.videoWidth - size) / 2;
                const startY = (video.videoHeight - size) / 2;
                
                ctx.drawImage(video, startX, startY, size, size, 0, 0, 224, 224);
                
                const imgData = ctx.getImageData(0, 0, 224, 224).data;
                const tensor = preprocessImage(imgData);
                const results = await session.run({ [session.inputNames[0]]: tensor });
                
                const score = softmax(results[session.outputNames[0]].data, 1.0, 1);
                
                totalScore += score;
                count++;
                
                if (score > 0.60 && evidence.length < 4) {
                    evidence.push({
                        time: time.toFixed(1),
                        score: score,
                        image: canvas.toDataURL('image/jpeg', 0.8) 
                    });
                }
                
                const percent = Math.round((time / video.duration) * 100);
                if (count % 2 === 0) log(`Scanning... ${percent}%`);
            }
            
            const avg = count > 0 ? totalScore / count : 0;
            URL.revokeObjectURL(video.src);
            resolve({ avgScore: avg, evidence: evidence });
        };

        video.onerror = () => {
            log("Error reading video stream.");
            resolve({ avgScore: 0, evidence: [] });
        };
    });
}

// ==========================================
// 6. AUDIO PROCESSING (WASM)
// ==========================================
async function processAudio(blob, session) {
    try {
        const ctx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
        const arrayBuffer = await blob.arrayBuffer();
        const audioBuffer = await ctx.decodeAudioData(arrayBuffer);
        
        let pcmData = audioBuffer.getChannelData(0);
        if (pcmData.length > 16000 * 5) pcmData = pcmData.slice(0, 16000 * 5);

        let maxAmp = 0;
        for(let i=0; i<pcmData.length; i++) {
            if(Math.abs(pcmData[i]) > maxAmp) maxAmp = Math.abs(pcmData[i]);
        }
        if(maxAmp < 0.01) return 0.0;

        const tensor = new ort.Tensor('float32', pcmData, [1, pcmData.length]);
        const results = await session.run({ [session.inputNames[0]]: tensor });
        return softmax(results[session.outputNames[0]].data, 2.5, 0); 
    } catch (e) {
        log("No usable audio track found.");
        return 0.0;
    }
}

// ==========================================
// 7. MATH HELPERS
// ==========================================
function preprocessImage(data) {
    const float32Data = new Float32Array(3 * 224 * 224);
    let i = 0;
    for (let y = 0; y < 224; y++) {
        for (let x = 0; x < 224; x++) {
            const r = data[i++] / 255.0;
            const g = data[i++] / 255.0;
            const b = data[i++] / 255.0;
            i++; 
            float32Data[y * 224 + x] = (r - 0.5) / 0.5;
            float32Data[224 * 224 + y * 224 + x] = (g - 0.5) / 0.5;
            float32Data[2 * 224 * 224 + y * 224 + x] = (b - 0.5) / 0.5;
        }
    }
    return new ort.Tensor('float32', float32Data, [1, 3, 224, 224]);
}

function softmax(logits, temperature, targetIndex) {
    const scaled = logits.map(x => x / temperature);
    const max = Math.max(...scaled);
    const exps = scaled.map(x => Math.exp(x - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps[targetIndex] / sum;
}