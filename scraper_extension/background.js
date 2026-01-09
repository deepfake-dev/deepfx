chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
  if (request.action === "fetchTweetData") {
    
    // 1. Construct URL
    const url = new URL('https://api.twitterapi.io/twitter/tweets');
    url.searchParams.append('tweet_ids', request.tweetId);

    const options = {
      method: 'GET',
      headers: { 
        'X-API-Key': 'test'
      }
    };

    // 2. Perform Fetch and handle response
    (async () => {
      try {
        const response = await fetch(url, options);
        
        if (!response.ok) {
          throw new Error(`HTTP ${response.status}: ${response.statusText}`);
        }
        
        const data = await response.json();
        sendResponse({ success: true, data: data });
        
      } catch (error) {
        console.error('Fetch error:', error);
        sendResponse({ success: false, error: error.message });
      }
    })();

    // CRITICAL: Return true to keep the message channel open
    return true; 
  }

  if (request.action === "downloadVideo") {
    const filename = `twitter_scans/scan_${Date.now()}.mp4`; // Saves in a subfolder

    chrome.downloads.download({
      url: request.url,
      filename: filename,
      saveAs: false, // <--- THIS PREVENTS THE PROMPT
      conflictAction: 'uniquify'
    }, (downloadId) => {
      if (chrome.runtime.lastError) {
        console.error("Download failed:", chrome.runtime.lastError);
        sendResponse({ success: false });
      } else {
        console.log("Download started:", downloadId);
        sendResponse({ success: true, id: downloadId });
      }
    });
    
    return true; // Keep message channel open for async response
  }
});