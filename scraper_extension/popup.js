const listEl = document.getElementById('list');
const countEl = document.getElementById('count');
const copyBtn = document.getElementById('copyBtn');
const clearBtn = document.getElementById('clearBtn');

// Load data on open
chrome.storage.local.get({ collected_videos: [] }, (data) => {
  renderList(data.collected_videos);
});

function renderList(videos) {
  listEl.innerHTML = '';
  countEl.innerText = videos.length;

  if (videos.length === 0) {
    listEl.innerHTML = '<div class="empty">No videos collected yet.<br>Scroll through X to find some!</div>';
    copyBtn.disabled = true;
    return;
  }
  
  copyBtn.disabled = false;

  // Show newest first
  videos.slice().reverse().forEach(v => {
    const div = document.createElement('div');
    div.className = 'item';
    
    // Tweet Link
    const link = document.createElement('a');
    link.href = v.url;
    link.target = "_blank";
    link.innerText = `ID: ${v.id}`;
    
    // Delete single button (X)
    const delBtn = document.createElement('span');
    delBtn.innerText = '✕';
    delBtn.style.cursor = 'pointer';
    delBtn.style.color = '#ccc';
    delBtn.style.padding = '0 5px';
    delBtn.onclick = () => removeSingle(v.id);

    div.appendChild(link);
    div.appendChild(delBtn);
    listEl.appendChild(div);
  });
}

// --- Actions ---

// Clear All
clearBtn.addEventListener('click', () => {
  chrome.storage.local.set({ collected_videos: [] }, () => {
    renderList([]);
  });
});

// Copy All IDs
copyBtn.addEventListener('click', () => {
  chrome.storage.local.get({ collected_videos: [] }, (data) => {
    const ids = data.collected_videos.map(v => v.id).join('\n');
    navigator.clipboard.writeText(ids).then(() => {
      const originalText = copyBtn.innerText;
      copyBtn.innerText = "Copied!";
      setTimeout(() => copyBtn.innerText = originalText, 1500);
    });
  });
});

// Remove Single Item
function removeSingle(idToRemove) {
  chrome.storage.local.get({ collected_videos: [] }, (data) => {
    const newList = data.collected_videos.filter(v => v.id !== idToRemove);
    chrome.storage.local.set({ collected_videos: newList }, () => {
      renderList(newList);
    });
  });
}