chrome.action.onClicked.addListener(() => {
  chrome.tabs.create({ url: "scanner.html" });
});