// options.js

const DEFAULTS = {
  backendUrl: 'http://localhost:8000/analyze',
  showOverlay: true,
  autoExtractLinks: true,
  debugMode: false
};

document.addEventListener('DOMContentLoaded', () => {
  chrome.storage.sync.get(DEFAULTS, (items) => {
    document.getElementById('backendUrl').value = items.backendUrl;
    document.getElementById('showOverlay').checked = items.showOverlay;
    document.getElementById('autoExtractLinks').checked = items.autoExtractLinks;
    document.getElementById('debugMode').checked = items.debugMode;
  });
});

function saveOptions() {
  const settings = {
    backendUrl:       document.getElementById('backendUrl').value.trim() || DEFAULTS.backendUrl,
    showOverlay:      document.getElementById('showOverlay').checked,
    autoExtractLinks: document.getElementById('autoExtractLinks').checked,
    debugMode:        document.getElementById('debugMode').checked
  };

  chrome.storage.sync.set(settings, () => {
    const msg = document.getElementById('save-msg');
    msg.style.display = 'inline';
    setTimeout(() => { msg.style.display = 'none'; }, 2000);
  });
}
