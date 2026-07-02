/**
 * background.js — Service Worker
 * Handles context menus, API calls, and communication between popup and content script
 */

const DEFAULT_API = 'http://localhost:8000/analyze';

// ============================================================
// SETUP CONTEXT MENUS
// ============================================================

chrome.runtime.onInstalled.addListener(() => {
  // Remove all existing menus first
  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create({
      id: 'analyze-selection',
      title: 'Analyze selected text',
      contexts: ['selection']
    });

    chrome.contextMenus.create({
      id: 'analyze-email',
      title: 'Analyze current Gmail email',
      contexts: ['page'],
      documentUrlPatterns: ['https://mail.google.com/*']
    });

    chrome.contextMenus.create({
      id: 'analyze-link',
      title: 'Analyze this link',
      contexts: ['link']
    });
  });
});

// ============================================================
// CONTEXT MENU HANDLER
// ============================================================

chrome.contextMenus.onClicked.addListener((info, tab) => {

  if (info.menuItemId === 'analyze-selection') {
    chrome.tabs.sendMessage(tab.id, { action: 'extractSelection' }, async (response) => {
      if (chrome.runtime.lastError || !response || !response.success) {
        storeResult({ error: 'No text selected or extraction failed' });
        return;
      }
      const result = await callAPI(response.data);
      storeResult(result);
      if (result.verdict) maybeShowOverlay(tab.id, result);
    });
  }

  else if (info.menuItemId === 'analyze-email') {
    chrome.tabs.sendMessage(tab.id, { action: 'extractEmail' }, async (response) => {
      if (chrome.runtime.lastError || !response || !response.success) {
        storeResult({ error: 'Could not extract email from page' });
        return;
      }
      const result = await callAPI(response.data);
      storeResult(result);
      if (result.verdict) maybeShowOverlay(tab.id, result);
    });
  }

  else if (info.menuItemId === 'analyze-link') {
    const linkUrl = info.linkUrl || '';
    const data = {
      source: 'chrome_extension',
      provider: 'gmail',
      mode: 'link_only',
      body: linkUrl,
      from_addr: '',
      links: [{
        anchor_text: info.selectionText || linkUrl,
        actual_url: linkUrl,
        displayed_text: info.selectionText || linkUrl,
        domain: getDomain(linkUrl),
        is_hidden_url: false,
        anchor_url_mismatch: false
      }],
      metadata: {
        extraction_time: new Date().toISOString(),
        headers_available: false,
        spf: 'unknown', dkim: 'unknown', dmarc: 'unknown'
      }
    };
    callAPI(data).then(result => {
      storeResult(result);
      if (result.verdict) maybeShowOverlay(tab.id, result);
    });
  }
});

// ============================================================
// API CALL
// ============================================================

async function callAPI(payload) {
  const config = await getConfig();
  const apiUrl = config.backendUrl || DEFAULT_API;

  // Map to what our FastAPI expects
  const body = {
    body:      payload.body || '',
    subject:   payload.subject || '',
    from_addr: payload.from_addr || '',
    // Extra fields for future use
    from_name: payload.from_name || '',
    to_addr:   payload.to_addr || '',
    links:     payload.links || [],
    mode:      payload.mode || 'current_email',
    source:    'chrome_extension'
  };

  try {
    const resp = await fetch(apiUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(30000)
    });

    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      return { error: err.detail || `API error ${resp.status}` };
    }

    const result = await resp.json();
    result._payload_debug = config.debugMode ? payload : null;
    result._timestamp = new Date().toISOString();
    return result;

  } catch (e) {
    if (e.name === 'TimeoutError') return { error: 'Backend timeout — is api.py running?' };
    if (e.message.includes('fetch')) return { error: 'Backend offline — run: python api.py' };
    return { error: e.message };
  }
}

// ============================================================
// OVERLAY HELPER
// ============================================================

async function maybeShowOverlay(tabId, result) {
  const config = await getConfig();
  if (!config.showOverlay) return;
  chrome.tabs.sendMessage(tabId, {
    action: 'showOverlay',
    verdict: result.verdict,
    score: result.risk_score || 0,
    evidence: result.evidence || []
  }).catch(() => {});
}

// ============================================================
// STORAGE HELPERS
// ============================================================

function storeResult(result) {
  chrome.storage.local.set({
    lastResult: result,
    lastResultTime: Date.now()
  });
}

async function getConfig() {
  return new Promise(resolve => {
    chrome.storage.sync.get({
      backendUrl: DEFAULT_API,
      showOverlay: true,
      autoExtractLinks: true,
      debugMode: false
    }, resolve);
  });
}

// ============================================================
// MESSAGE HANDLER — from popup
// ============================================================

chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {

  if (request.action === 'analyzeEmail') {
    chrome.tabs.query({ active: true, currentWindow: true }, async (tabs) => {
      const tab = tabs[0];
      if (!tab) { sendResponse({ error: 'No active tab' }); return; }

      // Inject content script first to ensure it's loaded
      try {
        await chrome.scripting.executeScript({
          target: { tabId: tab.id },
          files: ['content.js']
        });
      } catch {}

      chrome.tabs.sendMessage(tab.id, { action: 'extractEmail' }, async (response) => {
        if (chrome.runtime.lastError || !response || !response.success) {
          const err = chrome.runtime.lastError?.message || response?.error || 'Extraction failed';
          sendResponse({ error: err });
          return;
        }
        const result = await callAPI(response.data);
        storeResult(result);
        if (result.verdict) maybeShowOverlay(tab.id, result);
        sendResponse({ result, rawData: response.data });
      });
    });
    return true;
  }

  if (request.action === 'analyzeSelection') {
    chrome.tabs.query({ active: true, currentWindow: true }, async (tabs) => {
      const tab = tabs[0];
      if (!tab) { sendResponse({ error: 'No active tab' }); return; }

      try {
        await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ['content.js'] });
      } catch {}

      chrome.tabs.sendMessage(tab.id, { action: 'extractSelection' }, async (response) => {
        if (chrome.runtime.lastError || !response || !response.success) {
          sendResponse({ error: response?.error || 'No text selected' });
          return;
        }
        const result = await callAPI(response.data);
        storeResult(result);
        if (result.verdict) maybeShowOverlay(tab.id, result);
        sendResponse({ result, rawData: response.data });
      });
    });
    return true;
  }

  if (request.action === 'analyzeLinks') {
    chrome.tabs.query({ active: true, currentWindow: true }, async (tabs) => {
      const tab = tabs[0];
      if (!tab) { sendResponse({ error: 'No active tab' }); return; }

      try {
        await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ['content.js'] });
      } catch {}

      chrome.tabs.sendMessage(tab.id, { action: 'extractLinks' }, async (response) => {
        if (chrome.runtime.lastError || !response || !response.success) {
          sendResponse({ error: response?.error || 'Could not extract links' });
          return;
        }
        const result = await callAPI(response.data);
        storeResult(result);
        sendResponse({ result, rawData: response.data });
      });
    });
    return true;
  }

  if (request.action === 'checkAPI') {
    getConfig().then(async config => {
      const healthUrl = (config.backendUrl || DEFAULT_API).replace('/analyze', '/health');
      try {
        const resp = await fetch(healthUrl, { signal: AbortSignal.timeout(5000) });
        sendResponse({ online: resp.ok });
      } catch {
        sendResponse({ online: false });
      }
    });
    return true;
  }

  if (request.action === 'getLastResult') {
    chrome.storage.local.get(['lastResult', 'lastResultTime'], (data) => {
      sendResponse(data);
    });
    return true;
  }

  if (request.action === 'hideOverlay') {
    chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
      if (tabs[0]) {
        chrome.tabs.sendMessage(tabs[0].id, { action: 'hideOverlay' }).catch(() => {});
      }
    });
    return true;
  }
});

// ============================================================
// UTILITIES
// ============================================================

function getDomain(url) {
  try { return new URL(url).hostname.toLowerCase(); }
  catch { return url; }
}
