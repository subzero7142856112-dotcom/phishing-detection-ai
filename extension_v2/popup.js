/**
 * popup.js — Phishing Detector Popup Logic
 */

// ============================================================
// INIT
// ============================================================

document.addEventListener('DOMContentLoaded', async () => {
  setupButtons();
  checkAPIStatus();
  loadLastResult();
  loadOptions();
});

function setupButtons() {
  document.getElementById('btn-full').addEventListener('click', () => analyze('analyzeEmail', 'Analyzing Email...'));
  document.getElementById('btn-selection').addEventListener('click', () => analyze('analyzeSelection', 'Analyzing Selection...'));
  document.getElementById('btn-links').addEventListener('click', () => analyze('analyzeLinks', 'Extracting Links...'));
  document.getElementById('options-btn').addEventListener('click', (e) => {
    e.preventDefault();
    chrome.runtime.openOptionsPage();
  });
}

// ============================================================
// API STATUS
// ============================================================

async function checkAPIStatus() {
  chrome.runtime.sendMessage({ action: 'checkAPI' }, (response) => {
    const dot = document.getElementById('api-dot');
    if (response && response.online) {
      dot.className = 'api-dot online';
      dot.title = 'API Online';
    } else {
      dot.className = 'api-dot';
      dot.title = 'API Offline — run: python api.py';
    }
  });
}

// ============================================================
// LOAD OPTIONS
// ============================================================

async function loadOptions() {
  chrome.storage.sync.get({ debugMode: false }, (config) => {
    if (config.debugMode) {
      document.getElementById('debug-section').style.display = '';
    }
  });
}

// ============================================================
// LOAD LAST RESULT
// ============================================================

function loadLastResult() {
  chrome.runtime.sendMessage({ action: 'getLastResult' }, (data) => {
    if (!data || !data.lastResult || !data.lastResult.verdict) return;
    const result = data.lastResult;
    const time = data.lastResultTime;
    const hint = document.getElementById('last-result-hint');
    const badge = document.getElementById('last-result-badge');
    const timeEl = document.getElementById('last-result-time');
    badge.className = `badge badge-${result.verdict}`;
    badge.textContent = result.verdict.toUpperCase();
    const ago = time ? getTimeAgo(time) : '';
    timeEl.textContent = ago;
    hint.style.display = 'flex';
  });
}

function getTimeAgo(ts) {
  const diff = Date.now() - ts;
  const mins = Math.floor(diff / 60000);
  if (mins < 1) return 'just now';
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return `${hrs}h ago`;
  return `${Math.floor(hrs/24)}d ago`;
}

// ============================================================
// MAIN ANALYZE
// ============================================================

function analyze(action, loadingText) {
  setAllButtons(true);
  showView('loading');
  document.getElementById('loading-title').textContent = loadingText;

  chrome.runtime.sendMessage({ action }, (response) => {
    setAllButtons(false);

    if (chrome.runtime.lastError) {
      showError('Extension Error', chrome.runtime.lastError.message);
      return;
    }

    if (!response) {
      showError('No Response', 'Could not communicate with the page. Are you on Gmail?');
      return;
    }

    if (response.error) {
      showError(getErrorTitle(response.error), response.error);
      return;
    }

    if (response.result) {
      showResult(response.result, response.rawData);
    } else {
      showError('No Result', 'Backend returned an empty response.');
    }
  });
}

function getErrorTitle(msg) {
  if (!msg) return 'Error';
  if (msg.includes('offline') || msg.includes('api.py') || msg.includes('fetch')) return 'API Offline';
  if (msg.includes('No text selected') || msg.includes('selected')) return 'No Selection';
  if (msg.includes('extract') || msg.includes('email') || msg.includes('Gmail')) return 'Extraction Failed';
  return 'Error';
}

// ============================================================
// SHOW RESULT
// ============================================================

function showResult(data, rawData) {
  showView('result');

  const v = data.verdict || 'unknown';
  const score = data.risk_pct || Math.round((data.risk_score || 0) * 100);
  const conf = Math.round((data.confidence || 0) * 100);

  const colors = {
    phishing:  { main: 'var(--red)',   bg: 'var(--red-bg)' },
    suspicious:{ main: 'var(--amber)', bg: 'var(--amber-bg)' },
    legitimate:{ main: 'var(--green)', bg: 'var(--green-bg)' }
  };
  const icons = { phishing: '🚨', suspicious: '⚠️', legitimate: '✅' };
  const c = colors[v] || colors.legitimate;

  // Verdict badge
  const badge = document.getElementById('verdict-badge');
  badge.className = `verdict-badge ${v}`;
  badge.innerHTML = `<span>${icons[v] || '?'}</span><span>${v.charAt(0).toUpperCase()+v.slice(1)}</span>`;

  // Scores
  document.getElementById('score-num').textContent = score + '%';
  document.getElementById('score-num').style.color = c.main;
  document.getElementById('conf-num').textContent = conf + '%';

  // Risk bar
  const fill = document.getElementById('risk-fill');
  fill.style.width = score + '%';
  fill.style.background = c.main;

  // Info row
  if (rawData) {
    const infoRow = document.getElementById('info-row');
    infoRow.innerHTML = '';
    if (rawData.from_addr) addInfoTag(infoRow, '📧 ' + rawData.from_addr);
    if (rawData.subject) addInfoTag(infoRow, '📋 ' + rawData.subject.substring(0, 40));
    if (rawData.mode) addInfoTag(infoRow, '🔍 ' + rawData.mode.replace(/_/g, ' '));
  }

  // Evidence
  const evList = document.getElementById('evidence-list');
  evList.innerHTML = '';
  const dotMap = { phishing: 'ev-r', suspicious: 'ev-a', legitimate: 'ev-g' };
  (data.evidence || ['No specific evidence available.']).forEach(e => {
    const item = document.createElement('div');
    item.className = 'ev-item';
    item.innerHTML = `<div class="ev-dot ${dotMap[v] || 'ev-g'}"></div><span>${e}</span>`;
    evList.appendChild(item);
  });

  // Expert Breakdown
  renderExperts(data);

  // Links
  if (rawData && rawData.links && rawData.links.length > 0) {
    renderLinks(rawData.links);
  } else {
    document.getElementById('links-section').style.display = 'none';
  }

  // Recommendation
  const recMap = {
    phishing:   'Do NOT click any links or provide personal info. Delete and report this email immediately.',
    suspicious: 'Verify the sender identity before responding. Do not click unknown links.',
    legitimate: 'This email appears safe. Always stay vigilant with unexpected requests.'
  };
  document.getElementById('rec-text').innerHTML =
    `<strong style="color:var(--text1)">Recommendation:</strong> ${recMap[v] || ''}`;

  // Debug
  chrome.storage.sync.get({ debugMode: false }, (config) => {
    if (config.debugMode && rawData) {
      document.getElementById('debug-section').style.display = '';
      document.getElementById('debug-content').textContent = JSON.stringify({
        subject: rawData.subject,
        from_addr: rawData.from_addr,
        links_count: (rawData.links||[]).length,
        verdict: v, score, conf
      }, null, 2);
    }
  });
}

function addInfoTag(container, text) {
  const tag = document.createElement('div');
  tag.className = 'info-tag';
  tag.textContent = text;
  tag.title = text;
  container.appendChild(tag);
}

function renderExperts(data) {
  const grid = document.getElementById('experts-grid');
  grid.innerHTML = '';

  const experts = [
    { name: 'Binary Expert', val: Math.round((data.binary_score||0)*100)+'%', pct: Math.round((data.binary_score||0)*100), color: (data.binary_score||0)>0.7?'var(--red)':(data.binary_score||0)>0.4?'var(--amber)':'var(--green)' },
    { name: 'Cyber Context', val: Math.round((data.cyber_score||0)*100)+'%', pct: Math.round((data.cyber_score||0)*100), color: 'var(--amber)' },
    { name: 'Intent', val: (data.intent_label||'unknown').replace(/_/g,' '), pct: null, color: 'var(--text1)' },
    { name: 'Fusion Score', val: data.fusion_score ? data.fusion_score.toFixed(3) : '0.000', pct: Math.round((data.fusion_score||0)*100), color: 'var(--blue)' }
  ];

  experts.forEach(exp => {
    const card = document.createElement('div');
    card.className = 'expert-card';
    card.innerHTML = `
      <div class="expert-name">${exp.name}</div>
      <div class="expert-val" style="color:${exp.color};font-size:${exp.name==='Intent'?'10px':'12px'}">${exp.val}</div>
      ${exp.pct !== null ? `<div class="expert-bar"><div class="expert-fill" style="width:${exp.pct}%;background:${exp.color}"></div></div>` : ''}
    `;
    grid.appendChild(card);
  });
}

function renderLinks(links) {
  const section = document.getElementById('links-section');
  section.style.display = '';
  document.getElementById('links-count').textContent = links.length;

  const hiddenCount = links.filter(l => l.is_hidden_url || l.anchor_url_mismatch).length;
  const warn = document.getElementById('links-warning');
  if (hiddenCount > 0) {
    warn.style.display = '';
    warn.textContent = `⚠️ ${hiddenCount} hidden URL${hiddenCount>1?'s':''} detected`;
  } else {
    warn.style.display = 'none';
  }

  const list = document.getElementById('links-list');
  list.innerHTML = '';

  links.slice(0, 10).forEach(link => {
    const item = document.createElement('div');
    item.className = 'link-item';

    let badges = '';
    if (link.is_hidden_url) badges += '<span class="link-badge badge-hidden">Hidden URL</span>';
    if (link.anchor_url_mismatch) badges += '<span class="link-badge badge-mismatch">URL Mismatch</span>';
    if (!link.is_hidden_url && !link.anchor_url_mismatch) badges += '<span class="link-badge badge-safe">Clear</span>';

    const anchorText = link.anchor_text || link.displayed_text || '(no text)';
    item.innerHTML = `
      <div class="link-anchor">${anchorText.substring(0, 50)}</div>
      <div class="link-url">${link.actual_url.substring(0, 60)}</div>
      <div class="link-badges">${badges}</div>
    `;
    list.appendChild(item);
  });

  if (links.length > 10) {
    const more = document.createElement('div');
    more.style.cssText = 'font-size:10px;color:var(--text3);text-align:center;padding:4px';
    more.textContent = `+ ${links.length - 10} more links`;
    list.appendChild(more);
  }
}

// ============================================================
// UTILITIES
// ============================================================

function showView(name) {
  ['idle', 'loading', 'result', 'error'].forEach(v => {
    const el = document.getElementById(`view-${v}`);
    if (el) el.style.display = v === name ? '' : 'none';
  });
}

function showError(title, msg) {
  showView('error');
  document.getElementById('error-title').textContent = title;
  document.getElementById('error-msg').innerHTML = (msg || '').replace(/\n/g, '<br>');
}

function setAllButtons(disabled) {
  ['btn-full', 'btn-selection', 'btn-links'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.disabled = disabled;
  });
}

function hideOverlay() {
  chrome.runtime.sendMessage({ action: 'hideOverlay' });
}

function openWebApp() {
  chrome.tabs.create({ url: 'http://localhost:8000' });
}
