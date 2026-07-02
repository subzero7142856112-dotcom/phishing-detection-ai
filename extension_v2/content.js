/**
 * content.js — Phishing Detector Gmail Extractor
 * Runs on https://mail.google.com/*
 * Extracts email data including hidden URLs behind anchor text
 */

// ============================================================
// UTILITIES
// ============================================================

function getCleanEmail(str) {
  if (!str) return "";
  const m = str.match(/<([a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,})>/);
  if (m) return m[1].toLowerCase();
  const m2 = str.match(/[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}/);
  if (m2) return m2[0].toLowerCase();
  return str.trim();
}

function getDomain(url) {
  try {
    return new URL(url).hostname.toLowerCase();
  } catch {
    return url;
  }
}

function isGmailUILink(url, text) {
  if (!url) return true;
  const gmailDomains = [
    "mail.google.com", "accounts.google.com", "google.com",
    "support.google.com", "policies.google.com"
  ];
  try {
    const domain = new URL(url).hostname;
    if (gmailDomains.some(d => domain.endsWith(d))) return true;
  } catch {}
  // Skip Gmail UI buttons/nav text
  const uiTexts = ["reply", "forward", "unsubscribe", "report spam",
    "move to", "label", "more", "print", "new window", "download"];
  if (text && uiTexts.some(t => text.toLowerCase().includes(t))) return true;
  return false;
}

// ============================================================
// FIND EMAIL CONTAINER — Multiple fallback strategies
// ============================================================

function findEmailContainer() {
  // Strategy 1: Latest expanded message
  const expanded = document.querySelectorAll('[data-message-id]');
  if (expanded.length > 0) return expanded[expanded.length - 1];

  // Strategy 2: .ii.gt (classic Gmail body)
  const iiGt = document.querySelectorAll('.ii.gt');
  if (iiGt.length > 0) return iiGt[iiGt.length - 1];

  // Strategy 3: .a3s (email body text)
  const a3s = document.querySelectorAll('.a3s');
  if (a3s.length > 0) return a3s[a3s.length - 1];

  // Strategy 4: role=main
  return document.querySelector('[role="main"]');
}

// ============================================================
// EXTRACT SUBJECT
// ============================================================

function extractSubject() {
  const selectors = [
    'h2.hP',
    '[data-legacy-thread-id] h2',
    '.ha h2',
    '[role="main"] h2',
    '.nH h2'
  ];
  for (const sel of selectors) {
    const el = document.querySelector(sel);
    if (el && el.textContent.trim()) return el.textContent.trim();
  }
  return "";
}

// ============================================================
// EXTRACT SENDER
// ============================================================

function extractSender() {
  const result = { name: "", email: "", full: "" };

  // Strategy 1: [email] attribute — most reliable
  const emailEls = document.querySelectorAll('[email]');
  for (const el of emailEls) {
    const email = el.getAttribute('email');
    if (email && email.includes('@')) {
      result.email = email.toLowerCase();
      result.name = el.textContent.trim();
      result.full = result.name
        ? `${result.name} <${result.email}>`
        : result.email;
      break;
    }
  }

  // Strategy 2: data-hovercard-id
  if (!result.email) {
    const hoverEl = document.querySelector('[data-hovercard-id]');
    if (hoverEl) {
      const hid = hoverEl.getAttribute('data-hovercard-id');
      if (hid && hid.includes('@')) {
        result.email = hid.toLowerCase();
        result.name = hoverEl.textContent.trim();
        result.full = result.name ? `${result.name} <${result.email}>` : result.email;
      }
    }
  }

  // Strategy 3: .gD element
  if (!result.email) {
    const gdEl = document.querySelector('.gD');
    if (gdEl) {
      result.email = getCleanEmail(gdEl.textContent || gdEl.getAttribute('email') || '');
      result.name = gdEl.textContent.trim();
      result.full = result.email;
    }
  }

  return result;
}

// ============================================================
// EXTRACT DATE
// ============================================================

function extractDate() {
  const selectors = [
    '.g3',
    '[title*="20"]',
    'span[title*=":"]',
    '.aJ6Mbb'
  ];
  for (const sel of selectors) {
    const el = document.querySelector(sel);
    if (el) {
      const title = el.getAttribute('title') || el.textContent.trim();
      if (title && title.length > 3) return title;
    }
  }
  return "";
}

// ============================================================
// EXTRACT RECIPIENT
// ============================================================

function extractRecipient() {
  // Look for "to me" or actual recipient
  const toSelectors = ['.g2', '.aZo', '.ajA'];
  for (const sel of toSelectors) {
    const el = document.querySelector(sel);
    if (el && el.textContent.trim()) return el.textContent.trim();
  }
  return "";
}

// ============================================================
// EXTRACT LINKS — Including hidden URLs (THE KEY FEATURE)
// ============================================================

function extractLinks(container) {
  if (!container) return [];

  const links = [];
  const seen = new Set();

  // Get all anchor tags in email body
  const anchors = container.querySelectorAll('a[href]');

  for (const a of anchors) {
    const actualUrl = a.href || a.getAttribute('href') || '';
    const anchorText = a.textContent.trim();
    const displayedText = a.innerText.trim();

    // Skip Gmail UI links
    if (isGmailUILink(actualUrl, anchorText)) continue;
    if (!actualUrl || actualUrl === '#' || actualUrl.startsWith('javascript:')) continue;

    // Skip duplicates
    const key = actualUrl + '|' + anchorText;
    if (seen.has(key)) continue;
    seen.add(key);

    // THE KEY: detect hidden URLs
    // Check if visible text looks like a URL but differs from actual href
    const textLooksLikeUrl = /^https?:\/\//.test(anchorText) || /^www\./.test(anchorText);
    const isHidden = textLooksLikeUrl
      ? anchorText.toLowerCase().replace('www.', '') !== getDomain(actualUrl)
      : anchorText.length > 0 && !anchorText.toLowerCase().includes(getDomain(actualUrl));

    // URL mismatch: displayed text is a URL but differs from actual
    const anchorUrlMismatch = textLooksLikeUrl &&
      getDomain(anchorText) !== getDomain(actualUrl);

    links.push({
      anchor_text: anchorText.substring(0, 200),
      actual_url: actualUrl.substring(0, 500),
      displayed_text: displayedText.substring(0, 200),
      domain: getDomain(actualUrl),
      is_hidden_url: isHidden,
      anchor_url_mismatch: anchorUrlMismatch
    });
  }

  return links;
}

// ============================================================
// EXTRACT ATTACHMENTS
// ============================================================

function extractAttachments() {
  const attachments = [];
  // Gmail attachment selectors
  const selectors = ['.aZo', '.aQH', '[data-tooltip*="Download"]', '.aV3'];
  for (const sel of selectors) {
    document.querySelectorAll(sel).forEach(el => {
      const name = el.textContent.trim() || el.getAttribute('data-tooltip') || '';
      if (name && name.length > 2) {
        const ext = name.includes('.') ? name.split('.').pop().toLowerCase() : '';
        attachments.push({
          name: name.substring(0, 100),
          type: ext || 'unknown',
          visible: true
        });
      }
    });
  }
  return attachments;
}

// ============================================================
// EXTRACT BODY TEXT + HTML
// ============================================================

function extractBody(container) {
  if (!container) return { text: "", html: "" };

  // Get text
  let text = "";
  const bodySelectors = ['.a3s', '.a3s.aiL', '.ii.gt .a3s', '.ii.gt'];
  for (const sel of bodySelectors) {
    const els = container.querySelectorAll(sel);
    if (els.length > 0) {
      text = Array.from(els).map(e => e.innerText.trim()).join('\n\n');
      if (text.length > 20) break;
    }
  }
  if (!text || text.length < 20) {
    text = container.innerText.substring(0, 8000).trim();
  }

  // Get HTML (limited)
  let html = "";
  const htmlEl = container.querySelector('.a3s') || container.querySelector('.ii.gt');
  if (htmlEl) {
    html = htmlEl.innerHTML.substring(0, 10000);
  }

  return { text: text.substring(0, 8000), html };
}

// ============================================================
// MAIN EXTRACTOR
// ============================================================

function extractFullEmail() {
  const container = findEmailContainer();
  const sender = extractSender();
  const { text, html } = extractBody(container);
  const links = extractLinks(container);
  const attachments = extractAttachments();

  return {
    source: "chrome_extension",
    provider: "gmail",
    mode: "current_email",
    subject: extractSubject(),
    from_addr: sender.email,
    from_name: sender.name,
    to_addr: extractRecipient(),
    date: extractDate(),
    body: text,
    html: html,
    links: links,
    attachments: attachments,
    metadata: {
      page_url: window.location.href,
      user_agent: navigator.userAgent.substring(0, 100),
      extraction_time: new Date().toISOString(),
      headers_available: false,
      spf: "unknown",
      dkim: "unknown",
      dmarc: "unknown"
    }
  };
}

function extractLinksOnly() {
  const container = findEmailContainer();
  const links = extractLinks(container);
  return {
    source: "chrome_extension",
    provider: "gmail",
    mode: "link_only",
    from_addr: extractSender().email,
    subject: extractSubject(),
    body: links.map(l => l.actual_url).join('\n'),
    links: links,
    metadata: {
      page_url: window.location.href,
      extraction_time: new Date().toISOString(),
      headers_available: false,
      spf: "unknown", dkim: "unknown", dmarc: "unknown"
    }
  };
}

function extractSelectedText() {
  const selected = window.getSelection().toString().trim();
  const sender = extractSender();
  return {
    source: "chrome_extension",
    provider: "gmail",
    mode: "selected_text",
    subject: extractSubject(),
    from_addr: sender.email,
    from_name: sender.name,
    body: selected,
    links: [],
    metadata: {
      page_url: window.location.href,
      extraction_time: new Date().toISOString(),
      headers_available: false,
      spf: "unknown", dkim: "unknown", dmarc: "unknown"
    }
  };
}

// ============================================================
// WARNING OVERLAY
// ============================================================

function removeOverlay() {
  const existing = document.getElementById('phishing-detector-overlay');
  if (existing) existing.remove();
}

function showOverlay(verdict, score, evidence) {
  removeOverlay();

  const colors = {
    phishing:  { bg: '#1A0808', border: '#FF3B3B', text: '#FF3B3B', icon: '🚨' },
    suspicious:{ bg: '#1A1000', border: '#FFB800', text: '#FFB800', icon: '⚠️' },
    legitimate:{ bg: '#001A0D', border: '#00E87A', text: '#00E87A', icon: '✅' }
  };
  const c = colors[verdict] || colors.legitimate;

  // Inject styles once
  if (!document.getElementById('pd-styles')) {
    const styleEl = document.createElement('style');
    styleEl.id = 'pd-styles';
    styleEl.textContent = `
      @keyframes pd-slide-in{from{opacity:0;transform:translateX(20px)}to{opacity:1;transform:translateX(0)}}
      @keyframes pd-fade-out{from{opacity:1;transform:translateX(0)}to{opacity:0;transform:translateX(20px)}}
      #phishing-detector-overlay{animation:pd-slide-in 0.3s ease}
      #phishing-detector-overlay.hiding{animation:pd-fade-out 0.4s ease forwards}
    `;
    document.head.appendChild(styleEl);
  }

  const overlay = document.createElement('div');
  overlay.id = 'phishing-detector-overlay';
  overlay.style.cssText = `
    position:fixed;top:70px;right:20px;z-index:999999;
    background:${c.bg};border:1.5px solid ${c.border};
    border-radius:10px;padding:12px 16px;max-width:340px;
    font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
    box-shadow:0 4px 20px rgba(0,0,0,0.5);
  `;

  const topRow = `
    <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px">
      <div style="display:flex;align-items:center;gap:8px">
        <span style="font-size:18px">${c.icon}</span>
        <span style="color:${c.text};font-weight:700;font-size:14px">
          ${verdict.toUpperCase()} — ${Math.round(score*100)}%
        </span>
      </div>
      <button id="pd-close-btn"
        style="background:none;border:none;color:#666;cursor:pointer;font-size:18px;padding:0 4px;line-height:1;transition:color 0.15s"
        onmouseover="this.style.color='#fff'"
        onmouseout="this.style.color='#666'">×</button>
    </div>
  `;

  const evidenceHTML = (evidence || []).slice(0, 2).map(e =>
    `<div style="font-size:11px;color:#8A9BBF;margin-top:4px">• ${e}</div>`
  ).join('');

  overlay.innerHTML = topRow + evidenceHTML +
    `<div style="font-size:10px;color:#3A5F80;margin-top:8px;border-top:1px solid #1E3A5F;padding-top:6px">
      Phishing Detector — Local AI Analysis
    </div>`;

  document.body.appendChild(overlay);

  // Close function with fade-out
  function closeOverlay() {
    const el = document.getElementById('phishing-detector-overlay');
    if (!el) return;
    el.classList.add('hiding');
    setTimeout(() => { if (el.parentNode) el.remove(); }, 420);
  }

  // X button
  document.getElementById('pd-close-btn').addEventListener('click', closeOverlay);

  // Auto-dismiss after 10 seconds
  setTimeout(closeOverlay, 10000);
}

// ============================================================
// MESSAGE LISTENER
// ============================================================

chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {

  if (request.action === 'extractEmail') {
    try {
      const data = extractFullEmail();
      sendResponse({ success: true, data });
    } catch (e) {
      sendResponse({ success: false, error: e.message });
    }
  }

  else if (request.action === 'extractLinks') {
    try {
      const data = extractLinksOnly();
      sendResponse({ success: true, data });
    } catch (e) {
      sendResponse({ success: false, error: e.message });
    }
  }

  else if (request.action === 'extractSelection') {
    try {
      const selected = window.getSelection().toString().trim();
      if (!selected || selected.length < 5) {
        sendResponse({ success: false, error: 'No text selected' });
      } else {
        const data = extractSelectedText();
        sendResponse({ success: true, data });
      }
    } catch (e) {
      sendResponse({ success: false, error: e.message });
    }
  }

  else if (request.action === 'showOverlay') {
    showOverlay(request.verdict, request.score, request.evidence);
    sendResponse({ success: true });
  }

  else if (request.action === 'hideOverlay') {
    removeOverlay();
    sendResponse({ success: true });
  }

  return true; // Keep channel open for async
});
