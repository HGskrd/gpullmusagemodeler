const TAB_PARAM = 'tab_id';
const TAB_STORAGE_KEY = 'planner_tab_id';

function newTabId() {
  if (window.crypto && window.crypto.randomUUID) return window.crypto.randomUUID();
  const bytes = new Uint32Array(4);
  if (window.crypto && window.crypto.getRandomValues) {
    window.crypto.getRandomValues(bytes);
    return Array.from(bytes, n => n.toString(16).padStart(8, '0')).join('-');
  }
  return `${Date.now().toString(16)}-${Math.random().toString(16).slice(2)}`;
}

function storedTabId() {
  try {
    return window.sessionStorage.getItem(TAB_STORAGE_KEY);
  } catch {
    return null;
  }
}

function setStoredTabId(tabId) {
  try {
    window.sessionStorage.setItem(TAB_STORAGE_KEY, tabId);
  } catch {}
}

function removeTabIdFromUrl() {
  const current = new URL(window.location.href);
  if (!current.searchParams.has(TAB_PARAM)) return;
  current.searchParams.delete(TAB_PARAM);
  const clean = `${current.pathname}${current.search}${current.hash}`;
  window.history.replaceState(null, '', clean || '/');
}

function initTabId() {
  const params = new URLSearchParams(window.location.search);
  const legacyUrlTabId = params.get(TAB_PARAM);
  const tabId = storedTabId() || legacyUrlTabId || newTabId();
  setStoredTabId(tabId);
  removeTabIdFromUrl();
  return tabId;
}

const currentTabIdValue = initTabId();

function currentTabId() {
  return currentTabIdValue;
}

function withTabUrl(url) {
  const next = new URL(url, window.location.origin);
  next.searchParams.delete(TAB_PARAM);
  return `${next.pathname}${next.search}`;
}

function requestHeaders(extra = {}) {
  return {
    'X-Tab-ID': currentTabId(),
    ...extra,
  };
}
