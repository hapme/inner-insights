export const $ = (selector, root = document) => root.querySelector(selector);
export const formatNumber = value => new Intl.NumberFormat().format(value);

export async function api(path, options = {}) {
  let response;
  try { response = await fetch(path, { ...options, headers: { 'Content-Type': 'application/json', ...options.headers } }); }
  catch (error) { if (error.name === 'AbortError') throw error; throw new Error('The workspace could not be reached. Check that the app is running.'); }
  const data = await response.json().catch(() => null);
  if (!response.ok) throw new Error(typeof data?.detail === 'string' ? data.detail : 'The request could not be completed. Please try again.');
  return data;
}

let toastTimer;
export function toast(message) {
  const box = $('#toast');
  box.textContent = message; box.classList.add('visible');
  clearTimeout(toastTimer); toastTimer = setTimeout(() => box.classList.remove('visible'), 3200);
}

export async function copyText(text) {
  try { await navigator.clipboard.writeText(text); }
  catch {
    const input = document.createElement('textarea'); input.value = text;
    input.className = 'clipboard-helper'; document.body.append(input); input.select();
    const copied = document.execCommand('copy'); input.remove();
    if (!copied) { toast('Copy is unavailable in this browser.'); return; }
  }
  toast('Citation copied');
}

export function option(value, label) {
  const item = document.createElement('option'); item.value = value; item.textContent = label; return item;
}

export function watchStatus(onStatus) {
  let stopped = false;
  async function poll() {
    try {
      const status = await api('/api/status');
      await onStatus(status);
      if (status.ready) return;
    } catch (error) { await onStatus({ error: error.message, phase: 'Waiting for the workspace', reader_ready: false }); }
    if (!stopped) setTimeout(poll, 1500);
  }
  poll();
  return () => { stopped = true; };
}

let preferences = { show_technical_details: false };
let settingsPromise;
export function initSettings(onSave = () => {}) {
  if (settingsPromise) return settingsPromise;
  settingsPromise = (async () => {
    preferences = await api('/api/settings');
    const dialog = $('#settings-dialog'), checkbox = $('#show-details');
    document.querySelectorAll('.settings-button').forEach(button => {
      button.disabled = false;
      button.addEventListener('click', () => { checkbox.checked = preferences.show_technical_details; $('#settings-error').hidden = true; dialog.showModal(); });
    });
    $('.close-settings').addEventListener('click', () => dialog.close());
    dialog.addEventListener('click', event => { if (event.target === dialog) { const r = dialog.getBoundingClientRect(); if (event.clientX < r.left || event.clientX > r.right || event.clientY < r.top || event.clientY > r.bottom) dialog.close(); } });
    $('#settings-form').addEventListener('submit', async event => {
      event.preventDefault(); const button = $('button[type=submit]', event.target); button.disabled = true;
      try {
        preferences = await api('/api/settings', { method: 'PUT', body: JSON.stringify({ show_technical_details: checkbox.checked }) });
        dialog.close(); toast('Preferences saved'); await onSave(preferences);
      } catch (error) { $('#settings-error').textContent = error.message; $('#settings-error').hidden = false; }
      finally { button.disabled = false; }
    });
    return preferences;
  })().catch(error => { settingsPromise = null; throw error; });
  return settingsPromise;
}
