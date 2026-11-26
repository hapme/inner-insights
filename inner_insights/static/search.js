import { $, api, copyText, formatNumber, initSettings, option, watchStatus } from './common.js';

const STORAGE = 'inner-insights.search';
let mode = 'both', ready = {}, initialized = false, initializing = false, searching = false;
let response = null, restored = null, collections = [];
const selectedAuthors = () => Array.from(document.querySelectorAll('#author-options input:checked')).map(input => input.value);
function authorSummary() {
  const count = selectedAuthors().length;
  $('#author-summary').textContent = count ? `${count} ${count === 1 ? 'author' : 'authors'} selected` : 'All authors';
}
function collectionOptions(saved = $('#collection').value) {
  const authors = selectedAuthors();
  const eligible = collections.filter(c => !authors.length || authors.includes(c.author));
  $('#collection').replaceChildren(option('', 'All collections'), ...eligible.map(c => option(c.id, c.title)));
  if (eligible.some(c => String(c.id) === String(saved))) $('#collection').value = saved;
}
async function authorsChanged() {
  authorSummary(); collectionOptions();
  try { await loadBooks(); }
  catch (error) { $('#search-error').textContent = error.message; $('#search-error').hidden = false; }
}
try { restored = JSON.parse(sessionStorage.getItem(STORAGE)); } catch { /* Private-browser storage may be unavailable. */ }

function saveState() {
  try { sessionStorage.setItem(STORAGE, JSON.stringify({ query: $('#query').value, mode,
    collection: $('#collection').value, book: $('#book').value, chapter: $('#chapter').value,
    authors: selectedAuthors(),
    top_k: $('#top-k').value, response, scroll: window.scrollY })); } catch { /* Results remain usable without storage. */ }
}

function updateButton() {
  const available = mode === 'keyword' ? ready.keyword_ready : ready.semantic_ready;
  $('#search-submit').disabled = searching || !initialized || !available;
  $('#search-submit').textContent = searching ? 'Searching…' : 'Search';
}

function setMode(value) {
  mode = value;
  document.querySelectorAll('[data-mode]').forEach(button => button.setAttribute('aria-pressed', String(button.dataset.mode === mode)));
  $('#method-description').textContent = { both: 'Words and meaning, together', keyword: 'Find the words you have in mind', semantic: 'Follow ideas and meaning' }[mode];
  updateButton();
}

async function loadBooks(savedBook = '') {
  const selected = collections.find(c => String(c.id) === $('#collection').value);
  if (selected) $('#collection-stats').textContent = `${formatNumber(selected.book_count)} books · ${formatNumber(selected.chapter_count)} chapters · A thought worth following.`;
  else {
    const names = selectedAuthors(), eligible = collections.filter(c => !names.length || names.includes(c.author));
    $('#collection-stats').textContent = `${formatNumber(new Set(eligible.map(c => c.author).filter(Boolean)).size)} authors · ${formatNumber(eligible.reduce((total, c) => total + c.book_count, 0))} books · A thought worth following.`;
  }
  const books = $('#collection').value ? await api(`/api/collections/${$('#collection').value}/books`) : [];
  $('#book').replaceChildren(option('', 'All books'), ...books.map(book => option(book.book_number, book.title)));
  $('#book').disabled = !$('#collection').value;
  if ([...$('#book').options].some(o => o.value === String(savedBook))) $('#book').value = savedBook;
  await loadChapters();
  document.querySelectorAll('.browse-link').forEach(link => {
    link.href = `/read/start?collection=${$('#collection').value || collections[0].id}`;
    link.classList.remove('disabled'); link.removeAttribute('aria-disabled');
  });
}

async function loadChapters(savedChapter = '') {
  $('#chapter').replaceChildren(option('', 'All chapters')); $('#chapter').disabled = true;
  if (!$('#book').value) return;
  const chapters = await api(`/api/collections/${$('#collection').value}/contents?book_number=${$('#book').value}`);
  for (const chapter of chapters) $('#chapter').append(option(chapter.id,
    chapter.chapter_number === null ? chapter.title : `${chapter.chapter_number}. ${chapter.title}`));
  $('#chapter').disabled = false;
  if ([...$('#chapter').options].some(o => o.value === String(savedChapter))) $('#chapter').value = savedChapter;
}

async function initialize() {
  initializing = true;
  try {
    collections = await api('/api/collections');
    if (!collections.length) throw new Error('No collection is available yet.');
    $('#collection').replaceChildren(option('', 'All collections'), ...collections.map(c => option(c.id, c.title)));
    const authors = await api('/api/authors');
    $('#author-options').replaceChildren();
    for (const author of authors) {
      const label = document.createElement('label'), input = document.createElement('input');
      input.type = 'checkbox'; input.value = author.name; input.checked = restored?.authors?.includes(author.name) || false;
      input.addEventListener('change', authorsChanged); label.append(input, document.createTextNode(author.name)); $('#author-options').append(label);
    }
    authorSummary();
    collectionOptions(restored?.collection || '');
    $('#collection-stats').textContent = `${formatNumber(authors.length)} authors · ${formatNumber(collections.reduce((total, c) => total + c.book_count, 0))} books · A thought worth following.`;
    if (restored?.collection && collections.some(c => String(c.id) === restored.collection)) $('#collection').value = restored.collection;
    await loadBooks(restored?.book || '');
    await loadChapters(restored?.chapter || '');
    const preferences = await initSettings(async () => { if (response && $('#query').value.trim()) await runSearch(); });
    initialized = true;
    if (restored) {
      $('#query').value = restored.query || ''; $('#top-k').value = restored.top_k || '10'; setMode(restored.mode || 'both');
      if (restored.response) {
        response = restored.response;
        // A saved result must not reveal details after the persistent setting is off.
        if (!preferences.show_technical_details) {
          delete response.technical; response.results.forEach(r => delete r.technical);
        }
        renderResults(response);
        requestAnimationFrame(() => window.scrollTo(0, restored.scroll || 0));
      }
    }
  } finally { initializing = false; updateButton(); }
}

function renderResults(data) {
  document.body.classList.add('has-results');
  $('#discovery').hidden = true; $('#results-section').hidden = false;
  const count = data.results.length;
  $('#results-summary').textContent = `${count} ${count === 1 ? 'passage' : 'passages'} · ${ { both: 'Words & meaning', keyword: 'Keyword search', semantic: 'Semantic search' }[data.mode] }`;
  $('#results').replaceChildren(); $('#empty-results').hidden = count !== 0;
  $('#search-technical').hidden = !data.technical;
  if (data.technical) {
    const times = Object.entries(data.technical.timings).map(([name, value]) => `${name.replace('_ms', '')}: ${value} ms`).join(' · ');
    $('#search-technical').textContent = `${times} · Candidates: ${data.technical.vector_candidates} semantic / ${data.technical.keyword_candidates} keyword`;
  }
  for (const row of data.results) {
    const card = $('#result-template').content.cloneNode(true);
    $('.result-book', card).textContent = row.book_title || 'Collection introduction';
    $('.result-author', card).textContent = row.author || 'Author not specified';
    $('.result-pages', card).textContent = row.reference || `Collection pp. ${row.page_start}–${row.page_end}`;
    const title = $('.result-title', card); title.textContent = row.chapter_title || row.book_title || 'An opening perspective'; title.href = row.reader_url;
    $('.result-excerpt', card).textContent = row.excerpt;
    $('.result-read', card).href = row.reader_url;
    $('.result-copy', card).addEventListener('click', () => copyText(row.citation));
    if (row.technical) {
      const t = row.technical, details = $('.result-technical', card); details.hidden = false;
      details.textContent = [t.vector_rank && `Semantic rank ${t.vector_rank}`, t.bm25_rank && `Keyword rank ${t.bm25_rank}`,
        t.rrf_score != null && `Fusion ${t.rrf_score.toFixed(6)}`, t.cosine_similarity != null && `Cosine ${t.cosine_similarity.toFixed(4)}`,
        t.bm25_score != null && `BM25 ${t.bm25_score.toFixed(3)}`].filter(Boolean).join(' · ');
    }
    $('#results').append(card);
  }
  $('#results').querySelectorAll('a').forEach(link => link.addEventListener('click', saveState));
}

async function runSearch() {
  if (searching || !initialized || !$('#query').value.trim()) return;
  searching = true; updateButton(); $('#search-error').hidden = true;
  try {
    response = await api('/api/search', { method: 'POST', body: JSON.stringify({ query: $('#query').value.trim(), mode,
      collection_id: $('#collection').value ? Number($('#collection').value) : null, authors: selectedAuthors(), book_number: $('#book').value ? Number($('#book').value) : null,
      section_id: $('#chapter').value ? Number($('#chapter').value) : null, top_k: Number($('#top-k').value) }) });
    renderResults(response); saveState();
  } catch (error) { $('#search-error').textContent = error.message; $('#search-error').hidden = false; }
  finally { searching = false; updateButton(); }
}

$('#search-form').addEventListener('submit', event => { event.preventDefault(); runSearch(); });
$('#clear-authors').addEventListener('click', () => { document.querySelectorAll('#author-options input').forEach(input => { input.checked = false; }); authorsChanged(); });
document.querySelectorAll('[data-mode]').forEach(button => button.addEventListener('click', () => setMode(button.dataset.mode)));
document.querySelectorAll('[data-query]').forEach(button => button.addEventListener('click', () => {
  $('#query').value = button.dataset.query; $('#query').focus(); runSearch();
}));
$('#book').addEventListener('change', () => loadChapters().catch(error => { $('#search-error').textContent = error.message; $('#search-error').hidden = false; }));
$('#collection').addEventListener('change', () => loadBooks().catch(error => { $('#search-error').textContent = error.message; $('#search-error').hidden = false; }));
$('.filters-toggle').addEventListener('click', event => { const expanded = event.target.getAttribute('aria-expanded') === 'true'; event.target.setAttribute('aria-expanded', String(!expanded)); $('#filter-row').hidden = expanded; });
$('#retry-startup').addEventListener('click', async () => { await api('/api/retry', { method: 'POST' }); $('#retry-startup').hidden = true; });
window.addEventListener('pagehide', saveState);

watchStatus(async status => {
  ready = status;
  $('#engine-status').classList.toggle('ready', !!status.ready);
  $('#engine-status span:last-child').textContent = status.ready ? 'Ready to explore' : status.reader_ready ? 'Collection ready' : 'Preparing workspace';
  $('#startup-banner').hidden = !!status.ready;
  $('#startup-title').textContent = status.phase;
  $('#startup-description').textContent = status.error || (status.reader_ready ? 'You can already browse the collection or choose Keyword search.' : 'Your reading text is being prepared. No files need to be opened.');
  $('#retry-startup').hidden = !status.error;
  if (status.reader_ready && !initialized && !initializing) await initialize();
  updateButton();
});
