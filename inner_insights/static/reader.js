import { $, api, formatNumber, initSettings, option, watchStatus } from './common.js';

const sectionId = Number(window.location.pathname.split('/').pop());
let initialized = false, initializing = false;

// Stored offsets count Unicode code points. Array.from avoids splitting astral
// characters into JavaScript's two UTF-16 code units when marking a passage.
function paragraphNode(paragraph, start, end) {
  const p = document.createElement('p'); p.dataset.start = paragraph.start;
  const left = Math.max(start, paragraph.start), right = Math.min(end, paragraph.end);
  if (right > left) {
    const characters = Array.from(paragraph.text);
    const mark = document.createElement('mark'); mark.textContent = characters.slice(left - paragraph.start, right - paragraph.start).join('');
    p.append(document.createTextNode(characters.slice(0, left - paragraph.start).join('')), mark,
      document.createTextNode(characters.slice(right - paragraph.start).join('')));
  } else p.textContent = paragraph.text;
  return p;
}

async function loadContents(collectionId, value) {
  const params = value === 'intro' ? 'kind=collection_front_matter' : value === 'appendices' ? 'kind=appendix' : `book_number=${value}`;
  const sections = await api(`/api/collections/${collectionId}/contents?${params}`);
  $('#section-list').replaceChildren();
  for (const section of sections) {
    const link = document.createElement('a'); link.href = `/read/${section.id}`; link.className = 'contents-item';
    if (section.id === sectionId) link.setAttribute('aria-current', 'page');
    if (section.chapter_number !== null) { const label = document.createElement('span'); label.className = 'contents-chapter'; label.textContent = `CHAPTER ${section.chapter_number}`; link.append(label); }
    link.append(document.createTextNode(section.title)); $('#section-list').append(link);
  }
  $('#section-list [aria-current=page]')?.scrollIntoView({ block: 'nearest' });
}

async function initialize() {
  initializing = true;
  try {
    const section = await api(`/api/reader/sections/${sectionId}`);
    const [books, bounds] = await Promise.all([api(`/api/collections/${section.collection_id}/books`), api(`/api/collections/${section.collection_id}/boundaries`)]);
    document.title = `${section.title} · inner-insights`;
    $('#reader-collection').textContent = section.collection_title;
    $('#reader-book-title').textContent = [section.author, section.book_title || section.collection_title].filter(Boolean).join(' · ');
    $('#reader-title').textContent = section.title;
    $('#reader-chapter').textContent = section.chapter_number !== null ? `Chapter ${section.chapter_number}` : section.section_type === 'appendix' ? 'From the appendices' : 'From the collection';
    $('#reading-time').textContent = `About ${Math.max(1, Math.ceil(section.word_count / 200))} min read`;
    $('#reading-progress').textContent = `Section ${formatNumber(section.position + 1)} of ${formatNumber(section.section_count)}`;
    $('#reader-book').replaceChildren(option('intro', 'Introduction'), ...books.map(book => option(book.book_number, book.title)), option('appendices', 'Appendices'));
    $('#reader-book').value = section.book_number !== null ? String(section.book_number) : section.section_type === 'appendix' ? 'appendices' : 'intro';
    $('#reader-book').addEventListener('change', () => loadContents(section.collection_id, $('#reader-book').value));
    await loadContents(section.collection_id, $('#reader-book').value);
    $('#collection-start').href = `/read/${bounds.first_id}`; $('#collection-end').href = `/read/${bounds.last_id}`;
    const params = new URLSearchParams(window.location.search);
    let start = Number(params.get('at')), end = Number(params.get('to'));
    if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end <= start || end > section.char_length) start = end = 0;
    $('#paragraphs').replaceChildren(...section.paragraphs.map(p => paragraphNode(p, start, end)));
    $('#highlight-note').hidden = end === 0;
    $('#clear-highlight').addEventListener('click', () => {
      $('#paragraphs').querySelectorAll('mark').forEach(mark => mark.replaceWith(document.createTextNode(mark.textContent)));
      $('#highlight-note').hidden = true; history.replaceState(null, '', window.location.pathname);
    });
    for (const [selector, id] of [['#previous-section', section.previous_id], ['#next-section', section.next_id]]) {
      const link = $(selector);
      if (id) link.href = `/read/${id}`;
      else { link.setAttribute('aria-disabled', 'true'); link.removeAttribute('href'); }
    }
    if (!section.next_id) $('#continuation-title').textContent = 'You’ve reached the end of the collection.';
    $('#reader-notice').hidden = true; $('#reading-paper').hidden = false;
    await initSettings(); initialized = true;
    requestAnimationFrame(() => { const mark = $('#paragraphs mark'); if (mark) mark.parentElement.scrollIntoView({ block: 'center' }); });
  } catch (error) { $('#reader-notice').replaceChildren(document.createTextNode(error.message)); $('#reader-notice').classList.add('error'); }
  finally { initializing = false; }
}

$('#show-contents').addEventListener('click', () => { const opened = document.body.classList.toggle('contents-open'); $('#show-contents').setAttribute('aria-expanded', String(opened)); });
$('.close-contents').addEventListener('click', () => { document.body.classList.remove('contents-open'); $('#show-contents').setAttribute('aria-expanded', 'false'); });
let size = 1;
function setSize(next) { size = Math.max(0, Math.min(3, next)); document.body.classList.remove('text-small', 'text-large', 'text-larger'); if (size !== 1) document.body.classList.add(['text-small', '', 'text-large', 'text-larger'][size]); }
$('#smaller-type').addEventListener('click', () => setSize(size - 1));
$('#larger-type').addEventListener('click', () => setSize(size + 1));
watchStatus(async status => {
  if (status.reader_ready && !initialized && !initializing) await initialize();
  else if (!status.reader_ready && status.error) { $('#reader-notice').textContent = status.error; $('#reader-notice').classList.add('error'); }
});
