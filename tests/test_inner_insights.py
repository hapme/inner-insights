"""Reader integrity and the HTTP boundary, without loading a model or database."""
import unittest

from fastapi.testclient import TestClient

from inner_insights.app import create_app
from inner_insights.reader import ReaderIntegrityError, paragraphs, reconstruct_section


def chunk(identifier, start, end, text, index):
    return {"id": identifier, "content": text, "metadata": {
        "section_number": 1, "section_type": "chapter", "chunk_in_section": index,
        "section_char_start": start, "section_char_end": end}}


class ReaderTests(unittest.TestCase):
    def test_unicode_overlap_is_removed_without_changing_characters(self):
        text = "A 🌱 grows.\n\nQuietly."
        result, locations = reconstruct_section([
            chunk(1, 0, 13, text[:13], 0), chunk(2, 8, len(text), text[8:], 1)])
        self.assertEqual(result, text)
        for identifier, start, end in locations:
            self.assertEqual(result[start:end], text[start:end])
        for paragraph in paragraphs(result):
            self.assertEqual(result[paragraph['start']:paragraph['end']], paragraph['text'])

    def test_gap_is_rejected(self):
        with self.assertRaisesRegex(ReaderIntegrityError, 'Gap'):
            reconstruct_section([chunk(1, 0, 3, 'abc', 0), chunk(2, 4, 7, 'efg', 1)])

    def test_conflicting_overlap_is_rejected(self):
        with self.assertRaisesRegex(ReaderIntegrityError, 'disagree'):
            reconstruct_section([chunk(1, 0, 3, 'abc', 0), chunk(2, 2, 5, 'Xde', 1)])

    def test_missing_start_or_wrong_length_is_rejected(self):
        for row in [chunk(1, 1, 4, 'abc', 0), chunk(1, 0, 4, 'abc', 0)]:
            with self.subTest(row=row), self.assertRaises(ReaderIntegrityError):
                reconstruct_section([row])


class FakeEngine:
    reader_ready = True

    def __init__(self):
        self.preference = False
        self.requests = []

    def start(self): pass
    def close(self): pass
    def require_reader(self): return self
    def status(self): return {'ready': True}
    def settings(self): return {'show_technical_details': self.preference}

    def update_settings(self, value):
        self.preference = value
        return self.settings()

    def section(self, identifier): return None
    def boundaries(self, identifier): return {'first_id': 2, 'last_id': 99, 'count': 98}

    def search(self, request):
        self.requests.append(request)
        return {'mode': request.mode, 'results': []}


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.engine = FakeEngine()
        self.client = TestClient(create_app(self.engine))

    def test_only_public_assets_are_served(self):
        self.assertEqual(self.client.get('/').status_code, 200)
        self.assertEqual(self.client.get('/assets/search.js').status_code, 200)
        for path in ['/.env', '/compose.yaml', '/pdf', '/download',
                     '/private-source.pdf',
                     '/assets/%2e%2e/%2e%2e/.env', '/assets/%2e%2e/%2e%2e/private-source.pdf']:
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 404)

    def test_modes_filters_and_limits_are_validated(self):
        for mode in ['keyword', 'semantic', 'both']:
            response = self.client.post('/api/search', json={
                'query': 'awareness', 'mode': mode, 'collection_id': 1,
                'book_number': 2, 'section_id': 10, 'top_k': 5})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(self.engine.requests[-1].mode, mode)
            self.assertEqual(self.engine.requests[-1].section_id, 10)
        for override in [{'query': ' '}, {'mode': 'sql'}, {'top_k': 100}, {'path': '.env'}]:
            self.assertEqual(self.client.post('/api/search', json={
                'query': 'awareness', 'collection_id': 1, **override}).status_code, 422)

    def test_setting_defaults_off_and_requires_boolean_and_same_origin(self):
        self.assertFalse(self.client.get('/api/settings').json()['show_technical_details'])
        self.assertEqual(self.client.put('/api/settings', json={'show_technical_details': 'false'}).status_code, 422)
        self.assertEqual(self.client.put('/api/settings', headers={'Origin': 'https://other.example'},
                                        json={'show_technical_details': True}).status_code, 403)
        self.assertEqual(self.client.put('/api/settings', json={'show_technical_details': True}).status_code, 200)
        self.assertTrue(self.client.get('/api/settings').json()['show_technical_details'])

    def test_reader_boundaries_and_missing_section(self):
        self.assertEqual(self.client.get('/read/start?collection=1', follow_redirects=False).headers['location'], '/read/2')
        self.assertEqual(self.client.get('/read/start?collection=1&end=true', follow_redirects=False).headers['location'], '/read/99')
        self.assertEqual(self.client.get('/api/reader/sections/999999').status_code, 404)

    def test_host_and_security_headers(self):
        self.assertEqual(self.client.get('/', headers={'Host': 'other.example'}).status_code, 400)
        response = self.client.get('/api/settings')
        self.assertEqual(response.headers['cache-control'], 'no-store')
        self.assertIn("object-src 'none'", response.headers['content-security-policy'])


if __name__ == '__main__':
    unittest.main()
