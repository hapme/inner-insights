"""Opt-in checks against the running local site and its real database.

PowerShell: $env:INNER_INSIGHTS_LIVE_TESTS='1'
            uv run python -m unittest discover -s tests -p test_web_live.py -v
The preference test restores its previous value, even if an assertion fails.
"""
import os
import unittest

import httpx
import psycopg

from inner_insights.engine import Config


@unittest.skipUnless(os.getenv('INNER_INSIGHTS_LIVE_TESTS') == '1', 'Live site checks are opt-in')
class LiveTests(unittest.TestCase):
    def setUp(self):
        self.client = httpx.Client(base_url='http://127.0.0.1:8000', timeout=90)
        config = Config.from_env()
        self.conn = psycopg.connect(host=config.host, port=config.port, dbname=config.database,
                                   user=config.user, password=config.password, autocommit=True)

    def tearDown(self):
        self.conn.close()
        self.client.close()

    def test_every_chunk_has_exact_reader_text_and_continuous_section_positions(self):
        total, mapped, matching = self.conn.execute('''
            SELECT count(*),count(l.chunk_id),count(*) FILTER (WHERE
              substring(s.content FROM l.char_start+1 FOR l.char_end-l.char_start)=b.content)
            FROM public.book_chunks b LEFT JOIN inner_insights.chunk_locations l ON l.chunk_id=b.id
            LEFT JOIN inner_insights.sections s ON s.id=l.section_id
        ''').fetchone()
        self.assertGreater(total, 0)
        self.assertEqual((total, total), (mapped, matching))
        gaps = self.conn.execute('''SELECT count(*) FROM (
            SELECT position,row_number() OVER(PARTITION BY collection_id ORDER BY position)-1 AS expected
            FROM inner_insights.sections) positions WHERE position<>expected''').fetchone()[0]
        self.assertEqual(gaps, 0)

    def test_all_search_modes_and_exact_book_chapter_filters(self):
        collection = self.client.get('/api/collections').json()[0]['id']
        for mode in ['keyword', 'semantic', 'both']:
            with self.subTest(mode=mode):
                response = self.client.post('/api/search', json={
                    'query': 'awareness', 'mode': mode, 'collection_id': collection, 'top_k': 3})
                self.assertEqual(response.status_code, 200, response.text[:300])
                self.assertEqual(len(response.json()['results']), 3)
                for hit in response.json()['results']:
                    reader_id = int(hit['reader_url'].split('/read/')[1].split('?')[0])
                    section = self.client.get(f'/api/reader/sections/{reader_id}').json()
                    response2 = self.client.post('/api/search', json={
                        'query': 'awareness', 'mode': mode, 'collection_id': collection,
                        'book_number': section['book_number'], 'section_id': reader_id, 'top_k': 2})
                    self.assertEqual(response2.status_code, 200, response2.text[:300])
                    self.assertTrue(response2.json()['results'])
                    self.assertTrue(all(h['reader_url'].startswith(f'/read/{reader_id}?')
                                        for h in response2.json()['results']))
                    break

    def test_preferences_are_in_postgres_and_gate_technical_data(self):
        previous = self.client.get('/api/settings').json()
        collection = self.client.get('/api/collections').json()[0]['id']
        try:
            for value in [True, False]:
                response = self.client.put('/api/settings', json={'show_technical_details': value})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(self.conn.execute('SELECT show_technical_details FROM inner_insights.settings WHERE id=1').fetchone()[0], value)
                data = self.client.post('/api/search', json={
                    'query': 'meditation', 'mode': 'both', 'collection_id': collection, 'top_k': 2}).json()
                self.assertEqual('technical' in data, value)
                self.assertTrue(all(('technical' in hit) == value for hit in data['results']))
        finally:
            self.client.put('/api/settings', json=previous).raise_for_status()

    def test_first_and_last_sections_have_correct_boundary_links(self):
        for collection in self.client.get('/api/collections').json():
            bounds = self.client.get(f"/api/collections/{collection['id']}/boundaries").json()
            first = self.client.get(f"/api/reader/sections/{bounds['first_id']}").json()
            last = self.client.get(f"/api/reader/sections/{bounds['last_id']}").json()
            self.assertIsNone(first['previous_id'])
            self.assertIsNone(last['next_id'])
            self.assertEqual(last['position'], bounds['count']-1)
            self.assertTrue(first['paragraphs'])
            self.assertTrue(last['paragraphs'])

    def test_author_filters_are_or_combined_and_apply_to_every_retriever(self):
        authors=self.client.get('/api/authors').json()
        self.assertGreaterEqual(len(authors),2)
        names=[row['name'] for row in authors[:2]]
        for mode in ['keyword','semantic','both']:
            for chosen in [[names[0]],names]:
                with self.subTest(mode=mode,selection_size=len(chosen)):
                    response=self.client.post('/api/search',json={
                        'query':'life','mode':mode,'authors':chosen,'top_k':5})
                    self.assertEqual(response.status_code,200,response.text[:300])
                    results=response.json()['results']
                    self.assertTrue(results)
                    self.assertTrue(all(hit['author'] in chosen for hit in results))
                    hit=results[0]
                    section_id=hit['reader_url'].split('/read/')[1].split('?')[0]
                    self.assertEqual(self.client.get('/api/reader/sections/'+section_id).json()['author'],hit['author'])
        self.assertEqual(self.client.post('/api/search',json={
            'query':'life','mode':'keyword','authors':["not-a-real-author'; SELECT 1 --"]}).status_code,422)


if __name__ == '__main__':
    unittest.main()
