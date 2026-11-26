"""Import correctness using synthetic documents, never a bundled real corpus."""
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from inner_insights.corpus import documents, extract, html_sections, chunk_text
from inner_insights.reader import reconstruct_section


class CharacterTokenizer:
    def encode(self,text,**kwargs): return list(range(len(text)))
    def __call__(self,text,**kwargs): return {'offset_mapping':[(i,i+1) for i in range(len(text))]}


class ImportTests(unittest.TestCase):
    def test_windows_reconstruct_all_unicode_without_gaps_or_duplication(self):
        text=('A quiet garden 🌿 gives room for thought.\n\n'*30).strip()
        rows=[]
        for index,(start,end,content) in enumerate(chunk_text(text,'Book: Sample\n',CharacterTokenizer(),target=200,overlap=30)):
            self.assertLessEqual(len('Book: Sample\n'+content),512)
            rows.append({'id':index,'content':content,'metadata':{
                'section_number':0,'section_type':'chapter','chunk_in_section':index,
                'section_char_start':start,'section_char_end':end}})
        self.assertGreater(len(rows),2)
        self.assertEqual(reconstruct_section(rows)[0],text)

    def test_html_preserves_sections_and_excludes_navigation_scripts_and_wrappers(self):
        raw='''<html><body><div id="pg-header"><p>Publisher wrapper</p></div>
        <nav><p>Menu</p></nav><script>bad()</script><h2>First</h2>
        <blockquote><p>A real paragraph.</p></blockquote><h2>Second</h2>
        <p>A verse<br>Another line</p><footer>Publisher footer</footer></body></html>'''
        sections=html_sections(raw)
        self.assertEqual(len(sections),2)
        self.assertEqual(sections[0],('First','A real paragraph.'))
        self.assertIn('\n',sections[1][1])
        self.assertNotIn('Publisher',str(sections))

    def test_safe_unique_manifest_ids_and_local_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'manifest.json'
            record={'id':'sample','title':'Sample title','author':'Example writer',
                    'path':'book.html','source_url':'https://example.org/book','rights':'Test fixture'}
            path.write_text(json.dumps({'documents':[record]}),encoding='utf-8')
            self.assertEqual(len(list(documents(path))),1)
            for records in [[record,record],[{**record,'path':'../outside.html'}],[{**record,'id':'../../outside'}]]:
                path.write_text(json.dumps({'documents':records}),encoding='utf-8')
                with self.assertRaises(ValueError):list(documents(path))

    def test_epub_spine_order_is_respected(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'sample.epub'
            with ZipFile(path,'w') as archive:
                archive.writestr('META-INF/container.xml','<container><rootfile full-path="OPS/content.opf"/></container>')
                archive.writestr('OPS/content.opf','''<package xmlns="http://www.idpf.org/2007/opf"><manifest>
                  <item id="a" href="a.xhtml"/><item id="b" href="b.xhtml"/></manifest>
                  <spine><itemref idref="b"/><itemref idref="a"/></spine></package>''')
                archive.writestr('OPS/a.xhtml','<html><body><h2>Later</h2><p>Later text.</p></body></html>')
                archive.writestr('OPS/b.xhtml','<html><body><h2>Earlier</h2><p>Earlier text.</p></body></html>')
            self.assertEqual([section[0] for section in extract({'format':'epub'},path)],['Earlier','Later'])


if __name__=='__main__':unittest.main()
