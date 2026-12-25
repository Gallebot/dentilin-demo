"""Comprueba que los ejemplos publicados son coherentes: python -m unittest discover -s tests"""
import json
import struct
import unittest
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'


class ExamplesTest(unittest.TestCase):
    def test_every_radiograph_has_matching_results(self):
        index = json.loads((EXAMPLES / 'index.json').read_text(encoding='utf-8'))
        self.assertEqual([item['id'] for item in index], sorted(path.stem for path in EXAMPLES.glob('*.jpg')))
        for item in index:
            with self.subTest(item['id']):
                data = (EXAMPLES / f"{item['id']}.glb").read_bytes()
                self.assertEqual(struct.unpack_from('<4sII', data), (b'glTF', 2, len(data)))
                document = json.loads(data[20:20 + struct.unpack_from('<I', data, 12)[0]])
                self.assertIn('no apto para uso clínico', document['asset']['extras']['disclaimer'])
                names = {node['name'] for node in document['nodes']}
                self.assertIn('Mandíbula (referencia CBCT)', names)
                numbers = [tooth['fdi'] for tooth in item['teeth']]
                self.assertEqual(len(numbers), len(set(numbers)))
                self.assertEqual({name for name in names if name.startswith('Diente')},
                                 {f'Diente FDI {fdi}' for fdi in numbers})
                for tooth in item['teeth']:
                    self.assertGreaterEqual(len(tooth['outline']), 3)
                    self.assertTrue(all(0 <= x <= item['width'] and 0 <= y <= item['height']
                                        for x, y in tooth['outline']), tooth['fdi'])


if __name__ == '__main__':
    unittest.main()
