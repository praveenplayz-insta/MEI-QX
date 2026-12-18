import unittest
from unittest.mock import patch
from meiqx.memory import require_memory
class Tests(unittest.TestCase):
 @patch("meiqx.memory.available_memory_mb",return_value=1200)
 def test_ok(self,_): self.assertEqual(require_memory(900),1200)
 @patch("meiqx.memory.available_memory_mb",return_value=400)
 def test_low(self,_):
  with self.assertRaises(MemoryError): require_memory(900)
if __name__=="__main__": unittest.main()
