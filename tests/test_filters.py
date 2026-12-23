import sys,unittest,io,contextlib
from unittest.mock import patch,MagicMock
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import query
with patch.object(query, "get_client"):
 import mcp_server
from chromadb.api.types import validate_where
class FilterTests(unittest.TestCase):
 def test_shapes(self):
  for w in [None,{}, {'project':'project-d'}, {'project':'project-d','era':'purdue'}, {'project':{'$in':['project-d','project-a']},'era':'purdue'}, {'$or':[{'era':'purdue'},{'era':'phd'}]}]:
   out=query.normalize_where(w)
   if out:validate_where(out)
   if w and len(w)==1:self.assertEqual(out,w)
 def test_search(self):
  col=MagicMock();col.query.return_value={'ids':[[]]}
  with patch.object(query,'get_client') as c:
   c.return_value.get_collection.return_value=col
   query.search('active-research','q',where={'project':'project-d','era':'purdue'})
   self.assertEqual(col.query.call_args.kwargs['where'],{'$and':[{'project':'project-d'},{'era':'purdue'}]})
 def test_cli(self):
  with patch.object(sys,'argv',['query.py','search','active-research','q','--project','project-d','--era','purdue']),patch.object(query,'search',return_value=[]) as s:
   query.main();validate_where(query.normalize_where(s.call_args.kwargs['where']))
 def test_delete(self):
  with patch.object(query,'get_client') as c,contextlib.redirect_stdout(io.StringIO()):
   query.delete_documents('active-research',{'project':'project-d','source':'test'})
   validate_where(c.return_value.get_collection.return_value.delete.call_args.kwargs['where'])
 def test_mcp_remove(self):
  with patch.object(mcp_server,'client') as c:
   mcp_server.remove_documents('active-research',project='project-d',filename='TODO.md')
   validate_where(c.get_collection.return_value.delete.call_args.kwargs['where'])
if __name__ == "__main__":
 unittest.main()
