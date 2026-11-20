import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from sources import stream_segments, boundary_check, thermodynamics

def frame(t,x=1):return SimpleNamespace(time=t,x=np.full((5,3),x,dtype=float),box=np.eye(3)*4)

class FakeXTC:
    data={}
    def __init__(self,path,*args):self.frames=self.data[path]
    def __enter__(self):return iter(self.frames)
    def __exit__(self,*args):pass

class RestartChecks(unittest.TestCase):
    def stream(self,segments):
        FakeXTC.data=segments
        source=SimpleNamespace(xtcs=list(segments),last_stream={})
        with patch('MDAnalysis.lib.formats.libmdaxdr.XTCFile',FakeXTC):
            values=[f.time for f in stream_segments(source)]
        return values,source
    def test_identical_boundary_counted_once(self):
        values,src=self.stream({'a':[frame(0),frame(.5),frame(1)],'b':[frame(1),frame(1.5),frame(2)]})
        self.assertEqual(values,[0,.5,1,1.5,2]);self.assertEqual(len(src.last_stream['duplicates']),1)
    def test_missing_frame_rejected(self):
        with self.assertRaises(AssertionError):self.stream({'a':[frame(0),frame(1)]})
    def test_overlapping_interval_rejected(self):
        with self.assertRaises(AssertionError):self.stream({'a':[frame(0),frame(.5),frame(1)],'b':[frame(.5),frame(1)]})
    def test_nonidentical_boundary_rejected(self):
        with self.assertRaises(AssertionError):self.stream({'a':[frame(0),frame(.5)],'b':[frame(.5,2),frame(1)]})
    def test_periodic_boundary_equivalence(self):
        self.assertEqual(boundary_check(frame(0,1),frame(0,5)),0)
    def test_energy_boundary_preserved_and_difference_audited(self):
        fields=['Time','Temperature','Potential','Pressure']
        blocks={'a':dict(zip(fields,[[0,10],[350,351],[100,110],[3,4]])),
                'b':dict(zip(fields,[[10,20],[351,352],[109,120],[5,6]]))}
        source=SimpleNamespace(edrs=['a','b'])
        with patch('pyedr.edr_to_dict',side_effect=lambda p:blocks[p]):
            arr=thermodynamics(source,20)
        np.testing.assert_array_equal(arr[:,0],[0,10,20])
        self.assertEqual(arr[1,2],110)
        self.assertEqual(source.energy_join_diagnostics[0]['restart_minus_original'],[0,-1,1])

if __name__=='__main__':unittest.main(verbosity=2)
