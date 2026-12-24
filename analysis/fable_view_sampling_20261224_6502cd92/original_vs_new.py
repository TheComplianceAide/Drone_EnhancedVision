"""usage: ROOT TESTS OUT.pkl [MOTIONS.pkl]  runs the Sampling test's engine scene on ROOT's modules"""
import functools, pickle, sys
sys.path[:0]=[sys.argv[1]]; import fable_view_gpu as G
if not hasattr(G,'native_bicubic'): G.native_bicubic=functools.lru_cache(lambda d: True)   # original code has no switch
import importlib.util; sp=importlib.util.spec_from_file_location('t',sys.argv[2]+'/tests/test_fable_view.py'); T=importlib.util.module_from_spec(sp); sp.loader.exec_module(T)
assert G.__file__.startswith(sys.argv[1]), G.__file__
m=pickle.load(open(sys.argv[4],'rb'))[3] if len(sys.argv)>4 else None
pickle.dump(T.Sampling().run_engine(m),open(sys.argv[3],'wb'))
