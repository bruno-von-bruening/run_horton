# conftest.py
import subprocess,os
from functools import partial


tests_dir=os.path.realpath( os.path.join( os.path.dirname(__file__), '../') )
assert os.path.basename(tests_dir).strip('/').endswith('tests'), f"{os.path.realpath('.')}"

test_stem=os.path.join(tests_dir, 'test_high-level_input')
assert os.path.isdir(test_stem), f"Could not recognize the expected root of the current tests requested by {__file__}"



def run_script(inp, env=None, cwd=None):
    return subprocess.run(
        inp, shell=True,
        capture_output=True,
        # text=True,
        #env=env,
        cwd=cwd,
    )
def check(the_script: callable, inp, *args, **kwargs):
    results=the_script(inp,*args,**kwargs)
    assert results.returncode==0, f"Process failed\n  STOUD={results.stdout}\n  STDERR={results.stderr.decode()}"

envo='run_horton'
run=partial(run_script,env=envo)
check_runner=partial(check, run)

def test_envo():
    check(run, f"conda run -n {envo} python -c \"import qcp_run_horton\"")

def test_simple_run():
    """ Fixed defaults etc"""
    loc=os.path.join(test_stem, "quick_run")
    if not os.path.exists(loc): os.mkdir(loc)
    wfn_file=os.path.join(tests_dir,'example_files/produce_example_files/SP_PBE0_aug-cc-pvtz_h2o_nist.fchk')
    assert os.path.isdir(loc), f"Not a directory: {loc}"
    assert os.path.isfile(wfn_file), f"Missing wavefunction: {wfn_file}"
    check(run, f"conda run -n {envo} run_horton_wpart.py --example --wfn {wfn_file}", cwd=loc)
    cmd="run_horton_wpart.py horton_wpart_controller.yml --exc"
    check(run, f"conda run -n {envo} {cmd}", cwd=loc)
