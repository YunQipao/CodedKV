"""Assemble a pinned-source A100 runtime from already-built local components.

No downloads, system installs, weight copies, or changes to the upstream tree.
The optional POD import is the sole Python execution adaptation. Full MSA
serving correctness remains a separate gate from ordinary-engine smoke tests.
"""
import argparse,json,shutil,subprocess,sys,sysconfig
from pathlib import Path

def main(a):
    marker=a.runtime/'phase3d-adaptation.json'
    if a.runtime.exists() and not marker.exists():raise ValueError('refusing to overwrite an unowned runtime')
    if not a.environment.exists():subprocess.run([sys.executable,'-m','venv','--system-site-packages',str(a.environment)],check=True)
    a.runtime.mkdir(parents=True,exist_ok=True)
    marker.write_text(json.dumps(dict(source='eb1f068d5fd78fb68a861a751caa5d9dc3e71904',fa='699ab0c98e058f40ab46cc148c046bd8f356657e',
        status='Adapted ordinary-engine path; official FA2 component; no complete official-system claim',
        segment_int32=a.segment_int32,prefill_metadata_slice=a.prefill_metadata_slice,changes=['optional POD import guard','symlinks to existing compiled components','local development package metadata']),indent=2))
    site=next((a.environment/'lib').glob('python*/site-packages'))
    (site/'phase3d_runtime.pth').write_text(''.join('import site; site.addsitedir('+repr(str(p.resolve()))+')\n' for p in a.base_site)+str(a.runtime.resolve())+'\n')
    package=a.runtime/'vllm'
    if not package.exists():shutil.copytree(a.source/'vllm',package,ignore=shutil.ignore_patterns('__pycache__','*.so','*.pyc'))
    for name in ('_C.abi3.so','_moe_C.abi3.so','cumem_allocator.abi3.so'):
        link=package/name
        if name=='cumem_allocator.abi3.so' and not (a.build_cache/name).exists():continue
        if not link.exists():link.symlink_to((a.build_cache/name).resolve(strict=True))
    fa=package/'vllm_flash_attn'
    if not fa.exists():shutil.copytree(a.msa_source/'vllm_flash_attn',fa,ignore=shutil.ignore_patterns('__pycache__','*.so'))
    link=fa/'_vllm_fa2_C.abi3.so'
    if not link.exists():link.symlink_to((a.build_cache/'vllm-flash-attn/_vllm_fa2_C.abi3.so').resolve(strict=True))
    target=package/'attention/backends/flash_attn.py'
    original=(a.source/'vllm/attention/backends/flash_attn.py').read_text()
    adapted=original.replace('\nimport pod_attn\n','\nif use_pod_attn:\n    import pod_attn\n',1)
    if a.segment_int32:
        for field in ('query_lens_2','query_lens_3'):adapted=adapted.replace(field+', torch.long, device',field+', torch.int, device',1)
    if a.prefill_metadata_slice:
        for field in ('seq_lens_firstseg','seq_lens_firstseg_tensor','seq_lens_secondseg','seq_lens_secondseg_tensor','seq_used_k','seq_used_k_2'):
            adapted=adapted.replace(field+'=self.'+field+',',field+'=(None if self.'+field+' is None else self.'+field+'[:self.num_prefills]),',1)
    target.write_text(adapted)
    compile(target.read_text(),str(target),'exec')
    (package/'_version.py').write_text("__version__='0.9.0.dev0'\n__version_tuple__=(0,9,0,'dev0')\n")
    dist=site/'vllm-0.9.0.dev0.dist-info';dist.mkdir(exist_ok=True)
    (dist/'METADATA').write_text('Metadata-Version: 2.1\nName: vllm\nVersion: 0.9.0.dev0\nSummary: Local pinned AsymCache A100 adaptation\n')
    licenses=a.runtime/'licenses';licenses.mkdir(exist_ok=True)
    for name,folder in [('vllm',a.source),('flash-attention',a.msa_source)]:
        if (folder/'LICENSE').exists():shutil.copyfile(folder/'LICENSE',licenses/(name+'.txt'))
    python=str(a.environment/'bin/python')
    includes=subprocess.check_output([python,'-m','pybind11','--includes'],text=True).split()
    suffix=subprocess.check_output([python,'-c','import sysconfig;print(sysconfig.get_config_var("EXT_SUFFIX"))'],text=True).strip()
    subprocess.run(['c++','-O3','-Wall','-shared','-std=c++17','-fPIC',*includes,str(a.source/'csrc/c_set/c_set.cpp'),'-o',str(a.runtime/('c_set'+suffix))],check=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('source','msa-source','build-cache','environment','runtime'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--segment-int32',action='store_true');p.add_argument('--prefill-metadata-slice',action='store_true');p.add_argument('--base-site',type=Path,nargs='*',default=[]);main(p.parse_args())
