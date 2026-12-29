#_init and _fini should be local
VERS_1.0 {
  global:
    GetProvider;
    CreateEpFactories;
    ReleaseEpFactory;
    # Entry points of the CUDA contrib ops that GenAI resolves at run time (absent without contrib ops).
    OrtCudaMoEPacked*;
    OrtCudaMatMulPacked*;
    OrtCudaDecodeActiveRowsRunConfigKey;
    OrtCudaMoeEnsureFreeVram;
    OrtCudaMoeRestoreVram;
    OrtCudaMoeSetDeviceElasticReclaimBytes;
    OrtCudaMoeTrySetDeviceElasticReclaimBytes;
    _binary_*;

  # Hide everything else.
  local:
    *;
};
