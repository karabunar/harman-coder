export HF_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/.hf_cache"
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_XET=1
