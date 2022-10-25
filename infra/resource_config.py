project_name = "dou-ai"
exp_name = "exp"
docker_image = "registry.inspir.ai:5000/game/dou-ai:20221019104011"
webhook_url = "https://open.feishu.cn/open-apis/bot/v2/hook/fc6c0364-bb46-4549-b6fe-23c6d1a7623b"

cpu_replicas = 1
cpu_user_tag = "dou"
cpu_cpu_limit = 90000
cpu_cpu_reserved = 90000
cpu_mem_limit = 200000
cpu_mem_reserved = 200000
cpu_gpu_limit = 0
cpu_gpu_reserved = 0

gpu_replicas = 1
gpu_user_tag = "dou"
gpu_cpu_limit = 68000
gpu_cpu_reserved = 68000
gpu_mem_limit = 200000
gpu_mem_reserved = 200000
gpu_gpu_limit = 4
gpu_gpu_reserved = 4
