# 上游来源

- Intel ISA-L v2.31.1，commit c387163fcbca62701d646149564c550c78a4f985，BSD-3-Clause。调用 ec_init_tables、ec_encode_data、gf_gen_cauchy1_matrix 和 gf_invert_matrix。 [上游许可](https://github.com/intel/isa-l/blob/v2.31.1/LICENSE)
- Mooncake Transfer Engine v0.3.14，commit e1ea5d31bb5e46ff2df9f90e7c2fbaf52fcdee8c。使用 mooncake.store 的 MooncakeDistributedStore 和 wheel 内官方 master。TCP 软件由上游分发。 [上游 Apache 2.0 许可](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/LICENSE-APACHE)
- Holemiss 20d65ec712faee98f6755bc840605ad285c73085，三份作者补丁已验证可应用，参考补丁和模型服务依赖均从上游取得。 [仓库与许可](https://github.com/valvarl/vllm/tree/20d65ec712faee98f6755bc840605ad285c73085)
