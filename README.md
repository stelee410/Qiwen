# 栖问 Qiwen

单用户、本地运行的持续学习实验。研究有限内存下的 MoE 分页、专家预测、可塑记忆与知识迁移。

- [v0.33 调度收益学习与 4,096 token 长测](outputs/Qiwen-lab/v033/README.md)
- [v0.32 推理实验与测试](outputs/Qiwen-lab/v032/README.md)
- [研究记录](outputs/Qiwen-lab/README.md)
- [本地工作台](outputs/Qiwen/README.md)

## 环境

实验在 Apple Silicon 和 macOS 上进行，使用 Xcode 命令行工具、MLX 和本地千问模型。脚本默认从 work/follow/.venv 和 work/phase6 读取本机环境、模型和专家文件。参见 [phase6](outputs/Qiwen-lab/phase6/README.md) 和 [v0.30](outputs/Qiwen-lab/v030bench/README.md)。首次运行可在 outputs/Qiwen-lab/v033 下执行 bash run.sh test，自动编译所需原生库并运行测试。仓库包含研究代码、部分实测记录与参考答案，历史实验依赖的完整运行快照、个人记忆、模型、编译库及虚拟环境未纳入版本控制。原始二进制哈希复核需要本地归档。

## License

本项目原创部分采用 [MITNC-1.0](LICENSE)（LicenseRef-MITNC-1.0）。第三方模型、依赖、数据及其原有声明遵循各自的许可。ARC-Challenge 数据来源见[基准说明](outputs/Qiwen-lab/v030bench/README.md)。
