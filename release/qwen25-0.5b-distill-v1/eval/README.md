# 复测说明

`eval_cn_240.jsonl` 是自建的 240 题中文评测集（算术 72 / 抽取 48 / 长上下文 72 / 格式 48），
与蒸馏训练数据同分布但**不同实例**（训练 seed 424242，评测 seed 777）。

`ash
python -m bench.compression_eval \
  --model ./model --dataset eval/eval_cn_240.jsonl \
  --tag release-v1 --dump-tag release-v1
`

判分在 eval/judge.py，配对显著性在 ench/compare_distill.py（McNemar 精确检验）。
