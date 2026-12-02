|Model|BLEU EN DE EN FR - -|Col3|TrainingCost(FLOPs) EN DE EN FR - -|
|---|---|---|---|
|ByteNet [15]|23.75|||
|Deep-Att + PosUnk [32] GNMT + RL [31] ConvS2S [8] MoE[26]|24.6 25.16 26.03|39.2 39.92 40.46 40.56|1.0 · 1020 2.3 · 1019 1.4 · 1020 9.6 · 1018 1.5 · 1020 2.0 · 1019 1.2 · 1020|
|Deep-Att + PosUnk Ensemble [32] GNMT + RL Ensemble [31] ConvS2S Ensemble[8]|26.30 26.36|40.4 41.16 41.29|8.0 · 1020 1.8 · 1020 1.1 · 1021 7.7 · 1019 1.2 · 1021|
|Transformer (base model) Transformer (big)|27.3 28.4|38.1 41.0|3.3 · 1018 2.3 · 1019|