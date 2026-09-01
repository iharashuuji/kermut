# Kermut GP でベイズ最適化（BO）を回す

Kermut の GP を代理モデルにして、少ない測定回数で fitness の高い変異体を探すループ。
評価は既存アッセイの実測値を「オラクル」として引くプール型 BO（in-silico での方策評価）。

## 実行

```bash
# 手元のデータだけで回る構成（coords のみ必要）
uv run python run_bo.py kernel=kermut_d_only

# フルの Kermut カーネル（ESM-2 埋め込み + ProteinMPNN 条件付き確率が必要）
uv run python run_bo.py kernel=kermut

# ランダム選択のベースラインと比較（3 シード）
uv run python run_bo.py kernel=kermut_d_only bo.acquisition=ei n_replicates=3
uv run python run_bo.py kernel=kermut_d_only bo.acquisition=random n_replicates=3
```

出力は `outputs/bo/<kernel>/<acquisition>/<DMS_id>.csv`（測定 1 件 1 行のトレース）と
`..._summary.csv`（ラウンドごとの best-so-far と regret）。

## 設定（`kermut/hydra_configs/bo.yaml`）

| キー | 意味 |
|---|---|
| `dataset` | 参照ファイル `data/DMS_substitutions.csv` の `DMS_id`、または `all` |
| `bo.n_init` / `bo.init_strategy` | 初期測定数と選び方（`random` / `singles` / `zero_shot`） |
| `bo.n_rounds` / `bo.batch_size` | ラウンド数と 1 ラウンドの測定数（総測定数 = `n_init + n_rounds * batch_size`） |
| `bo.acquisition` | `ei` / `pi` / `ucb` / `greedy` / `random` |
| `bo.xi` / `bo.beta` | EI・PI の探索オフセット / UCB の幅 |
| `bo.lambda_zero_shot` | $\alpha(x) = \mathrm{EI}(x) + \lambda_1 \Delta\mathrm{LogP}(x)$ の $\lambda_1$ |
| `bo.max_hamming_distance` | 探索空間を $\mathcal{X} = \{x : \mathrm{HD}(x, x_{wt}) \le k\}$ に制限 |
| `bo.use_observation_noise` | 獲得関数を観測ノイズ込みの予測分布で評価するか（既定は潜在 $f$） |
| `n_replicates` | `seed, seed+1, ...` で同じ設定を繰り返す |

## ループの中身（`kermut/bo/_loop.py`）

1. `bo.n_init` 個を初期測定（オラクル = アッセイ実測値）。
2. 各ラウンドで観測集合を標準化して GP を**毎回ゼロから再学習**（周辺尤度最大化、`optim.n_steps` ステップ）。
3. 未測定の全変異体に対し事後 $\mu, \sigma$ を予測（`bo.predict_chunk_size` 件ずつ）。
4. 獲得関数を計算し、ΔLogP ペナルティを加算して上位 `bo.batch_size` 件を選択。
5. 実測値を開示して観測に追加。best-so-far と regret（プール最大値との差）を記録。

## 注意点・既知の制約

- **ΔLogP の代わりに zero-shot スコアを使っている**。`kernel.use_zero_shot=true` のときに読まれる
  ESM-2 の zero-shot スコア（`data/zero_shot_fitness_predictions`）が $\Delta\mathrm{LogP}$ に相当する。
  スケールが標準化後の目的関数と揃わないので、既定では候補集合上で標準化してから
  $\lambda_1$ を掛ける（`bo.standardize_zero_shot=false` で生スケール）。
- **バッチ選択は貪欲**。1 ラウンド内で GP を再学習しないので、`batch_size` を大きくすると
  似た変異体が並びやすい。
- **野生型はプールから除外**される。Kermut の構造カーネルは変異が 1 つ以上ある前提のため。
- `kermut_d_only` は距離カーネルのみなので、同じ変異部位の組み合わせを区別できない
  （事後平均・分散が同値になる候補が多い）。ループの動作確認用であって、性能の評価用ではない。

## 必要なデータ

| 構成 | 必要なもの | 現状 |
|---|---|---|
| `kernel=kermut_d_only` | `data/substitutions_singles/<DMS_id>.csv`, `data/structures/coords/<DMS_id>.npy` | 揃っている |
| `kernel=kermut` | 上記 + `data/embeddings/substitutions_singles/ESM2/<DMS_id>.h5` + `data/conditional_probs/ProteinMPNN/<DMS_id>.npy` + zero-shot スコア | 未取得 |

フル構成に必要な前処理コマンドは README の "Data preprocessing" を参照
（ESM-2 650M の重みを `models/` に置く、ProteinMPNN を導入する、が前提）。
