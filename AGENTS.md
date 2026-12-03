# 参加するコンペについて
今回のリポジトリで参加するコンペはkaggleの「Name That LLM」です。
# データについて
データは `data/` に置いている（`train.csv`、`test.csv`、`sample_submission.parquet`）。Kaggle 上では `/kaggle/input/competitions/name-that-llm` を読む。

train.csv
id (str): Unique anonymised identifier for the passage.
prompt_id (str): Anonymised identifier of the prompt the passage answers.
text (str): The generated text passage.
model (str): The ground-truth model name (one of the 18 candidate models)

modelの名前が正解ラベルになっています。

データの構造：
- 150 個のプロンプトそれぞれに 18 モデルが 1 回ずつ答えている（2,699 件。1 プロンプトだけ 17 モデル分で、`claude-fable-5` が 149 件）。各モデル約 150 件でクラスの偏りはない。
- 同じプロンプトの回答が学習側と検証側の両方に入るとスコアが甘くなるので、交差検証は `prompt_id` で分ける GroupKFold にする。
- 本文に改行はない。
# 評価指標について
\mathrm{Balanced\ Accuracy}
=
\frac{1}{K}
\sum_{k=1}^{K}
\frac{
\left| \{i : y_i = k \land \hat{y}_i = k\} \right|
}{
\left| \{i : y_i = k\} \right|
}
また、$K$はモデルの候補数を表します。
# 現在の実装状況
- まずはTF-IDF+ロジスティック回帰で、軽量な比較用のベースラインを作っています。[logistic_regression.ipynb]
- 特徴量の探索的分析を `feature_value/` で進めている。
  - [feature_value/features.ipynb]：長さ、句読点、接続詞・関係詞、文頭の語、書き出し・締め、モデル特有の単語、記号をモデル別に集計・可視化
  - [feature_value/findings.md]：ここまでで分かった手がかりのまとめ（まずこちらを読む）
  - 要点：系列（claude / gpt / gemini / glm / kimi / qwen）は句読点、とくに曲がった記号 `’` `“”` と em dash でほぼ分かれる。難しいのは同じ系列の中のモデルの区別。
