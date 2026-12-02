# 参加するコンペについて
今回のリポジトリで参加するコンペはkaggleの「Name That LLM」です。
# データについて
train.csv
id (str): Unique anonymised identifier for the passage.
prompt_id (str): Anonymised identifier of the prompt the passage answers.
text (str): The generated text passage.
model (str): The ground-truth model name (one of the 18 candidate models)

modelの名前が正解ラベルになっています。
# 評価指標について
mathrm{Balanced\ Accuracy}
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
まずはTF-IDF+ロジスティック回帰で、軽量な比較用のベースラインを作っています。[logistic_regression.ipynb]
