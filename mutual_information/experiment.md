# LinearSVCへの数値特徴量追加の比較

## 目的
単語TF-IDFに手作りの数値特徴量を追加したときの、検証Balanced Accuracyの変化を比較する。
実装は [comparison.ipynb](comparison.ipynb)。既存のノートブックの実行は不要。

## 比較条件
| 条件名 | 単語TF-IDF | 追加する数値特徴量 |
|---|---|---|
| tfidf_only | 使用 | なし（比較基準） |
| tfidf_all_numeric | 使用 | 全29特徴量 |
| tfidf_mi_gt_0 | 使用 | 学習側でMI > 0の列 |
| tfidf_mi_gt_0_1 | 使用 | 学習側でMI > 0.1の列 |

閾値はMI > 1.0ではなく、合意したMI > 0.1を使用する。
選択列数は再計算結果によって決まる。該当列がない条件は追加列0としてTF-IDFのみで評価する。

## データと分割
- ローカルではリポジトリのdata/train.csv、Kaggleでは/kaggle/input/competitions/name-that-llm/train.csvを読む。
- 正解ラベルはmodel。prompt_id・id・行インデックスは説明変数に含めない。
- StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)の最初の分割だけを使用する。
- groupsはprompt_id。4条件すべてで同じ学習側・検証側を使う。5fold平均ではない。
- 今回は検証予測と評価まで。テスト予測・提出ファイルは作らない。

## 数値特徴量
text_features.ipynbと同じ抽出処理をノートブック内に収録した。
- 長さ8列：文字数、単語数、文数、平均単語長、文長の平均・標準偏差（文字数・単語数それぞれ）。
- 文体7列：読点数・読点率、句点率、コロン率、セミコロン率、括弧率、Em dash率。
- 構造6列：改行数・改行率、空行数、箇条書き数、Markdown見出し数・太字数。
- 追加8列：曲がったアポストロフィ、曲がった引用符、まっすぐな引用符の有無と率、ハイフン率、数字の有無。
- 改行コードのみ統一。出現率の分母は空白・改行込みの文字数。欠損文章は空文字として扱う。
- 単語は英字と内部アポストロフィを対象に抽出。文はピリオド・感嘆符・疑問符・改行で分割する。
- 平均・率の計算対象がない場合は0。文長の標準偏差はddof=0。

## MIと標準化
- mutual_info_classif(n_neighbors=3, random_state=42)で、学習側の29特徴量とラベルからMIを再計算する。
- 離散値11列：文数、読点数、改行数、空行数、箇条書き数、見出し数、太字数、追加した有無4列。
- 文字数・単語数は連続値として近似する。平均・標準偏差・率も連続値。ビニングは行わない。
- 選択した数値列だけをStandardScalerの既定設定で標準化する。学習側でfitし、検証側は同じ列にtransformのみ適用する。
- 有無の列も標準化する。数値行列をCSRにしてTF-IDFと横結合する。
- TF-IDFも学習側のみでfitする。追加重み付け・結合後の再正規化は行わない。
- 検証ラベルは評価のみに使用し、MI・列選択・標準化のfitには使用しない。

## TF-IDF・モデル設定
- TfidfVectorizer：analyzer="word"、ngram_range=(1, 2)、lowercase=False、max_features=100000、dtype=float32。その他は既定値。
- LinearSVC：C=1.0、class_weight="balanced"、dual="auto"、max_iter=5000、random_state=42。その他は既定値。
- 条件ごとに新しいモデルを学習する。

## 出力と結果の読み方
- mi_ranking：学習側のMIランキング。
- feature_sets：各条件の選択列。
- comparison_results：数値列数、総列数、検証Balanced Accuracy、TF-IDFのみとの差。
- valid_predictions：検証行の元インデックス、正解ラベル、4条件の予測ラベル。
- models・scalers：各条件の学習済みモデルと標準化器。

MIの高い列を選んでもTF-IDFへの追加効果があるとは限らない。同じ検証分割での探索結果として解釈し、繰り返しの比較で選んだ最良スコアを独立した最終評価とは扱わない。

## 実行状況
単語版と文字版の検証結果を以下に記録する。ノートブックを上から実行し、comparison_resultsで結果を確認する。

## 文字TF-IDF版の比較
実装は [comparison_char.ipynb](comparison_char.ipynb)。単語版のcomparison.ipynbは保持し、文字版も単独で上から実行できる。

| 条件名 | 基本特徴量 | 追加する数値特徴量 |
|---|---|---|
| tfidf_only | 文字TF-IDF | なし |
| tfidf_all_numeric | 文字TF-IDF | 全29特徴量 |
| tfidf_mi_gt_0 | 文字TF-IDF | 学習側でMI > 0の列 |
| tfidf_mi_gt_0_1 | 文字TF-IDF | 学習側でMI > 0.1の列 |

- TfidfVectorizer：analyzer="char"、ngram_range=(3, 5)、lowercase=False、max_features=100000、dtype=float32。その他は既定値。
- 語彙・IDFは学習側でfitし、検証側にはtransformのみ適用する。
- データ・分割・29数値特徴量の定義・MIの計算と選択・StandardScaler・LinearSVCの設定は単語版と同じ。
- 数値特徴量への追加重み付け、結合後の再正規化は行わない。
- comparison_resultsで4条件のBalanced Accuracyと文字TF-IDFのみとの差を確認する。
- 単語版との比較には、それぞれのノートブックで出力される結果を用いる。

### 単語TF-IDF版の検証結果

| 条件 | 追加した数値特徴量数 | 総特徴量数 | 検証Balanced Accuracy | 単語TF-IDFのみとの差 |
|---|---:|---:|---:|---:|
| 単語TF-IDFのみ | 0 | 100,000 | 0.255556 | — |
| ＋全29特徴量 | 29 | 100,029 | 0.331481 | +7.59ポイント |
| ＋MI > 0 | 22 | 100,022 | 0.318519 | +6.30ポイント |
| ＋MI > 0.1 | 6 | 100,006 | 0.311111 | +5.56ポイント |

今回の検証分割では、数値特徴量を追加した3条件すべてでスコアが改善し、全29特徴量を追加した条件が最も高かった。

### 文字TF-IDF版の検証結果

| 条件 | 追加した数値特徴量数 | 総特徴量数 | 検証Balanced Accuracy | 文字TF-IDFのみとの差 |
|---|---:|---:|---:|---:|
| 文字TF-IDFのみ | 0 | 100,000 | 0.331481 | — |
| ＋全29特徴量 | 29 | 100,029 | 0.368519 | +3.70ポイント |
| ＋MI > 0 | 22 | 100,022 | 0.364815 | +3.33ポイント |
| ＋MI > 0.1 | 6 | 100,006 | 0.335185 | +0.37ポイント |

今回の検証分割では、全29特徴量を追加した条件が最も高かった。
MI > 0に絞った場合、全29特徴量との差は0.37ポイントだった。
MI > 0.1の6列では、文字TF-IDFのみからの改善は0.37ポイントだった。
