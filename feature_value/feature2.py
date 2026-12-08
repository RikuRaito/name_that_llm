# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: hydrogen
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 特徴量の検討 その 2
# `features.ipynb` の続き。ここまでの手がかりは `findings.md` にまとめてある。
# 最初の数セルは `features.ipynb` と同じ準備（データ読み込み、系列の並び順、グラフの関数）

# %%
from pathlib import Path
import pandas as pd

KAGGLE_DIR = Path("/kaggle/input/competitions/name-that-llm")
# ローカルではリポジトリ直下の data を使う（このノートブックは feature_value/ にある）
DATA_DIR = KAGGLE_DIR if KAGGLE_DIR.exists() else Path("../data")

train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
print(train.shape, test.shape)
train.head()

# %%
FAMILY_ORDER = ["claude", "gpt", "gemini", "glm", "kimi", "qwen"]

def family_of(model: str) -> str:
    return next(f for f in FAMILY_ORDER if model.startswith(f))

train["family"] = train["model"].map(family_of)
# 系列の順 → 系列内はモデル名順
MODEL_ORDER = sorted(train["model"].unique(), key=lambda m: (FAMILY_ORDER.index(family_of(m)), m))

by_model = {m: train[train["model"] == m].reset_index(drop=True) for m in MODEL_ORDER}
pd.DataFrame({"family": [family_of(m) for m in MODEL_ORDER], "n": [len(by_model[m]) for m in MODEL_ORDER]}, index=MODEL_ORDER)

# %%
import re

feat = train.copy()
feat["n_chars"] = feat["text"].str.len()
feat["n_words"] = feat["text"].str.split().str.len()

# %%
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Patch

# 日本語ラベル用: 入っている日本語フォントを 1 つ選ぶ（無ければ既定のまま）
_installed = {f.name for f in font_manager.fontManager.ttflist}
JP_FONT = next((f for f in ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "Hiragino Kaku Gothic Pro",
                            "Noto Sans CJK JP", "IPAexGothic"] if f in _installed), None)
if JP_FONT is None:
    # Kaggle などの日本語フォントが無い環境では Noto Sans CJK JP をダウンロードして使う（インターネット接続が必要）
    import urllib.request
    font_path = Path("/tmp/NotoSansCJKjp-Regular.otf")
    try:
        if not font_path.exists():
            urllib.request.urlretrieve(
                "https://github.com/notofonts/noto-cjk/raw/main/Sans/OTF/Japanese/NotoSansCJKjp-Regular.otf", font_path)
        font_manager.fontManager.addfont(str(font_path))
        JP_FONT = font_manager.FontProperties(fname=str(font_path)).get_name()
    except Exception as e:
        print("日本語フォントを用意できなかったので、グラフの日本語は文字化けする:", e)
if JP_FONT:
    plt.rcParams["font.family"] = JP_FONT
print("font:", JP_FONT)

INK = "#343A40"
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#ADB5BD", "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK,
    "axes.grid": True, "grid.color": "#E9ECEF", "grid.linewidth": 0.8,
    "axes.axisbelow": True,
})

FAMILY_COLOR = dict(zip(FAMILY_ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]))
family_legend = [Patch(facecolor=FAMILY_COLOR[f] + "40", edgecolor=FAMILY_COLOR[f], label=f) for f in FAMILY_ORDER]

def family_separators(ax, horizontal=True, offset=0.5):
    """系列の境目に細い線を引く（箱ひげ図は位置が 1 始まりなので +0.5、ヒートマップは 0 始まりなので -0.5）"""
    fams = [family_of(m) for m in MODEL_ORDER]
    for i in range(1, len(fams)):
        if fams[i] != fams[i - 1]:
            (ax.axhline if horizontal else ax.axvline)(i + offset, color="#ADB5BD", linewidth=0.8)

def box_by_model(col: str, label: str, data=None):
    data = feat if data is None else data
    fig, ax = plt.subplots(figsize=(8, 7))
    for i, m in enumerate(MODEL_ORDER, start=1):
        c = FAMILY_COLOR[family_of(m)]
        ax.boxplot([data.loc[data["model"] == m, col]], positions=[i], orientation="horizontal",
                   widths=0.6, patch_artist=True,
                   boxprops=dict(facecolor=c + "40", edgecolor=c, linewidth=1.2),
                   medianprops=dict(color=c, linewidth=2),
                   whiskerprops=dict(color=c), capprops=dict(color=c),
                   flierprops=dict(marker="o", markersize=3, markerfacecolor=c, markeredgecolor="none", alpha=0.6))
    ax.set_yticks(range(1, len(MODEL_ORDER) + 1), MODEL_ORDER)
    ax.set_ylim(len(MODEL_ORDER) + 0.5, 0.5)   # 上から claude → gpt → …
    family_separators(ax)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(label)
    ax.set_title(f"モデル別の{label}", loc="left", color=INK)
    ax.legend(handles=family_legend, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, title="系列")
    plt.tight_layout(); plt.show()

def hist_grid(col: str, label: str, bins: int = 30):
    edges = np.linspace(feat[col].min(), feat[col].max(), bins + 1)
    fig, axes = plt.subplots(6, 3, figsize=(10, 12), sharex=True, sharey=True)
    for ax, m in zip(axes.flat, MODEL_ORDER):
        c = FAMILY_COLOR[family_of(m)]
        x = feat.loc[feat["model"] == m, col]
        ax.hist(x, bins=edges, color=c, edgecolor="white", linewidth=0.5)
        ax.axvline(x.median(), color=INK, linewidth=1, linestyle="--")
        ax.set_title(m, fontsize=9, loc="left", color=INK)
    fig.supxlabel(label); fig.supylabel("件数")
    fig.suptitle(f"モデル別の{label}の分布（破線 = 中央値、色 = 系列）", x=0.02, ha="left", color=INK)
    plt.tight_layout(); plt.show()


# %%
from matplotlib.colors import LinearSegmentedColormap

DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#257de0", "#efefef", "#ec4647"])

def heatmap_by_model(table: pd.DataFrame, title: str, cbar_label="全モデル平均からのずれ（標準偏差）", fmt="{:.1f}"):
    z = (table - table.mean()) / table.std(ddof=0).replace(0, 1)
    cols = list(table.columns)
    fig, ax = plt.subplots(figsize=(max(7, 0.85 * len(cols) + 4), 8))
    im = ax.imshow(z.values, cmap=DIVERGING, vmin=-2.5, vmax=2.5, aspect="auto")
    ax.set_xticks(range(len(cols)), cols, rotation=40, ha="right")
    ax.set_yticks(range(len(MODEL_ORDER)), MODEL_ORDER)
    ax.tick_params(axis="y", pad=22)
    for i, m in enumerate(MODEL_ORDER):
        ax.add_patch(plt.Rectangle((-0.85, i - 0.35), 0.25, 0.7, color=FAMILY_COLOR[family_of(m)], clip_on=False))
        for j in range(len(cols)):
            ax.text(j, i, fmt.format(table.iat[i, j]), ha="center", va="center", fontsize=8, color=INK)
    ax.set_xlim(-0.5, len(cols) - 0.5)
    ax.grid(False)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(MODEL_ORDER)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    family_separators(ax, offset=-0.5)
    cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cb.set_label(cbar_label)
    ax.set_title(title, loc="left", color=INK)
    ax.legend(handles=family_legend, loc="upper left", bbox_to_anchor=(1.18, 1), frameon=False, title="系列")
    plt.tight_layout(); plt.show()


# %% [markdown]
# ## 手作り特徴量で系列（family）を当てられるか
# `features.ipynb` で見た特徴量だけを使い、ロジスティック回帰で 6 系列（claude / gpt / gemini / glm / kimi / qwen）を当てる。
#
# - 検証は `prompt_id` で分ける 5 分割の GroupKFold（同じお題の回答が学習と検証の両方に入らないようにする）
# - 評価は balanced accuracy（コンペと同じ指標。系列ごとの件数の偏り（claude 5 モデル分 vs kimi 1 モデル分）も打ち消せる）
# - 単語や文字の n-gram は使わない。あくまで「ここまで見た手作り特徴量でどこまで行けるか」を確かめる

# %% [markdown]
# ### 特徴量を作る
# - 長さ：文字数・単語数・文の数・平均単語長・1 文あたりの単語数
# - 句読点：1,000 文字あたりの回数（まっすぐな記号と曲がった記号は分ける）
# - 接続詞・関係詞：1,000 語あたりの回数
# - 文頭の語：その語で始まる文の割合
# - 数字・数式記号を含むか（0/1）

# %%
PUNCT = {"p_comma": ",", "p_period": ".", "p_emdash": "—", "p_colon": ":", "p_semicolon": ";",
         "p_hyphen": "-", "p_apos": "'", "p_apos_curly": "’", "p_quote": '"', "p_quote_curly": "“”",
         "p_question": "?", "p_paren": "(", "p_endash": "–"}
CONJ = ["and", "but", "or", "yet", "so", "because", "although", "though", "while", "whereas",
        "however", "therefore", "thus", "instead", "rather", "unless", "until", "if"]
REL = ["which", "that", "who", "whom", "whose", "where", "when"]
STARTERS = ["and", "but", "yet", "so", "or", "however", "instead", "still", "because", "while", "if", "when"]

def handcrafted(text: str) -> dict:
    f = {}
    n_chars = len(text)
    words = re.findall(r"[\w']+", text.lower().replace("’", "'"))
    n_words = max(len(words), 1)
    sents = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
    n_sents = max(len(sents), 1)

    f["n_chars"] = n_chars
    f["n_words"] = len(words)
    f["n_sentences"] = len(sents)
    f["avg_word_len"] = sum(len(w) for w in words) / n_words
    f["avg_sentence_words"] = len(words) / n_sents

    for name, chars in PUNCT.items():
        f[name] = sum(text.count(ch) for ch in chars) / n_chars * 1000

    cnt = Counter(words)
    for w in CONJ + REL:
        f[f"w_{w}"] = cnt.get(w, 0) / n_words * 1000

    firsts = [re.sub(r"[^a-z]", "", s.split()[0].lower()) for s in sents if s.split()]
    for w in STARTERS:
        f[f"start_{w}"] = firsts.count(w) / n_sents * 100

    f["has_digit"] = int(bool(re.search(r"\d", text)))
    f["has_math"] = int(bool(re.search(r"[\\^{}=]|\$", text)))
    return f

from collections import Counter

X = pd.DataFrame([handcrafted(t) for t in train["text"]])
y_family = train["family"]
y_model = train["model"]
groups = train["prompt_id"]
print(X.shape)
X.head()

# %% [markdown]
# ### 交差検証で予測する
# 標準化 → ロジスティック回帰。各分割で学習に使っていないお題の文章を予測し、全件分の予測を集める

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

cv = GroupKFold(n_splits=5)
clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced"))

pred_family = cross_val_predict(clf, X, y_family, cv=cv, groups=groups)
print(f"系列（6 クラス）の balanced accuracy: {balanced_accuracy_score(y_family, pred_family):.3f}")
print(f"（でたらめに当てた場合: {1 / 6:.3f}）\n")
print(classification_report(y_family, pred_family, labels=FAMILY_ORDER, digits=3))


# %% [markdown]
# ### 混同行列（系列）
# 行 = 正解の系列、列 = 予測した系列。各行を 100% にした割合。対角線が濃いほどよく当たっている

# %%
def plot_confusion(y_true, y_pred, labels, title, figsize=(6.5, 5.5), fontsize=10):
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true") * 100
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm, cmap=LinearSegmentedColormap.from_list("seq", ["#ffffff", "#257de0"]), vmin=0, vmax=100)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j] >= 0.5:
                ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=fontsize,
                        color="white" if cm[i, j] > 55 else INK)
    ax.grid(False)
    ax.set_xlabel("予測"); ax.set_ylabel("正解")
    ax.set_title(title, loc="left", color=INK)
    fig.colorbar(im, ax=ax, shrink=0.7, label="正解のうちの割合（%）")
    plt.tight_layout(); plt.show()

plot_confusion(y_family, pred_family, FAMILY_ORDER, "系列の混同行列（手作り特徴量＋ロジスティック回帰）")

# %% [markdown]
# ### なぜ思ったほど当たらないか
# 平均で見ると系列ごとの差ははっきりしていたが、1 つの文章で見ると、手がかりの記号を 1 回も使わない文章が多い。
# 系列ごとに、目印になる記号を 1 回以上使った文章の割合（%）

# %%
marks = pd.DataFrame({
    "曲がった記号 ’“”": train["text"].str.contains("[’“”]"),
    "em dash —": train["text"].str.contains("—"),
    "まっすぐな記号 '\"": train["text"].str.contains("[\"']"),
    "数字": train["text"].str.contains(r"\d"),
})
(marks.groupby(train["family"]).mean().loc[FAMILY_ORDER] * 100).round(0)

# %% [markdown]
# ### どの特徴量が効いているか
# すべてのデータで学習し直し、系列ごとに係数が大きい（その系列らしさを押し上げる）特徴量の上位を並べる。標準化してあるので係数の大きさを比べられる

# %%
clf.fit(X, y_family)
lr = clf[-1]
coef = pd.DataFrame(lr.coef_, index=lr.classes_, columns=X.columns).loc[FAMILY_ORDER]
# 表示用の名前：句読点は記号そのもの、単語はその単語にする
LABEL = {f"p_{k}": v for k, v in {
    "comma": ",", "period": ".", "emdash": "—", "colon": ":", "semicolon": ";", "hyphen": "-",
    "apos": "'", "apos_curly": "’", "quote": '"', "quote_curly": "“”", "question": "?", "paren": "()", "endash": "–"}.items()}
LABEL |= {"n_chars": "文字数", "n_words": "単語数", "n_sentences": "文の数",
          "avg_word_len": "平均単語長", "avg_sentence_words": "1 文の単語数",
          "has_digit": "数字あり", "has_math": "数式記号あり"}
LABEL |= {c: c[2:] for c in X.columns if c.startswith("w_")}                        # w_but → but
LABEL |= {c: "文頭 " + c[6:].capitalize() for c in X.columns if c.startswith("start_")}  # start_and → 文頭 And

pd.DataFrame({f: [f"{LABEL.get(c, c)}（{v:+.2f}）" for c, v in coef.loc[f].sort_values(ascending=False).head(6).items()]
              for f in FAMILY_ORDER}, index=[f"{i}位" for i in range(1, 7)]).T

# %% [markdown]
# #### 読むときの注意
# - 係数はほかの系列との比べ合いで意味を持つ。2 つの系列のどちらかで迷うときに効くのは、2 つの係数の差
# - 上の表は上位（プラス）だけ。「その記号を使わない」ことを表すマイナスの係数の方が大きいことがある
# - 文字数・単語数・文の数は互いの相関が強く（0.85〜0.98）、係数が打ち消し合うように分かれるので、1 つずつは読めない
# - 係数が大きくても、その記号を使う文章が少なければ、正解への効き目は小さい（上の「目印の記号を使った文章の割合」と合わせて見る）

# %% [markdown]
# ### 長さの特徴量を絞って学習し直す
# 長さは「文字数」と「1 文の単語数」だけを残す（単語数・文の数・平均単語長を外す）。
# 係数を読みやすくするのが目的なので、外しても当たり具合がほとんど変わらないことを先に確かめる

# %%
LENGTH_DROP = ["n_words", "n_sentences", "avg_word_len"]
X_read = X.drop(columns=LENGTH_DROP)

print("長さの特徴量どうしの相関")
display(X[["n_chars", "n_words", "n_sentences", "avg_sentence_words"]].corr().round(2))

pred_read = cross_val_predict(clf, X_read, y_family, cv=cv, groups=groups)
print(f"系列の balanced accuracy: すべての特徴量 {balanced_accuracy_score(y_family, pred_family):.3f}"
      f" → 長さを絞る {balanced_accuracy_score(y_family, pred_read):.3f}")

clf.fit(X_read, y_family)
coef_read = pd.DataFrame(clf[-1].coef_, index=clf[-1].classes_, columns=X_read.columns).loc[FAMILY_ORDER]


# %% [markdown]
# ### 系列ごとの係数：上位と下位
# 左の 5 列 = その系列らしさを押し上げる特徴量、右の 5 列 = 押し下げる特徴量（「使わない」ことが手がかりになっているもの）

# %%
def top_bottom(coef_row: pd.Series, k: int = 5) -> list[str]:
    s = coef_row.sort_values(ascending=False)
    fmt = lambda items: [f"{LABEL.get(c, c)}（{v:+.2f}）" for c, v in items]
    return fmt(s.head(k).items()) + fmt(s.tail(k)[::-1].items())

pd.DataFrame({f: top_bottom(coef_read.loc[f]) for f in FAMILY_ORDER},
             index=[f"上位 {i}" for i in range(1, 6)] + [f"下位 {i}" for i in range(1, 6)]).T

# %% [markdown]
# ### 取り違えやすい系列の組：係数の差
# 小さい系列（glm・kimi・qwen）が、交差検証でいちばん多く取り違えられた相手の系列を混同行列から選ぶ。
# 「その系列の係数 − 相手の系列の係数」を並べる。プラスならその系列寄り、マイナスなら相手寄りに押す特徴量。
# この差が大きい特徴量ほど、2 つを分けるのに効いている

# %%
cm_family = pd.DataFrame(confusion_matrix(y_family, pred_read, labels=FAMILY_ORDER),
                         index=FAMILY_ORDER, columns=FAMILY_ORDER)
pairs = []
for f in ["glm", "kimi", "qwen"]:
    others = cm_family.loc[f].drop(f)
    rival = others.idxmax()
    pairs.append((f, rival))
    print(f"{f}: {cm_family.loc[f].sum()} 件のうち {f} と予測 {cm_family.at[f, f]} 件、"
          f"いちばん多い取り違え先は {rival}（{others.max()} 件）")

def pair_diff(a: str, b: str, k: int = 6):
    d = (coef_read.loc[a] - coef_read.loc[b]).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    show = pd.concat([d.head(k), d.tail(k)])
    colors = [FAMILY_COLOR[a] if v > 0 else FAMILY_COLOR[b] for v in show]
    ax.barh([LABEL.get(c, c) for c in show.index], show.values, color=colors)
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"係数の差（{a} − {b}）　+ なら {a} 寄り、− なら {b} 寄り")
    ax.set_title(f"{a} と {b} を分ける特徴量（差の大きい順に上下 {k} 個）", loc="left", color=INK)
    plt.tight_layout(); plt.show()

for a, b in pairs:
    pair_diff(a, b)

# %% [markdown]
# ## 取り違えやすい組を分ける手がかりを探す
# 対象の組: glm と claude、kimi と gpt、qwen と gpt、qwen と kimi。
# 次の 3 種類について、片方の系列にだけ多く出るものを探す
# - 単語と 2 語の並び
# - 文字の 2〜4 文字の並び（記号の書き方も拾える）
# - 文の作り（em dash の書き方、列挙、文の長さなど）
#
# `findings.md` の教訓に合わせて、出現回数ではなく「それを含む文章の割合」で比べる。
# 差の大きさは、対数オッズ比をその標準誤差で割った値（z）で並べる。件数が少なくて差が偶然かもしれないものは z が小さくなる

# %%
from sklearn.feature_extraction.text import CountVectorizer

PAIRS = [("glm", "claude"), ("kimi", "gpt"), ("qwen", "gpt"), ("qwen", "kimi")]

def doc_freq_contrast(vec, a: str, b: str, k: int = 12, min_docs: int = 8) -> pd.DataFrame:
    """系列 a と b で「その語を含む文章の割合」を比べ、a 寄り・b 寄りの上位 k 個を返す"""
    D = (vec.fit_transform(train["text"]) > 0).astype(int)
    vocab = np.array(vec.get_feature_names_out())
    ma, mb = (train["family"] == a).values, (train["family"] == b).values
    ca, cb = np.asarray(D[ma].sum(0)).ravel(), np.asarray(D[mb].sum(0)).ravel()
    na, nb = ma.sum(), mb.sum()
    pa, pb = (ca + 0.5) / (na + 1), (cb + 0.5) / (nb + 1)
    log_odds = np.log(pa / (1 - pa)) - np.log(pb / (1 - pb))
    se = np.sqrt(1 / (ca + 0.5) + 1 / (na - ca + 0.5) + 1 / (cb + 0.5) + 1 / (nb - cb + 0.5))
    z = np.where(ca + cb >= min_docs, log_odds / se, 0)   # 合わせて min_docs 件未満の語は外す
    order = np.argsort(z)
    fmt = lambda i: f"{vocab[i]!r}  {ca[i] / na:.0%} / {cb[i] / nb:.0%}"
    return pd.DataFrame({f"{a} 寄り（{a} / {b}）": [fmt(i) for i in order[::-1][:k]],
                         f"{b} 寄り（{a} / {b}）": [fmt(i) for i in order[:k]]},
                        index=range(1, k + 1))

word_vec = CountVectorizer(token_pattern=r"[A-Za-z’']+", ngram_range=(1, 2), lowercase=True, min_df=5)
char_vec = CountVectorizer(analyzer="char", ngram_range=(2, 4), lowercase=False, min_df=5)


# %% [markdown]
# ### 文の作りの特徴量
# 組ごとの比べ合いに使う候補。ここで見るだけで、まだ `handcrafted()` には入れていない
# - em dash の書き方: 前後に空白を入れる `word — word` か、詰める `word—word` か
# - 1 回でも出るか（0/1）: セミコロン、括弧、会話（引用符が 2 個以上）、文末が ? か
# - 文の長さ: ばらつき（変動係数）、5 語以下の文・35 語以上の文の割合
# - 言い回し: 「not X but Y」、「isn't … it's」、3 つ並べる列挙（A, B, and C）
# - 語の使い方: 短縮形・I・we/us/our・you/your（1,000 語あたり）、語彙の豊かさ（異なり語数 ÷ 語数）

# %%
def structure(text: str) -> dict:
    sents = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
    lens = np.array([len(s.split()) for s in sents]) if sents else np.array([0])
    words = re.findall(r"[A-Za-z’']+", text.lower())
    n = max(len(words), 1)
    return {
        "em dash（空白あり）": bool(re.search(r" — ", text)),
        "em dash（詰める）": bool(re.search(r"\w—\w", text)),
        "コロンの数": text.count(":"),
        "セミコロンあり": ";" in text,
        "括弧あり": "(" in text,
        "会話あり": text.count('"') + text.count("“") >= 2,
        "文末が ?": text.rstrip().endswith("?"),
        "文の長さのばらつき": lens.std() / max(lens.mean(), 1),
        "5 語以下の文の割合": (lens <= 5).mean(),
        "35 語以上の文の割合": (lens >= 35).mean(),
        "not X but Y": bool(re.search(r"\bnot\b[^.;]{1,40}?,?\s+but\b", text, re.I)),
        "isn't … it's": bool(re.search(r"\b(isn['’]t|not)\b[^.]{0,40}[.;—–-]\s*(it['’]s|it is)\b", text, re.I)),
        "3 つ並べる列挙": bool(re.search(r"\b\w+, \w+(?: \w+)?, (?:and|or) \w+", text)),
        "短縮形": sum(bool(re.search(r"[a-z]['’](s|t|re|ve|ll|d|m)\b", w)) for w in words) / n * 1000,
        "I": words.count("i") / n * 1000,
        "we/us/our": sum(words.count(w) for w in ["we", "us", "our"]) / n * 1000,
        "you/your": sum(words.count(w) for w in ["you", "your"]) / n * 1000,
        "語彙の豊かさ": len(set(words)) / n,
    }

S = pd.DataFrame([structure(t) for t in train["text"]]).astype(float)

def structure_contrast(a: str, b: str, k: int = 8) -> pd.DataFrame:
    """系列 a と b の平均と、その差を全体の標準偏差で割った効果量（+ なら a の方が大きい）"""
    g = S.groupby(train["family"]).mean().loc[[a, b]]
    effect = ((g.loc[a] - g.loc[b]) / S.std()).sort_values(key=abs, ascending=False).head(k)
    return pd.DataFrame({a: g.loc[a, effect.index].round(3), b: g.loc[b, effect.index].round(3),
                         "効果量": effect.round(2)})


# %% [markdown]
# ### 組ごとの結果
# 単語と文字の表は「語　a の文章のうち含む割合 / b の文章のうち含む割合」。文の作りの表は効果量の大きい順

# %%
for a, b in PAIRS:
    print(f"━━━━━━━━ {a} と {b} ━━━━━━━━")
    print("単語と 2 語の並び"); display(doc_freq_contrast(word_vec, a, b))
    print("文字の 2〜4 文字の並び"); display(doc_freq_contrast(char_vec, a, b, k=10))
    print("文の作り"); display(structure_contrast(a, b))

# %% [markdown]
# ### 分かったこと（2026-12-03 時点）
# **glm と claude**（いちばん難しい組）
# - em dash を使う量は同じだが、書き方が違う。claude は空白を入れる `word — word` が 10%（glm は 3%）。glm は詰める `word—word` が 78%（claude は 65%）で、`—and` も多い（10% / 4%）
# - glm はセミコロンを含む文章が多い（41% / 30%）
# - 語彙: claude は entirely、upon、deeper、simultaneously、文頭の This、語尾 -ical（抽象的で硬め）。glm は lived、home、soft、secrets（具体的な語り）。どれも差は小さい
#
# **kimi と gpt**
# - kimi はまっすぐなアポストロフィ `'s` を 21% の文章で使う（gpt は 5%）。kimi は曲がった記号と混ぜて使う
# - kimi は em dash を詰めて書く文章が多い（52% / 22%）
# - 語彙: kimi は patience、keeps、never、collapses、not the。gpt は or、therefore、seems、familiar、beneath。gpt は 3 つ並べる列挙が多い（65% / 49%）
#
# **qwen と gpt**
# - qwen は記号が少ない: コロンの数の平均（0.55 / 0.94）、em dash（3% / 22%）、`’s`（27% / 46%）
# - 語彙: qwen は luminous、whisper、becomes a、as if、mere、文頭の Each（詩的）。gpt は its、an、has、therefore、whose
#
# **qwen と kimi**（区別しやすい組）
# - em dash を詰めて書く文章: qwen 3%、kimi 52%。今回の調査でいちばん大きい差（効果量 −1.02）
# - kimi はコロン・セミコロンが多い。qwen は 3 つ並べる列挙が多い（71% / 49%）
#
# **見込みが薄かったもの**: 文の長さのばらつき、短縮形、I・we・you、語彙の豊かさ。どの組でも差はほぼない
#
# **注意**
# - kimi と qwen は 150 件ずつしかない。5% は 7〜8 件で、偶然の範囲かもしれない
# - arithmetic、mathematics のように、特定のお題に引っ張られている語が混ざっていそう
# - 何千もの語を比べているので、偶然差が出た語も混ざる。特徴量に入れたら、GroupKFold で取り違えが減るかを必ず確かめる
#
# **次にやること**: em dash の書き方、まっすぐな `'` が出るか、セミコロン・コロンが出るか（0/1）を `handcrafted()` に足し、組ごとの取り違えが減るかを見る

# %% [markdown]
# ### 参考：同じ特徴量で 18 モデルを当てると
# 「系列は当たるが、系列の中の区別は難しい」という見立てを確かめる。
# 間違いのうち、同じ系列の別モデルと取り違えたものの割合も出す

# %%
pred_model = cross_val_predict(clf, X, y_model, cv=cv, groups=groups)
print(f"18 モデルの balanced accuracy: {balanced_accuracy_score(y_model, pred_model):.3f}（でたらめなら {1 / 18:.3f}）")

wrong = y_model != pred_model
same_family = y_model.map(family_of) == pd.Series(pred_model, index=y_model.index).map(family_of)
print(f"18 モデルの予測を系列に直したときの正解率: {(same_family).mean():.3f}")
print(f"間違い {wrong.sum()} 件のうち、同じ系列の別モデルと取り違えたもの: {(wrong & same_family).sum() / wrong.sum():.1%}")

plot_confusion(y_model, pred_model, MODEL_ORDER, "18 モデルの混同行列（手作り特徴量＋ロジスティック回帰）",
               figsize=(11, 9.5), fontsize=7)
