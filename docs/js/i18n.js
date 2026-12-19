export const I18N = {
  en: {
    siteTitle: "DANCAR: Disk-ANChor ARrangement for Directed Graphs",
    siteSubtitle:
      "Interactive companion web demo for Hata, Kaji, Yoshida & Fujisawa (ICML 2020, PMLR 119:4127–4137)",
    langToggle: "日本語",
    paperLink: "ICML 2020 Paper",
    repoLink: "GitHub Repository",

    tabOptimize: "2D Arrangement & Comparison",
    tabTheorems: "Constructive Theorems (Prop. 1 & 2)",
    tabTwitter: "Large-Network Visualization & Benchmarks",
    tabMethod: "Mathematical Formulation & Citation",

    controlsHeading: "Graph & Optimization Settings",
    presetLabel: "Preset Digraph",
    presetCycle3: "Directed 3-Cycle (Fig. 6: 0→1→2→0)",
    presetChain3: "Non-Transitive Chain (Fig. 4: A→B→C)",
    presetFig10Path: "Cycle + Outgoing Path (Fig. 10 Top)",
    presetFig10Cycle: "Coupled Cycles + Edge (8,2) (Fig. 10 Bottom)",
    presetUK: "UK Toy DAG (8 nodes, 10 edges)",
    presetCircle8: "Directed 8-Cycle (circle.csv)",
    toggleFig10Btn: "Toggle Edge (8 → 2) (Paper Fig. 10)",

    synthHeading: "In-Browser Synthetic Generator",
    synthKindLabel: "Topology Family",
    synthOptBicycles: "Coupled Directed Cycles",
    synthOptCycle: "Simple Directed Cycle",
    synthOptDag: "Random Directed Acyclic Graph (DAG)",
    synthOptDigraph: "General Random Digraph",
    synthNodesLabel: "Vertices |V|",
    synthGenBtn: "Generate Synthetic Graph",

    uploadHeading: "Local Graph File (100% Client-Side)",
    dropText: "Drop .csv / .txt / .net edge or chain file here, or click to select",

    optimHeading: "Live Optimization Controls",
    playBtn: "Pause",
    resumeBtn: "Play",
    stepBtn: "+25 Steps",
    resetBtn: "Reset",
    exportJsonBtn: "Export JSON",
    exportCsvBtn: "Export CSV",

    lrLabel: "Learning Rate α",
    marginLabel: "Boundary Margin μ",
    lambdaNegLabel: "Negative Weight λ_neg",
    lambdaAncLabel: "Anchor Weight λ_anc",
    showEdgesLabel: "Overlay Reconstructed & Target Edges",

    dancarCanvasTitle: "DANCAR: {x_v} ⊂ D(c_v, r_v) (Proposed)",
    diskCanvasTitle: "Disk Embedding: D(c_w, r_w) ⊂ D(c_v, r_v) (DAG Baseline)",
    historyCanvasTitle: "Optimization Trajectory (Click to scrub snapshots)",
    dragHint:
      "Tip: Drag any anchor dot, disk center (+), or disk rim directly on the DANCAR canvas to test containment geometry in real time.",
    legendTP: "True Positive (Reconstructed Edge)",
    legendFP: "False Positive (Spurious Edge)",
    legendFN: "False Negative (Missed Edge)",

    metricEpoch: "Epoch",
    metricAnchorViol: "Anchor Viol.",

    prop1Title: "Proposition 1 & Algorithm 1: Exact Closed-Form Tree Embedding in R²",
    prop1Desc:
      "Any rooted directed out-tree admits a deterministic O(|V|) Euclidean DANCAR embedding with F1 = 1.000, shrinking disk radii exponentially by factor t with depth (Paper Fig. 7).",
    branchingLabel: "Branching Factor b",
    depthLabel: "Tree Depth L",
    treeCanvasTitle: "Algorithm 1: Exact Tree Arrangement (x_v = c_v)",
    metricDecayT: "Decay ratio t",
    metricOffsetK: "Offset factor k",
    metricExactF1: "Exact F1",

    prop2Title: "Proposition 2: Exact Isometric Conversion from Poincaré Ball to Euclidean DANCAR",
    prop2Desc:
      "Every hyperbolic ball D_P(x_v, r) in the Poincaré unit disk is an off-center Euclidean disk D_E(c_v, R_v) containing anchor x_v. Drag points inside the unit disk below.",
    hypRadiusLabel: "Hyperbolic Threshold r",
    poincareLeftTitle: "Poincaré Disk B² (Drag points x_v)",
    poincareRightTitle: "Converted Euclidean DANCAR {x_v} ⊂ D_E(c_v, R_v)",
    metricPairs: "Reconstructed Pairs",
    metricIsoMatch: "Isometric Equivalence (d_P ≤ r ⇔ ||x_w − c_v|| ≤ R_v)",

    twHeading: "Twitter 1,000-Node Subgraph Visualization (Paper Section 4 / Figure 11)",
    twDesc:
      "In 2D, DANCAR simultaneously reveals community clusters and degree hierarchy: disk radius correlates positively with out-degree (follower count). In R¹⁰, DANCAR reconstructs all 1,972 directed edges with F1 = 1.000.",
    twViewAll: "Full Network (Fig. 11B)",
    twViewOutHub: "Highest Out-Degree Hub v_out (Fig. 11C)",
    twViewInHub: "Highest In-Degree Hub v_in (Fig. 11D)",
    twMainCanvasTitle: "2D DANCAR Arrangement (twitter_1000.csv)",
    twScatterTitle: "Out-Degree vs. Learned Disk Radius (Click a point to inspect node)",
    twScatterXAxis: "Out-degree (log10(deg+ + 1))",
    twMetric2DRecall: "2D Recall",
    twMetric10DF1: "10D Exact Reconstruction F1",
    twMetricSelected: "Selected Node",
    twMetricOutDeg: "out-deg",
    twMetricInDeg: "in-deg",
    twMetricRadius: "radius",

    benchHeading: "WordNet Noun Closure Benchmarks (Paper Table 2 — 82,076 Nodes, 660,846 Edges)",

    methodRefHeading: "End-to-End Framework & Mathematical Formulation",
    cardNssTitle: "Nested Subspace Arrangement & DANCAR",
    cardLossTitle: "Optimization Objective & Poincaré Equivalence",
    cardQuickstartTitle: "Python Package Quickstart (PyTorch)",
    cardCitationTitle: "Verified Citation (ICML 2020)",

    footerLicense: "MIT License — Hata, Kaji, Yoshida & Fujisawa (ICML 2020)",
    footerGrant: "Supported by JST CREST, JST COI Program, and JSPS KAKENHI Grant No. JP16H01707",
  },

  ja: {
    siteTitle: "DANCAR: 有向グラフのための円板・アンカー配置表現",
    siteSubtitle:
      "Hata, Kaji, Yoshida & Fujisawa (ICML 2020, PMLR 119:4127–4137) インタラクティブ Web デモ",
    langToggle: "EN",
    paperLink: "ICML 2020 論文",
    repoLink: "GitHub リポジトリ",

    tabOptimize: "2次元配置の最適化と比較",
    tabTheorems: "構成的埋め込み定理 (命題1・命題2)",
    tabTwitter: "大規模ネットワーク可視化と実験結果",
    tabMethod: "数理定式化と文献情報",

    controlsHeading: "対象グラフと最適化設定",
    presetLabel: "プリセット有向グラフ",
    presetCycle3: "有向3閉路 (論文 Fig. 6: 0→1→2→0)",
    presetChain3: "非推移的パス (論文 Fig. 4: A→B→C)",
    presetFig10Path: "閉路＋分岐パス (論文 Fig. 10 上段)",
    presetFig10Cycle: "結合閉路＋辺 (8,2) (論文 Fig. 10 下段)",
    presetUK: "UK 小規模 DAG (8頂点・10有向辺)",
    presetCircle8: "有向8閉路 (circle.csv)",
    toggleFig10Btn: "辺 (8 → 2) を追加／削除 (論文 Fig. 10)",

    synthHeading: "ブラウザ内ランダムグラフ生成",
    synthKindLabel: "グラフ構造クラス",
    synthOptBicycles: "結合有向閉路",
    synthOptCycle: "単純有向閉路",
    synthOptDag: "ランダム有向非巡回グラフ (DAG)",
    synthOptDigraph: "一般ランダム有向グラフ",
    synthNodesLabel: "頂点数 |V|",
    synthGenBtn: "合成グラフを生成",

    uploadHeading: "ローカルファイル読込 (完全ブラウザ内処理)",
    dropText: ".csv / .txt / .net ファイルをドロップ、またはクリックして選択",

    optimHeading: "リアルタイム最適化操作",
    playBtn: "一時停止",
    resumeBtn: "再生",
    stepBtn: "+25 ステップ",
    resetBtn: "初期化",
    exportJsonBtn: "JSON 出力",
    exportCsvBtn: "CSV 出力",

    lrLabel: "学習率 α",
    marginLabel: "境界マージン μ",
    lambdaNegLabel: "負例重み λ_neg",
    lambdaAncLabel: "アンカー重み λ_anc",
    showEdgesLabel: "再構成エッジ・正解エッジを重ねて表示",

    dancarCanvasTitle: "DANCAR: {x_v} ⊂ D(c_v, r_v) (提案手法)",
    diskCanvasTitle: "Disk Embedding: D(c_w, r_w) ⊂ D(c_v, r_v) (DAG 比較手法)",
    historyCanvasTitle: "最適化推移 (クリックでエポック時点を検証)",
    dragHint:
      "操作ヒント: DANCAR キャンバス上のアンカー点・円板中心 (+)・円板外周をマウスでドラッグすると、包含関係によるグラフ再構成がその場で更新されます。",
    legendTP: "True Positive (正しく再構成された有向辺)",
    legendFP: "False Positive (過剰に生成された偽陽性辺)",
    legendFN: "False Negative (未検出の有向辺)",

    metricEpoch: "エポック",
    metricAnchorViol: "アンカー逸脱",

    prop1Title: "命題1・アルゴリズム1: 有向木の R² 厳密閉形式埋め込み",
    prop1Desc:
      "任意の根付き有向木は、深さに応じて半径を公比 t で指数減衰させる O(|V|) の決定論的構成により、最適化なしで F1 = 1.000 で R² に厳密埋め込み可能です（論文 Fig. 7）。",
    branchingLabel: "分岐数 b",
    depthLabel: "木の深さ L",
    treeCanvasTitle: "アルゴリズム1: 有向木の厳密配置 (x_v = c_v)",
    metricDecayT: "半径減衰比 t",
    metricOffsetK: "中心オフセット係数 k",
    metricExactF1: "厳密再構成 F1",

    prop2Title: "命題2: Poincaré 円板からユークリッド DANCAR への厳密等長変換",
    prop2Desc:
      "Poincaré 単位円板内の双曲球 D_P(x_v, r) は、中心がシフトしたユークリッド円板 D_E(c_v, R_v) とアンカー x_v の組として厳密に表現できます。左図の点をドラッグして確認できます。",
    hypRadiusLabel: "双曲距離しきい値 r",
    poincareLeftTitle: "Poincaré 円板 B² (点 x_v をドラッグ可能)",
    poincareRightTitle: "変換後のユークリッド DANCAR {x_v} ⊂ D_E(c_v, R_v)",
    metricPairs: "再構成ペア数",
    metricIsoMatch: "等長同値性 (d_P ≤ r ⇔ ||x_w − c_v|| ≤ R_v)",

    twHeading: "Twitter 1,000頂点サブグラフの可視化 (論文 4節 / Figure 11)",
    twDesc:
      "2次元 DANCAR 配置はクラスタ構造と階層性を同時に捉え、円板半径は出次数（フォロワー数）と正の相関を示します。また 10次元空間 R¹⁰ では全 1,972 有向辺を F1 = 1.000 で完全再構成します。",
    twViewAll: "ネットワーク全体 (Fig. 11B)",
    twViewOutHub: "最大出次数ハブ v_out と隣接頂点 (Fig. 11C)",
    twViewInHub: "最大入次数ハブ v_in と隣接頂点 (Fig. 11D)",
    twMainCanvasTitle: "2次元 DANCAR 配置 (twitter_1000.csv)",
    twScatterTitle: "出次数と学習された円板半径の関係 (点をクリックして頂点を選択)",
    twScatterXAxis: "出次数 (log10(deg+ + 1))",
    twMetric2DRecall: "2次元 Recall",
    twMetric10DF1: "10次元 厳密再構成 F1",
    twMetricSelected: "選択頂点",
    twMetricOutDeg: "出次数",
    twMetricInDeg: "入次数",
    twMetricRadius: "半径",

    benchHeading: "WordNet 名詞推移閉包ベンチマーク結果 (論文 Table 2 — 82,076頂点・660,846有向辺)",

    methodRefHeading: "フレームワーク概要と数理定式化",
    cardNssTitle: "入れ子部分空間配置 (NSS) と DANCAR",
    cardLossTitle: "目的関数と Poincaré 球との等価性",
    cardQuickstartTitle: "Python パッケージ利用例 (PyTorch)",
    cardCitationTitle: "書誌情報・引用 (ICML 2020)",

    footerLicense: "MIT License — Hata, Kaji, Yoshida & Fujisawa (ICML 2020)",
    footerGrant: "研究助成: JST CREST, JST COI プログラム, JSPS 科研費 JP16H01707",
  },
};
