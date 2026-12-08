# planar-simplification

Khanal et al., "Structure-preserving Planar Simplification for Indoor Environments" (arXiv:2408.06814) を 3DGS (.ply) 入力向けに実装したもの。
屋内シーンを STRUCTURED (天井・床・壁) と NON-STRUCTURED (家具など) に分割し、
STRUCTURED は少数の平面ポリゴン、NON-STRUCTURED は Poisson 再構成 + 間引きでメッシュ化する。

## セットアップ

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

入力の 3DGS ply は `data/` に置く (リポジトリには含めない)。結果は `out/` に出力される。
TSDF のデプス生成の解説図: [docs/depth_rendering.svg](docs/depth_rendering.svg), [docs/depth_to_3d.svg](docs/depth_to_3d.svg)

## 実行

```powershell
.venv\Scripts\python.exe pipeline.py data\classroom_gaussians_30k.ply --out out\classroom
.venv\Scripts\python.exe pipeline.py data\large_drjohnson30k.ply --out out\drjohnson
```

壁の被覆評価: `.venv\Scripts\python.exe analyze.py out\classroom out\drjohnson`
(床ポリゴン外周のうち壁が 15cm 以内にある割合、壁面積、RMSE など)

### 不透明度しきい値の調査 (`out/abl2`, 各3回)

| min-opacity | classroom 外周被覆 | drjohnson 外周被覆 / 壁面積 / 全体RMSE |
|---|---|---|
| 0.5 | 0.56 | 0.84 / 85-91 m² / 0.054-0.069 |
| 0.2 (既定) | 0.72 | 0.67 / 116 m² / 0.056 |
| 0.05 | 0.69 | 0.75 / 130 m² / 0.063 |
| 0 | 0.68 | 0.76 / 154 m² / 0.121 (浮遊物で悪化) |

壁の欠けの主因は不透明度ではなく RANSAC 設定 (旧設定比で壁面積 1.5-2 倍)。

### NON-STRUCTURED を TSDF で作る (`--ns-method tsdf`)

```powershell
.venv\Scripts\python.exe pipeline.py data\classroom_gaussians_30k.ply --out out\classroom_tsdf --ns-method tsdf
.venv\Scripts\python.exe viewer.py out\classroom_tsdf
.venv\Scripts\python.exe compare_ns.py out\classroom out\classroom_tsdf
```

3DGS ply にはカメラ姿勢が無いので、シーン内に仮想カメラを格子状に置き (`--tsdf-cam-spacing`, `--tsdf-cam-heights`)、
各位置で 6 方向キューブマップのデプス/カラーを点スプラット (z-buffer) で描画して TSDF 融合する。
STRUCTURED 点は遮蔽物として描画するが融合はしない。7x7 の最小デプスより奥のピクセルはすり抜けとして捨てる。
Open3D 0.20 (Windows) の `ScalableTSDFVolume` は空メッシュを返すため tensor の `VoxelBlockGrid` を使用。
ビューアでは `tsdf_virtual_cameras` (カメラ位置) と `nonstructured_tsdf` (融合直後) のステージが見える。

主なパラメータ: `--tsdf-voxel` (0=点群ボクセル), `--tsdf-trunc-vox 4`, `--tsdf-res 384`, `--tsdf-max-depth 12`, `--tsdf-weight-min 1`。

TSDF の仕組みを手で動かして確かめる 2D デモ: [docs/tsdf_demo.html](docs/tsdf_demo.html) (ブラウザで開くだけ)

### NON-STRUCTURED をガウシアン密度の等値面で作る (`--ns-method density`)

```powershell
.venv\Scripts\python.exe pipeline.py data\classroom_gaussians_30k.ply --out out\classroom_density --ns-method density
```

学習なし。NON-STRUCTURED のガウシアン (中心が部屋内・最近傍点が NON-STRUCTURED・構造メッシュから `--ns-plane-margin` 以上) について
密度 `Σ α_i exp(-½ (x-μ_i)ᵀ Σ_i⁻¹ (x-μ_i))` をボクセル格子で計算し、`--density-level` (既定 0.5) の等値面を Marching Cubes で取り出す。
ボクセルより薄いガウシアンは半ボクセル幅まで太らせる。`--density-voxel` (0 = 点群ボクセルの半分)。

| classroom (30k 面に間引き後) | 表面→点 | 点→表面 | 5cm 以内 | 時間 |
|---|---|---|---|---|
| Poisson | 0.038 | 0.023 | 88% | 数秒 |
| TSDF 2.5cm/768px | 0.043 | 0.040 | 77% | 約10分 |
| 密度 2.2cm | 0.037 | 0.027 | 90% | 約1分 |

屋外: `--scene outdoor` (地面/ファサード/屋根)。`--normals gaussian` と `--flat-max` で Gaussian の最短軸法線と平たさで RANSAC 対象を絞る。

## 段階ごとの確認 (Polyscope)

```powershell
.venv\Scripts\python.exe viewer.py out\classroom
```

- ← / → キー or Prev/Next: 段階を順に表示
- 各行のチェックボックス: 重ねて表示 / solo: その段階だけ表示
- `--screenshots` を付けると全段階の PNG を `out/<scene>/screenshots/` に保存

## 出力 (`out/<scene>/`)

| ファイル | 内容 |
|---|---|
| `scene_mesh.ply` / `.obj` | 最終メッシュ (Z-up, 床 z=0, メートル換算) |
| `scene_mesh_original_frame.ply` | 同じメッシュを元の 3DGS 座標系に戻したもの (スプラットと重ねる用) |
| `structured_mesh.ply` | STRUCTURED のみ |
| `nonstructured_mesh.ply` | NON-STRUCTURED のみ |
| `segmentation.ply` | 点ごとのラベル (天井=青 / 床=茶 / 壁=橙 / NON-STRUCTURED=灰) |
| `stages/` | 各段階の中間結果 (viewer.py 用) |
| `report.json` | 面数・RMSE・パラメータ |

## 論文との対応

| 論文 | 実装 |
|---|---|
| RANSAC で平面プリミティブ抽出 | `extract_primitives` (反復 RANSAC + 法線一致 + 連結成分) |
| Algorithm 1 (Z軸アライメント) | `align` (|c|≥0.6 の最大水平面を Z に合わせる + Z周り Manhattan 回転) |
| Eq.1-3 (セグメンテーション) | `segment` (水平 θ<20°, 天井 h≥0.7h_max, 床 0.9, 10%ルール, 壁 θ>85° かつ h>1.5m) |
| 平面メッシュ推定 | `build_walls`, `oriented_plane_mesh` (軸平行 or 有向の矩形) |
| Algorithm 2 (Vertex Translation) | `vertex_translation` (Eq.4-9, th_parallel=0.001, th_sep=0.5) |
| Algorithm 3 (Mesh Clipping) | `clip_horizontal` (Shapely, th_clip=50) |
| NON-STRUCTURED 表面再構成 | `reconstruct_nonstructured` (統計的外れ値除去 → Poisson → QEM 間引き) |

論文に記載がなく独自に決めた点 / 3DGS 向けの拡張 (コード内 `Extension:` コメント):

- ガウシアンの形状に沿って面積比例で点をサンプリング (テクスチャのない壁・天井が中心点だけだと疎になるため)
- 3DGS はスケール不定なので床〜天井を `--room-height` (既定 2.8m) にしてメートル換算
- 大まかな上方向を Manhattan 軸から推定してから Algorithm 1 を適用。上下の符号は家具が床側に多いことで判定 (`--up` で指定可)
- 同一平面の断片を統合 (論文の Limitations にある RANSAC 由来の重複対策)
- 天井候補にも 10% ルールを適用 (天井が撮れていないシーンで小片を天井と誤認しないため)
- 壁の上下端を天井・床にスナップ (`--snap-gap`, 家具で隠れた壁下部の補完)
- 構造メッシュから 8cm 以内の点は NON-STRUCTURED から除外 (`--ns-plane-margin`)
- 上方向は「最大平面の法線に最も近い Manhattan 軸」で決め、Algorithm 1 は最大平面1枚ではなく、それと 10° 以内の平面群の点数重み付き平均法線に合わせる (3DGS の平面当てはめが数度傾くため)
- 壁の統合は法線の水平成分のみで判定 (壁は最終的に鉛直化するため)
- RANSAC: 連結成分 eps = 6 voxel、失敗 30 回で打ち切り、法線許容 40° (疎な白壁が細切れ→破棄→早期終了していたため)
- Mesh Clipping の残存条件に「平面平均密度の 10% 以上」を追加 (`--clip-density-ratio`)。th_clip=50 点は密な 3DGS サンプル点では甘く、壁外の浮遊点で床がはみ出すため
- Mesh Clipping 前に天井・床の初期矩形を `--clip-expand` (既定 0.5m) 広げる。
  論文の Clipping は切り落とすだけで延ばさないため、壁際の床点が家具等で欠ける 3DGS では床と壁の間に隙間ができる。
  壁の外側へはみ出た部分は th_clip を満たさず論文どおり除去される。`--clip-expand 0` で論文と同じ挙動
- 「最大平面」のスコアは 点数/最大点数 + 面積/最大面積 (論文は「点数と BBox の組み合わせ」とのみ記載)
- 隣接グラフは点群間距離 < th_sep で構築 (論文に記載なし)
