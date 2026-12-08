# Project 2 · Classifier Visualization（分类器可视化）

利用 **Matplotlib** 对 Iris 数据集上训练好的分类器进行可视化：二维决策区域与类别概率、三维决策边界与概率分布，并给出一个"训练过程回放"扩展。所有绘图函数在 `tasks.py` 中实现，数据加载 / 模型拟合在 `main.py` 中完成，二者职责分离，便于复现。

> 评分构成：代码 30 分 + 报告 70 分。本仓库对应代码部分与报告所引用的全部图件。
>
> **仓库地址**：https://github.com/whisper-xdd/project2-visualization （public，助教与老师可直接访问）

---

## 1. 环境依赖

`requirements.txt`：

```
numpy>=1.26,<3
matplotlib>=3.6,<4
scikit-learn>=1.3,<2
Pillow>=10,<13
```

在本地运行（项目根目录）：

```bash
python -m pip install -r requirements.txt
python main.py --completed     # 生成 Task1–3 的六张核心图，缺任一绘图函数会报错
python extension.py            # 生成 Task4 扩展图与动画
```

`--completed` 会校验六个必需的绘图调用，全部实现时输出 `Unfinished plotting calls: 0`。

> 实测环境：Python 3.13 / numpy 2.3.5 / matplotlib 3.10.6 / scikit-learn 1.7.2 / Pillow 12.0.0。

---

## 2. 目录结构

```
project2-visualization/
├─ main.py                     # 数据加载、训练/验证划分、模型拟合、生成核心图
├─ tasks.py                    # 六个绘图函数（实现，绘图逻辑与拟合分离）
├─ extension.py                # Task4 扩展：加载已保存权重做状态回放（不重训）
├─ requirements.txt            # 依赖清单
├─ data/
│  ├─ learning_states.npz      # 301 个 epoch 的权重 (2,3) 与偏置 (3,)
│  └─ learning_history.csv     # 每个 epoch 的训练/验证准确率
├─ task-sources/               # 课程原始讲义 Task-1..4.pdf（图件规范来源）
└─ outputs/                    # 运行生成的全部图件
   ├─ logistic_regions.png     # Task1 逻辑回归决策区域
   ├─ logistic_probabilities.png
   ├─ forest_regions.png       # Task1 随机森林决策区域
   ├─ forest_probabilities.png
   ├─ boundary_3d.png          # Task2 二元决策平面
   ├─ probability_3d.png       # Task3 三维概率探针
   ├─ extension_frames.png     # Task4 六个关键 epoch 的决策区演化
   ├─ extension_accuracy.png   # Task4 准确率曲线
   └─ extension_training.gif   # Task4 状态回放动画（每 5 epoch 一帧）
```

---

## 3. 数据与复现设置

- 数据源：`sklearn.datasets.load_iris()`（Iris，150 条，3 类），无需额外下载。
- **Task1（二维）**：特征为花瓣长 x3、花瓣宽 x4（cm）；分层划分 105 训练 / 45 验证（`random_state=42`）；`StandardScaler` 仅在训练集拟合，探测网格与验证集复用该 scaler。网格：x3∈[0.6,7.3]（160 点），x4∈[−0.1,2.8]（120 点）。
- **Task2 / Task3（三维）**：特征为花萼宽 x2、花瓣长 x3、花瓣宽 x4（cm）；二元模型仅用 100 条非 setosa 样本，以原始单位拟合 `LogisticRegression`，类别顺序 `classes_=[1,2]`（versicolor, virginica）。
- **Task4（扩展）**：`data/learning_states.npz` 中 `weights[e]` 形状 (2,3)、`biases[e]` 形状 (3,)，作用于标准化后的 `[花瓣长, 花瓣宽]`；`extension.py` 将系数反变换回 cm 单位后调用 `draw_frame`，与 Task1 共用坐标轴。

数据已随仓库提供；若重新生成，运行 `main.py` 与 `extension.py` 即可覆盖 `outputs/`。

---

## 4. 函数职责（tasks.py）

| 函数 | 任务 | 作用 |
| --- | --- | --- |
| `plot_regions(ax, xx, yy, region, X, y)` | Task1 | `contourf` 画三类预测区域 + 观测散点 + cm 轴单位与图例 |
| `plot_probabilities(axes, xx, yy, probabilities, class_names)` | Task1 | 每物种一面板，统一 0–1 色阶与独立 colorbar |
| `plot_boundary_3d(ax, model, X, y)` | Task2 | 二元观测点 + `P(virginica)=0.5` 线性决策平面（解出 x4 平面） |
| `plot_probability_3d(ax, model, X, y)` | Task3 | 三维探针网格按 `P(virginica)` 着色（固定 0–1 色阶）+ 观测点 |
| `draw_frame(ax, state, grid, shape, X, y)` | Task4 | 用单个已保存 `(W,b)` 状态渲染二维决策区（可选 hook） |

各函数只负责绘图，输入由 `main.py` / `extension.py` 计算后传入，保证"同一模型状态 → 同一图"。

---

## 5. 结果速览

- Task1 验证准确率：逻辑回归 **91.1%**，随机森林 **95.6%**（45 条验证集）。
- Task2 决策平面在 x2–x3–x4 空间中呈倾斜平面，将 versicolor 与 virginica 分离。
- Task3 概率探针显示 x4 增大、x3 增大时 `P(virginica)` 升高，与平面方向一致。
- Task4 回放：训练从 epoch 0 的 26.7% 上升到 epoch 300 训练集 97.1% / 验证集 91.1%，决策区由混乱逐步稳定。

详见实验报告（正文 ≤ 8 页，含 Task1–4 全部图件）。

---

## 6. 本人贡献

独立完成：`tasks.py` 中全部五个绘图函数的实现（含坐标/单位/色标/3D 视角）、`extension.py` 状态回放扩展（含标准化→cm 系数反变换）、全部图件生成与核验、实验报告撰写。基础数据管线（`main.py`）与任务说明由课程提供。
