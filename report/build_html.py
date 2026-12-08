"""Generate a self-contained, print-ready HTML report with embedded figures.
Open in a browser and use Print -> Save as PDF (A4) to obtain the PDF version.
"""
import base64
from pathlib import Path

ROOT = Path(__file__).parent
FIGS = ROOT / "figs"


def img(name, width="100%"):
    data = base64.b64encode((FIGS / name).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}" style="width:{width};display:block;margin:8px auto 2px;">'


def cap(text):
    return f'<div class="cap">{text}</div>'


HTML = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>深圳大学实验报告 — Project 2 分类器可视化</title>
<style>
@page {{ size: A4; margin: 18mm 18mm 18mm 18mm; }}
* {{ box-sizing: border-box; }}
body {{ font-family: "Noto Serif CJK SC", "Songti SC", "SimSun", Georgia, serif;
        color:#1a1a1a; line-height:1.55; font-size:12.5px; margin:0; }}
h1 {{ text-align:center; font-size:26px; letter-spacing:6px; margin:70px 0 8px; }}
h2 {{ font-size:16px; border-left:4px solid #2b5b84; padding-left:9px; margin:22px 0 8px; }}
h3 {{ font-size:14px; margin:14px 0 6px; color:#24425e; }}
p {{ margin:6px 0; text-align:justify; }}
.cover {{ text-align:center; }}
table.cover-tbl {{ margin:26px auto; border-collapse:collapse; font-size:15px; }}
table.cover-tbl td {{ padding:7px 12px; border-bottom:1px solid #bbb; text-align:left; }}
table.cover-tbl td.k {{ font-weight:bold; min-width:110px; letter-spacing:2px; }}
table.cover-tbl td.v {{ min-width:230px; border-bottom:1px solid #555; }}
.page-break {{ page-break-before:always; }}
.cap {{ text-align:center; font-size:11.5px; color:#444; margin:2px 0 12px; }}
.figure {{ margin:10px 0 16px; page-break-inside:avoid; }}
.row {{ display:flex; gap:10px; }}
.row > div {{ flex:1; }}
table.info {{ border-collapse:collapse; width:100%; font-size:12px; margin:8px 0; }}
table.info th, table.info td {{ border:1px solid #999; padding:5px 8px; text-align:left; }}
table.info th {{ background:#eef3f8; }}
pre {{ background:#f5f5f5; border:1px solid #ddd; padding:8px 10px; font-size:11.5px;
       white-space:pre-wrap; margin:6px 0; }}
.note {{ background:#f4f8fc; border-left:4px solid #2b5b84; padding:8px 12px; margin:8px 0; }}
.footer-cover {{ margin-top:60px; font-size:18px; font-weight:bold; }}
b.hl {{ color:#1b4f72; }}
</style></head><body>

<!-- ===== Cover ===== -->
<div class="cover">
  <h1>深 圳 大 学 实 验 报 告</h1>
  <table class="cover-tbl">
    <tr><td class="k">课程名称</td><td class="v">Python 程序设计</td></tr>
    <tr><td class="k">项目名称</td><td class="v">Project 2 分类器可视化</td></tr>
    <tr><td class="k">学　　院</td><td class="v">人工智能学院</td></tr>
    <tr><td class="k">专　　业</td><td class="v">　</td></tr>
    <tr><td class="k">指导教师</td><td class="v">舒婷</td></tr>
    <tr><td class="k">报告人</td><td class="v">　　　　　　学号：</td></tr>
    <tr><td class="k">实验时间</td><td class="v">　</td></tr>
    <tr><td class="k">提交时间</td><td class="v">　</td></tr>
    <tr><td class="k">GitHub</td><td class="v">（推送后填写仓库地址）</td></tr>
  </table>
  <div class="footer-cover">教务处制</div>
</div>

<!-- ===== Body ===== -->
<div class="page-break"></div>

<h2>1　任务与目标</h2>
<p>本项目使用 Matplotlib 对在 Iris 数据集上训练的分类器进行可视化，目标有四：</p>
<p>（1）<b>Task 1</b>：在二维花瓣特征空间中比较逻辑回归与随机森林的预测区域与类别概率；<br>
（2）<b>Task 2</b>：在三维特征空间中绘制二元分类器的决策边界平面；<br>
（3）<b>Task 3</b>：在同一三维空间中展示 P(virginica) 概率的分布；<br>
（4）<b>Task 4</b>：给出一个扩展——用已保存的训练状态回放决策区域的演化。</p>
<p>评分构成为代码 30 分 + 报告 70 分，本报告按“任务与方法—可复现性—结果与证据—分析与反思”组织。</p>

<h2>2　方法与可复现性</h2>
<h3>2.1　环境依赖与运行</h3>
<p>Python 3.13，numpy 2.3.5，matplotlib 3.10.6，scikit-learn 1.7.2，Pillow 12.0.0。仓库根目录运行：</p>
<pre>python -m pip install -r requirements.txt
python main.py --completed       # 生成 Task1-3 六张核心图
python extension.py              # 生成 Task4 扩展图与动画</pre>
<p><code>--completed</code> 会校验六个绘图调用，全部完成时输出 <code>Unfinished plotting calls: 0</code>。</p>

<h3>2.2　数据与设置</h3>
<p>数据取自 <code>sklearn.datasets.load_iris()</code>（150 条，3 类），无需下载。</p>
<ul>
  <li><b>Task 1</b>：特征为花瓣长 x3、花瓣宽 x4（cm）；分层划分 105 训练 / 45 验证（random_state=42）；StandardScaler 仅在训练集拟合，验证与探测网格复用。探测网格 x3∈[0.6,7.3]（160 点）、x4∈[−0.1,2.8]（120 点）。</li>
  <li><b>Task 2 / 3</b>：特征为花萼宽 x2、花瓣长 x3、花瓣宽 x4（cm）；二元模型只用 100 条非 setosa 样本，以原始单位拟合逻辑回归，classes_=[1,2] 对应 versicolor / virginica。</li>
  <li><b>Task 4</b>：data/learning_states.npz 存 301 个 epoch 的权重（2,3）与偏置（3,），作用于标准化后的花瓣特征；extension.py 按 z=(x−μ)/σ 将系数反变换到 cm 单位：W_cm=W/σ，b_cm=b−(μ/σ)W，从而与 Task 1 共用坐标轴。</li>
</ul>

<h3>2.3　代码结构与函数职责</h3>
<p>拟合与绘图分离：<code>main.py</code> 负责数据、划分、拟合与探测；<code>tasks.py</code> 实现五个绘图函数；<code>extension.py</code> 加载已保存权重做回放（不重训）。<code>outputs/</code> 为全部图件。</p>
<table class="info">
  <tr><th>函数</th><th>任务</th><th>作用</th></tr>
  <tr><td>plot_regions</td><td>Task 1</td><td>contourf 三类预测区域 + 观测散点 + cm 轴与图例</td></tr>
  <tr><td>plot_probabilities</td><td>Task 1</td><td>每物种一面板，统一 0–1 色阶与 colorbar</td></tr>
  <tr><td>plot_boundary_3d</td><td>Task 2</td><td>二元观测点 + P(virginica)=0.5 决策平面</td></tr>
  <tr><td>plot_probability_3d</td><td>Task 3</td><td>三维探针按 P(virginica) 着色，固定 0–1 色阶</td></tr>
  <tr><td>draw_frame</td><td>Task 4</td><td>用单个 (W,b) 状态渲染二维决策区</td></tr>
</table>

<div class="page-break"></div>
<h2>3　结果与证据</h2>
<h3>3.1　Task 1：二维决策区域与类别概率</h3>
<p>图 1 对比两种分类器的决策区域。逻辑回归区域由直线分割（线性模型）；随机森林呈阶梯状局部边界，能贴合更复杂分布。两者使用相同的训练/验证划分、特征坐标与作图范围，保证可比。</p>
<div class="figure row">
  <div>{img('logistic_regions.png','100%')}{cap('图 1a　逻辑回归决策区域（蓝/橙/绿 = setosa/versicolor/virginica）')}</div>
  <div>{img('forest_regions.png','100%')}{cap('图 1b　随机森林决策区域')}</div>
</div>
<p>验证准确率：逻辑回归 <b class="hl">91.1%</b>（41/45），随机森林 <b class="hl">95.6%</b>（43/45），森林在留出集上高 4.5 个百分点。</p>
<p>图 2、图 3 给出每个物种的概率面板，统一 0–1 色阶并各配 colorbar。逻辑回归概率随特征平滑过渡、近似线性梯度；随机森林概率呈块状台阶，反映树模型的分段常数特性。概率列按 classes_=[0,1,2] 顺序与物种名一一对应。</p>
<div class="figure">{img('logistic_probabilities.png','82%')}{cap('图 2　逻辑回归三类别概率图（viridis 色阶，colorbar 0–1）')}</div>
<div class="figure">{img('forest_probabilities.png','82%')}{cap('图 3　随机森林三类别概率图（色阶与色标尺度同上，便于直接对比）')}</div>

<h3>3.2　Task 2：三维决策边界</h3>
<p>图 4 中灰色平面为 P(virginica)=0.5 的线性决策边界。对逻辑回归，P=0.5 ⇔ wᵀx+b=0，在 (x2,x3,x4) 空间中是一个平面，可由 x4=−(b+w1·x2+w2·x3)/w3 解出。橙色方块（versicolor）多位于平面下方，绿色三角（virginica）多位于上方，平面形成清晰分隔，几何上与线性模型的假设一致。</p>
<div class="figure">{img('boundary_3d.png','66%')}{cap('图 4　二元分类器的三维决策平面（x2 花萼宽、x3 花瓣长、x4 花瓣宽，单位 cm）')}</div>

<h3>3.3　Task 3：三维概率分布</h3>
<p>图 5 在三维空间以彩色探针展示 P(virginica)，色标固定 0–1。红色（概率高）集中于 x3、x4 较大的区域，蓝色（概率低）集中于较小区域，颜色过渡方向与 Task 2 平面法向一致：沿花瓣增大方向跨越平面时概率由低升高。观测点叠加在探针上，验证了二维概率图呈现的单调趋势。</p>
<div class="figure">{img('probability_3d.png','76%')}{cap('图 5　P(virginica) 三维探针网格，右侧 colorbar 固定 0–1；观测点用于对照')}</div>

<div class="page-break"></div>
<h3>3.4　Task 4：状态回放扩展</h3>
<p>本扩展回答“决策边界是如何随训练形成的”。利用仓库提供的 301 组 (W,b)（不重新训练），反变换回 cm 单位后逐帧渲染决策区域。图 6 给出 6 个关键 epoch：epoch 0 边界混乱、训练准确率 26.7%；至 epoch 300 决策区稳定，训练 / 验证准确率达 97.1% / 91.1%。图 7 的准确率曲线与之一致：前 20 个 epoch 快速上升，约 80 epoch 后趋于平缓，验证模型收敛。配套动画 extension_training.gif 每 5 epoch 一帧，可连续回放。</p>
<div class="figure">{img('extension_frames.png','98%')}{cap('图 6　六个关键 epoch 的二维决策区域演化（训练集散点，cm 坐标）')}</div>
<div class="figure">{img('extension_accuracy.png','66%')}{cap('图 7　已保存模型的训练 / 验证准确率随 epoch 变化，虚线标注关键帧')}</div>

<div class="page-break"></div>
<h2>4　分析与反思</h2>
<p><b>比较。</b> 随机森林在验证集上比逻辑回归高 4.5 个百分点，源于其能表示非线性的阶梯边界；代价是概率面不平滑、可解释性较弱。逻辑回归边界为直线、概率平滑，便于解释，但在类别交叠处误差更高。</p>
<p><b>交叠与错误。</b> 图 1 中 versicolor 与 virginica 在 x3≈5、x4≈1.8 附近交叠，两类散点互相侵入对方区域，是留出集错误的主要来源。setosa 与其他两类完全可分，两模型在其区域均无误判。</p>
<p><b>3D 视图的一致性。</b> Task 2 的平面与 Task 3 的概率梯度方向一致：花瓣越大、P(virginica) 越高，说明两种视角刻画的是同一拟合几何。三维模型使用全部 100 条二元样本拟合，而二维对比在 45 条留出样本上评估，二者设置不同，结论不可直接互换。</p>
<p><b>局限与改进。</b> 本实验仅用两个 / 三个特征，未利用全部四个特征；随机森林超参数、scaler 与划分种子未做敏感性分析。后续可加入交叉验证、混淆矩阵与特征重要性，并尝试把 Task 4 回放扩展为交互式控件。</p>
<p><b>本人贡献。</b> 独立完成 tasks.py 中全部五个绘图函数（含坐标/单位/色标/3D 视角）、extension.py 状态回放扩展（含标准化到 cm 的系数反变换）、全部图件生成与核验、实验报告撰写；基础数据管线 main.py 与任务说明由课程提供。</p>

</body></html>"""

(ROOT / "report.html").write_text(HTML, encoding="utf-8")
print("written:", ROOT / "report.html", "bytes:", len(HTML))
