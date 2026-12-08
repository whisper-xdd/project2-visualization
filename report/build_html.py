"""Generate a self-contained, print-ready HTML report that mirrors the SZU template.

Structure strictly follows Experiment-Report-Template-SZU:
  cover -> Objectives / Overview / Implementations / Results / Discussion -> grading page.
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
@page {{ size: A4; margin: 25.4mm 25.4mm 25.4mm 25.4mm; }}
* {{ box-sizing: border-box; }}
body {{ font-family: "Noto Serif CJK SC", "Songti SC", "SimSun", Georgia, serif;
        color:#1a1a1a; line-height:1.5; font-size:12.5px; margin:0; }}
h1 {{ text-align:center; font-size:25px; letter-spacing:5px; margin:75px 0 8px; }}
h2 {{ font-size:17px; margin:4px 0 8px; font-weight:bold; }}
p {{ margin:6px 0; text-align:justify; }}
.cover {{ text-align:center; }}
.cover-tbl {{ margin:30px auto; border-collapse:collapse; font-size:16px; }}
.cover-tbl td {{ padding:7px 12px; text-align:left; }}
.cover-tbl td.k {{ font-weight:bold; min-width:110px; letter-spacing:2px; }}
.cover-tbl td.v {{ min-width:240px; border-bottom:1px solid #333; }}
.page-break {{ page-break-before:always; }}
.cap {{ text-align:center; font-size:11.5px; color:#444; margin:2px 0 6px; }}
.figure {{ margin:8px 0 14px; page-break-inside:avoid; }}
.row {{ display:flex; gap:10px; }}
.row > div {{ flex:1; }}
pre {{ background:#f6f6f6; border:1px solid #ddd; padding:6px 10px; font-size:11.5px;
       white-space:pre-wrap; margin:6px 0; }}
.footer-cover {{ margin-top:50px; font-size:18px; font-weight:bold; }}
b.hl {{ color:#1b4f72; }}
ol.tight {{ margin:6px 0 6px 22px; padding:0; }}
ol.tight li {{ margin:3px 0; }}
/* 批阅页外框，对应模板 tikzpicture 框线 */
.grade-frame {{ border:2px solid #000; height:225mm; padding:16mm 14mm 10mm; position:relative; }}
.grade-line {{ font-weight:bold; }}
.grade-note {{ position:absolute; bottom:-16mm; left:0; right:0; font-size:11.5px; line-height:1.6; }}
.sign {{ text-align:right; margin-top:12mm; line-height:2.0; }}
</style></head><body>

<!-- ===== 封面页 ===== -->
<div class="cover">
  <h1>深 圳 大 学 实 验 报 告</h1>
  <table class="cover-tbl">
    <tr><td class="k">课程名称</td><td class="v">Python程序设计</td></tr>
    <tr><td class="k">项目名称</td><td class="v">Project 2 分类器可视化</td></tr>
    <tr><td class="k">学　　院</td><td class="v">人工智能学院</td></tr>
    <tr><td class="k">专　　业</td><td class="v">25级人工智能IEEE</td></tr>
    <tr><td class="k">指导教师</td><td class="v">舒婷</td></tr>
    <tr><td class="k">报告人</td><td class="v">黄少遊　　学号：2025681111</td></tr>
    <tr><td class="k">实验时间</td><td class="v">2026年12月8日</td></tr>
    <tr><td class="k">提交时间</td><td class="v">2026年12月8日</td></tr>
    <tr><td class="k">仓库地址</td><td class="v" style="font-size:11px;border-bottom:none;word-break:break-all;">https://github.com/whisper-xdd/project2-visualization</td></tr>
  </table>
  <div class="footer-cover">教务处制</div>
</div>

<!-- ===== 正文 ===== -->
<div class="page-break"></div>

<h2>Objectives</h2>
<p>本项目使用 Matplotlib 对在 Iris 数据集上训练的分类器进行可视化，目标有四：</p>
<ol class="tight">
  <li><b>Task 1</b>：在二维花瓣特征空间中比较逻辑回归与随机森林的预测区域与类别概率；</li>
  <li><b>Task 2</b>：在三维特征空间中绘制二元分类器的决策边界平面；</li>
  <li><b>Task 3</b>：在同一三维空间中展示 P(virginica) 概率的分布；</li>
  <li><b>Task 4</b>：给出一个扩展——用已保存的训练状态回放决策区域的演化。</li>
</ol>
<p>评分构成为代码 30 分 + 报告 70 分。本报告说明任务与方法、可复现性、结果与证据以及分析与反思，并明确本人贡献。项目代码仓库：<code>https://github.com/whisper-xdd/project2-visualization</code>（public，向助教与老师开放）。</p>

<h2>Overview</h2>
<p>实验采用“拟合与绘图分离”的方法：<code>main.py</code> 负责数据加载、划分与模型拟合，<code>tasks.py</code> 实现绘图函数，<code>extension.py</code> 加载已保存权重做回放。环境与复现要点如下。</p>
<ol class="tight">
  <li><b>Spot 1 — 环境</b>：Python 3.13，numpy 2.3.5，matplotlib 3.10.6，scikit-learn 1.7.2，Pillow 12.0.0。运行 <code>python -m pip install -r requirements.txt</code>、<code>python main.py --completed</code>、<code>python extension.py</code>。</li>
  <li><b>Spot 2 — 数据设置</b>：数据取自 <code>sklearn.datasets.load_iris()</code>（150 条，3 类）。Task 1 用花瓣长 x3、花瓣宽 x4（cm），分层划分 105 训练 / 45 验证（random_state=42），StandardScaler 仅在训练集拟合；Task 2/3 用花萼宽 x2、花瓣长 x3、花瓣宽 x4（cm），以 100 条非 setosa 样本按原始单位拟合二元逻辑回归，classes_=[1,2] 对应 versicolor / virginica。</li>
  <li><b>Spot 3 — 扩展数据</b>：<code>data/learning_states.npz</code> 存 301 个 epoch 的权重（2,3）与偏置（3,），作用于标准化后的花瓣特征；<code>extension.py</code> 按 z=(x−μ)/σ 反变换到 cm 单位：W_cm=W/σ，b_cm=b−(μ/σ)W，与 Task 1 共用坐标轴。</li>
</ol>
<div class="figure">{img('logistic_regions.png','72%')}{cap('图 1　逻辑回归在二维花瓣特征空间中的预测区域与观测样本；蓝/橙/绿 = setosa/versicolor/virginica。')}</div>

<h2>Implementations</h2>
<p>图 1 展示了二维决策区域的可视化结果。绘图代码集中在 <code>tasks.py</code>，五个函数职责如下：</p>
<ol class="tight">
  <li><b>Part 1 — Task 1</b>：<code>plot_regions</code> 用 contourf 画三类预测区域并叠加观测散点；<code>plot_probabilities</code> 为每物种画一个概率面板，统一 0–1 色阶并各配 colorbar。</li>
  <li><b>Part 2 — Task 2/3</b>：<code>plot_boundary_3d</code> 由 P=0.5 ⇔ wᵀx+b=0 解出 x4=−(b+w1·x2+w2·x3)/w3 绘制决策平面；<code>plot_probability_3d</code> 用彩色探针网格展示 P(virginica)，色标固定 0–1。</li>
  <li><b>Part 3 — Task 4</b>：<code>draw_frame</code> 用单个 (W,b) 状态渲染二维决策区；<code>extension.py</code> 逐帧回放 301 组已保存状态（不重训），输出六宫格、准确率曲线与 GIF 动画。</li>
</ol>
<p>所有函数只负责绘图，输入由 <code>main.py</code>/<code>extension.py</code> 计算后传入，保证同一模型状态生成同一图。仓库含 README、requirements、data 与全部输出图件，并有 5 次真实提交记录。</p>

<div class="page-break"></div>
<h2>Results</h2>
<p><b>Task 1：二维决策区域与类别概率。</b> 图 1 与图 2 对比两种分类器：逻辑回归区域由直线分割，随机森林呈阶梯状局部边界。二者使用相同划分、坐标与作图范围。验证准确率：逻辑回归 <b class="hl">91.1%</b>（41/45），随机森林 <b class="hl">95.6%</b>（43/45）。图 3、图 4 为各物种概率面板，统一 0–1 色阶；逻辑回归概率平滑过渡，随机森林呈块状台阶。</p>
<div class="figure">{img('forest_regions.png','72%')}{cap('图 2　随机森林决策区域，与图 1 同坐标同范围。')}</div>
<div class="figure">{img('logistic_probabilities.png','90%')}{cap('图 3　逻辑回归三类别概率图（viridis 色阶，colorbar 0–1）。')}</div>
<div class="figure">{img('forest_probabilities.png','90%')}{cap('图 4　随机森林三类别概率图（色阶与色标尺度同上，便于直接对比）。')}</div>

<div class="page-break"></div>
<p><b>Task 2：三维决策边界。</b> 图 5 中灰色平面为 P(virginica)=0.5 的线性决策边界。橙色方块（versicolor）多位于平面下方，绿色三角（virginica）多位于上方，平面形成清晰分隔。</p>
<div class="figure">{img('boundary_3d.png','66%')}{cap('图 5　二元分类器三维决策平面（x2 花萼宽、x3 花瓣长、x4 花瓣宽，单位 cm）。')}</div>
<p><b>Task 3：三维概率分布。</b> 图 6 以彩色探针展示 P(virginica)，色标固定 0–1。红色集中于 x3、x4 较大区域，与 Task 2 平面法向一致。</p>
<div class="figure">{img('probability_3d.png','74%')}{cap('图 6　P(virginica) 三维探针网格，右侧 colorbar 固定 0–1。')}</div>

<div class="page-break"></div>
<p><b>Task 4：状态回放扩展。</b> 图 7 给出 6 个关键 epoch：epoch 0 边界混乱、训练准确率 26.7%；至 epoch 300 决策区稳定，训练/验证准确率达 97.1%/91.1%。图 8 显示前 20 个 epoch 快速上升、约 80 epoch 后趋缓。</p>
<div class="figure">{img('extension_frames.png','96%')}{cap('图 7　六个关键 epoch 的二维决策区域演化（训练集散点，cm 坐标）。')}</div>
<div class="figure">{img('extension_accuracy.png','64%')}{cap('图 8　已保存模型的训练/验证准确率随 epoch 变化，虚线标注关键帧。')}</div>

<div class="page-break"></div>
<h2>Discussion</h2>
<p><b>比较。</b> 随机森林在验证集上比逻辑回归高 4.5 个百分点，源于其能表示非线性阶梯边界；代价是概率面不平滑、可解释性较弱。逻辑回归边界为直线、概率平滑，便于解释，但在类别交叠处误差更高。</p>
<p><b>交叠与错误。</b> 图 1、图 2 中 versicolor 与 virginica 在 x3≈5、x4≈1.8 附近交叠，是留出集错误的主要来源；setosa 与其他两类完全可分。</p>
<p><b>3D 视图一致性。</b> Task 2 的平面与 Task 3 的概率梯度方向一致：花瓣越大、P(virginica) 越高。三维模型用全部 100 条二元样本拟合，二维对比在 45 条留出样本上评估，设置不同，结论不可直接互换。</p>
<p><b>局限与改进。</b> 仅用两/三个特征，未利用全部四个特征；未对随机森林超参数、scaler 与划分种子做敏感性分析。后续可加入交叉验证、混淆矩阵与特征重要性。</p>
<p><b>本人贡献。</b> 独立完成 <code>tasks.py</code> 中全部五个绘图函数（含坐标/单位/色标/3D 视角）、<code>extension.py</code> 状态回放扩展（含标准化到 cm 的系数反变换）、全部图件生成与核验、实验报告撰写；基础数据管线 <code>main.py</code> 与任务说明由课程提供。</p>

<!-- ===== 批阅与成绩评定页 ===== -->
<div class="page-break"></div>
<div class="grade-frame">
  <div class="grade-line">指导教师批阅意见：</div>
  <div style="height:60mm;"></div>
  <div class="grade-line">成绩评定：</div>
  <div style="height:22mm;"></div>
  <div class="sign">
    <div><b>指导教师签字：</b>　　　　　　　　　</div>
    <div><b>年</b>　　　<b>月</b>　　　<b>日</b>　　　</div>
  </div>
  <div style="margin-top:12mm;" class="grade-line">备注：</div>
  <div class="grade-note">
    <b>注：</b>1、报告内的项目或内容设置，可根据实际情况加以调整和补充。<br>
    　　2、教师批改学生实验报告时间应在学生提交实验报告时间后 10 日内。
  </div>
</div>

</body></html>"""

(ROOT / "report.html").write_text(HTML, encoding="utf-8")
print("written:", ROOT / "report.html", "bytes:", len(HTML))
