"""Build an evidence-backed review draft and experiment records; never invent authorship."""
from datetime import datetime, timezone
import hashlib
import json
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
import pandas as pd

from src.data_pipeline import ROOT, OUTPUT_DIR, load_raw, build_governance_table, make_model_data


REPORT_DIR = ROOT / "report"


def main():
    REPORT_DIR.mkdir(exist_ok=True)
    def csv(name):
        return pd.read_csv(OUTPUT_DIR / name)
    def js(name):
        return json.loads((OUTPUT_DIR / name).read_text(encoding="utf-8"))
    metrics = csv("model_metrics.csv")
    rf = metrics.loc[metrics.model.str.startswith("RandomForest")].iloc[0]
    scales = csv("target_scale_cv.csv")
    selection = js("model_selection.json")
    shap_meta = js("shap_metadata.json")
    persistence = js("model_persistence_verification.json")
    rec_check = js("recommendation_verification.json")
    raw = load_raw()
    governance, audit = build_governance_table(raw)
    model_data, _, _ = make_model_data(governance)

    # Start from the supplied template so original styles remain available.
    template = next(ROOT.glob("《*.docx"))
    doc = Document(template)
    body = doc._element.body
    for element in list(body):
        if element.tag != qn("w:sectPr"):
            body.remove(element)
    for section in doc.sections:
        section.top_margin = section.bottom_margin = Cm(2.54)
        section.left_margin = section.right_margin = Cm(3.17)
        section.page_width, section.page_height = Cm(21), Cm(29.7)
        for paragraph in section.header.paragraphs:
            paragraph.text = ""
        section.header.paragraphs[0].text = "广州华商学院\t二手车智能评估与相似车推荐（待审阅稿）"
        for paragraph in section.footer.paragraphs:
            paragraph.text = ""
        footer = section.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        field = OxmlElement("w:fldSimple"); field.set(qn("w:instr"), "PAGE")
        footer._p.append(field)
    for name in ["Normal", "Heading 1", "Heading 2", "Heading 3"]:
        if name not in doc.styles:
            created = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
            created.base_style = doc.styles["Normal"]
            if name.startswith("Heading"):
                outline = OxmlElement("w:outlineLvl")
                outline.set(qn("w:val"), str(int(name[-1])-1))
                created._element.get_or_add_pPr().append(outline)
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "宋体" if name == "Normal" else "黑体")
        style.font.size = Pt({"Normal":12,"Heading 1":16,"Heading 2":14,"Heading 3":12}[name])
        style.paragraph_format.line_spacing = Pt(23)
        style.paragraph_format.first_line_indent = Cm(.85) if name == "Normal" else Cm(0)
    doc.styles["Heading 1"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    md = []
    evidence = []

    def para(text):
        doc.add_paragraph(text)
        md.extend([text, ""])
    def heading(text, level=1):
        doc.add_heading(text, level=level)
        md.extend(["#"*level + " " + text, ""])
    def table(frame, caption):
        para(caption)
        t = doc.add_table(rows=1, cols=len(frame.columns))
        if "Table Grid" in doc.styles:
            t.style = "Table Grid"
        t.autofit = False
        for column in t.columns:
            column.width = Cm(14.66 / len(frame.columns))
        for cell, name in zip(t.rows[0].cells, frame.columns): cell.text = str(name)
        for row in frame.itertuples(index=False, name=None):
            for cell, value in zip(t.add_row().cells, row):
                cell.text = "未提供" if pd.isna(value) else str(round(value,4) if isinstance(value,float) else value)
        for row in t.rows:
            for cell in row.cells:
                cell.width = Cm(14.66 / len(frame.columns))
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.first_line_indent = Cm(0)
                    p.paragraph_format.line_spacing = Pt(15)
                    for run in p.runs: run.font.size = Pt(9)
        md.append("| " + " | ".join(map(str,frame.columns)) + " |")
        md.append("| " + " | ".join(["---"]*len(frame.columns)) + " |")
        for row in frame.itertuples(index=False, name=None):
            md.append("| " + " | ".join("未提供" if pd.isna(v) else str(round(v,4) if isinstance(v,float) else v) for v in row) + " |")
        md.append("")
    def image(filename, caption):
        path = OUTPUT_DIR / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        doc.add_picture(str(path), width=Cm(14.2))
        picture_paragraph = doc.paragraphs[-1]
        picture_paragraph.paragraph_format.line_spacing = 1
        picture_paragraph.paragraph_format.first_line_indent = Cm(0)
        picture_paragraph.paragraph_format.keep_with_next = True
        p = doc.add_paragraph(caption); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        md.extend([f"![{caption}](../outputs/{filename})", ""])
        evidence.append(dict(caption=caption, file=f"outputs/{filename}", sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    def section(title):
        heading(title)
        para("归属待本人确认：本章为 AI 辅助整理的技术与实验材料，不构成本人独立撰写或独立完成的声明。")

    title = "面向输入质量诊断的二手车智能评估与相似车推荐"
    heading("《Python数据分析课程设计》课程设计报告")
    para(title)
    para("AI 辅助实验结果整理稿 · 待本人审阅修改 · 非最终提交版")
    table(pd.DataFrame([
        ["学院", "人工智能学院"], ["专业", "数据科学与大数据技术"],
        ["班级", "待本人填写"], ["学号", "待本人填写"], ["姓名", "待本人填写"],
        ["答辩分组", "待本人填写"], ["任课教师", "王宁"],
    ], columns=["项目","内容"]), "封面信息")
    para("说明：按课程模板整理实验事实和技术章节。摘要、个人背景理解、贡献归属、差异性声明、致谢及人工修改记录须由本人完成。参考文献依据用户提供的已核实清单及既有英文条目整理，具体文献类型按实际著录保留。")
    doc.add_page_break()
    heading("摘要（待本人独立撰写）")
    para(f"写作证据：原始数据 {len(raw):,} 条，去重 {len(governance):,} 条，建模 {len(model_data):,} 条；采用训练集内填补和编码、五种回归模型比较、随机森林 5 折网格搜索、SHAP/置换重要性、KNN 推荐及 SQLite/Streamlit。测试 R²={rf.test_r2:.4f}，MAE={rf.mae_usd:.2f} 美元，RMSE={rf.rmse_usd:.2f} 美元。请本人据此独立概括研究问题、方法、结果与局限，控制在 300 字内。")
    para("关键词：二手车挂牌价格；输入质量；随机森林；SHAP；相似推荐")
    heading("目录")
    p = doc.add_paragraph()
    field = OxmlElement("w:fldSimple"); field.set(qn("w:instr"), 'TOC \\o "1-2" \\h \\z \\u'); p._p.append(field)
    para("在 Word 中按 Ctrl+A、F9 更新目录。目录页码与最终分页需要人工检查。")
    doc.add_page_break()
    section("1 绪论")
    heading("1.1 研究背景与意义", 2)
    para("二手车存在车辆使用情况与属性差异，郑爱萍等[1]将线性回归与神经网络用于交易价格预测，刘畅[2]研究了机器学习在二手车价值评估中的应用，为比较传统回归与非线性模型提供了国内研究线索。本文处理的是教学样本中的挂牌价格预测，不是实际成交价格评估。车辆信息缺失可能影响估价，因此将输入质量诊断与预测表现同时呈现。个人业务背景理解仍待本人独立补写。")
    heading("1.2 国内外研究现状与切入点", 2)
    para("国内二手车估价研究呈现多种方法路线：余娟[3]从数据挖掘角度研究交易价格预测，郑爱萍等[1]比较线性回归与神经网络，刘畅[2]开展机器学习价值评估研究，黄金铭、杜蒙[4]进一步采用 Stacking 集成框架。这些工作提示应在统一数据与指标口径下比较线性、非线性和集成方法，但不能将不同数据集的精度直接视为本实验的性能基准。杨越[5]研究了 LightGBM 二手车价格预测；根据用户核实的阅读摘要，该研究涉及 SHAP 与经验价格区间，本文仅参考其估价解释的方法脉络，不将经验区间当作经过覆盖率校准的置信区间。")
    para("国外研究中，Gegić 等[6]探讨机器学习二手车价格预测，Bukvić 等[7]研究监督学习下的二手车价格预测与分类。结合上述路线，本文选择输入质量诊断、五模型同口径对照、SHAP 与置换重要性双解释作为具体实现重点。未开展穷尽性文献综述，因此不声称既有研究普遍缺乏输入质量分析，也不据此宣称算法原创性。")
    heading("1.3 研究目标与交付物", 2)
    para("目标变量为 price（美元），预先采用美元 MAE 作为交叉验证主指标，R²、RMSE 为辅助指标。课程目标为测试 R²>0.75、训练测试 R² 差<0.1。交付物包含治理表、数据审计、完整 Pipeline、模型文件、解释图、推荐模型、SQLite 数据库、五页应用和运行记录。")
    heading("1.4 报告结构", 2)
    para("第 2—4 章说明技术、数据与治理，第 5—7 章记录回归、归因和推荐，第 8—10 章记录数据库、页面与业务诊断，第 11 章保留贡献核验，第 12 章概括实际结果和局限。")

    section("2 相关技术与理论基础")
    for title2, text in [
        ("2.1 Python 工具栈", "McKinney 的中文专著[8]介绍了 Pandas 数据处理与规整，可作为本项目数据加载、缺失检查和分组统计的工具基础。Pandas/NumPy 处理结构化数据，Matplotlib 输出分析图，scikit-learn 构建预处理和回归模型，joblib 保存对象，SHAP 解释树模型，SQLite 管理数据，Streamlit 展示交互结果。requirements.txt 冻结本轮实跑依赖，runs 下记录实际 Python 路径和版本。"),
        ("2.2 数据治理与特征工程", "郭志懋、周傲英[9]从综述层面讨论数据质量与清洗，为先审计再分析提供方法背景；李郅琴等[10]综述特征选择方法，可用于理解字段筛选与冗余控制。本文具体的中位数/众数填补、折内拟合与消融设置是本实验实现，不能归称为上述文献的特定方案。IQR 区间为 [Q1−1.5×IQR,Q3+1.5×IQR]，仅标记候选异常，业务标记独立判断。One-Hot 使用 drop='first'、handle_unknown='ignore'。"),
        ("2.3 回归与调参", "周志华[11]与李航[12]的专著提供模型评估、决策树、集成学习及交叉验证的基础。随机森林原理参照 Breiman[13]，张雷等[14]的中文应用论文用于辅助理解 Bagging、随机特征子集和变量重要性，不迁移其生态学结论。梯度提升逐步拟合误差的框架参照 Friedman[15]。本文采用线性回归基线、单树、随机森林、梯度提升和 KNN 回归，并只在训练集用相同五折切分比较美元 MAE。"),
        ("2.4 可解释性", "纪守领等[16]从方法与应用层面综述机器学习可解释性，李开平等[17]提供 XGBoost 与 SHAP 的中文应用案例。本文未训练 XGBoost，该文仅用于理解树模型事后解释的应用路径。Tree SHAP 的方法依据为 Lundberg 等[18]，加性核对为 f(x)≈基准值+Σφ；树路径统计基准不是市场成交均价。置换重要性衡量打乱字段后 MAE 的增加，其与 SHAP 含义不同。特征依赖和变量重要性偏差分别参照 Strobl 等[19]、Aas 等[20]，相关字段与缺失指示可能分摊归因。"),
        ("2.5 KNN 相似推荐", "李航[12]介绍 k 近邻基本原理，叶涛等[21]研究改进 k-最近邻回归的软测量建模，为讨论邻域距离与特征权重提供参考；其研究任务不是二手车推荐。本文未采用该文的改进算法或学习权重，而是使用 StandardScaler 与欧氏距离：候选车经过价格 Pipeline 已拟合的填补与编码，再对完整编码矩阵使用训练集拟合的 StandardScaler。NearestNeighbors(n_neighbors=6) 查询后按挂牌 id 排除自身，取前五辆。1/(1+距离) 仅为展示分数，不是概率。"),
        ("2.6 SQLite 与 FTS5", "车辆表以 id 为主键，收藏、浏览记录通过 car_id 关联。普通索引支持品牌、价格与地区查询。FTS5 提供分词匹配，与 LIKE 子串匹配语义不同，性能对比必须同时核对返回集合。"),
        ("2.7 Streamlit", "五种功能通过侧栏导航组织。cache_data 缓存数据，cache_resource 缓存模型和推荐对象；估价使用 reindex 对齐训练字段。页面只加载模型，不在请求时重新训练。"),
    ]:
        heading(title2,2); para(text)

    section("3 需求分析与数据字典")
    heading("3.1 业务问题与指标",2)
    para("依据车辆年份、里程及已提供的类别属性估计教学挂牌价格，并提供相似挂牌对照。估价不是交易建议或价格保证；推荐不使用目标价格作为距离特征。本人具体职责在第 11 章核验后填写。")
    heading("3.2 数据来源与合规性",2)
    para("数据来源依据 data/readme.txt：Austin Reese 的 Craigslist Cars & Trucks 公开数据经课程教学化改编，原始文件 vehicles.csv 为 8,150×15。仅供教学考核，不用于商业用途。manufacturer 与 model 随机独立配对；价格存在大量合成集中取值；地区仅覆盖少量美国城市。未将本地数据上传至第三方训练服务，未进行云部署。")
    heading("3.3 数据字典",2)
    meanings = {"id":"挂牌编号/主键","url":"示例外链，不进模型","region":"地区","price":"挂牌价/美元/目标",
        "year":"车辆年份","manufacturer":"品牌","model":"随机配对车型，不进主模型","condition":"车况",
        "fuel":"燃料","odometer":"里程/英里","transmission":"变速箱","drive":"驱动","size":"尺寸",
        "VIN":"近唯一编号，不编码","image_url":"示例图片链接，不请求"}
    dictionary = []
    for name in raw.columns:
        values = raw[name].dropna()
        example = f"{values.min():g}—{values.max():g}" if pd.api.types.is_numeric_dtype(values) else "、".join(values.astype(str).unique()[:3])
        if name in {"url","image_url","VIN"}: example = str(values.iloc[0])[:32]
        dictionary.append([name, str(raw[name].dtype), example, f"{raw[name].isna().mean()*100:.2f}%", meanings[name]])
    table(pd.DataFrame(dictionary,columns=["字段","类型","范围/示例","缺失率","含义"]),"表 3-1 原始数据字典")
    heading("3.4 派生字段",2)
    para("car_age=2024−year，固定参考年以保持课程数据口径；缺失年份对应缺失车龄。price_iqr_flag、price_business_flag、odometer_error_flag 为不同含义的异常标记；include_in_model 决定是否参与拟合。年均里程只用于消融，在训练折中先填补车龄和里程，再计算 odometer/max(car_age,1)。")

    section("4 数据治理与特征工程")
    heading("4.1 数据质量诊断",2)
    table(pd.DataFrame([
        ["原始层",len(raw),int(raw.duplicated().sum()),"只读归档"],
        ["治理展示层",len(governance),int(governance.duplicated().sum()),"保留所有异常和原始缺失"],
        ["原有 clean_cars.csv",len(pd.read_csv(ROOT/"data/clean_cars.csv")),0,"历史填补产物，不用于评估"],
        ["建模层",len(model_data),0,"排除 9 条低价和 3 条高价，不整行删缺失"],
    ],columns=["层级","记录数","完全重复","用途"]),"表 4-1 记录口径链")
    para(f"原始 size 缺失率为 {raw['size'].isna().mean()*100:.2f}%，超过 40%。治理表保留该字段，主模型不使用，另做训练集消融。原始数据到治理表的缺失率变化主要来自去重，并不是完整填补；进入模型后由训练期预处理器输出可用矩阵。")
    heading("4.2 缺失处理与样本影响",2)
    para(f"直接对主特征整行删除会损失 {model_data[['car_age','odometer','manufacturer','condition','fuel','transmission']].isna().any(axis=1).sum()} 辆建模车辆。数值中位数填补并附缺失指示，类别众数填补，保留 7,988 条建模记录。填充值来自交叉验证训练折，不使用已有全量填补的 data/clean_cars.csv。缺失不等于随机噪声，后续按缺失模式报告误差。")
    heading("4.3 异常判定",2)
    para(f"去重后 Q1={audit['price_iqr_q1']:.2f}、Q3={audit['price_iqr_q3']:.2f} 美元，IQR 上界={audit['price_iqr_upper']:.2f}。3 条 999999 美元挂牌同时触发统计与业务规则；9 条 1 美元挂牌不触发 IQR，依赖业务规则标记。治理层不自动截尾、不改写价格，建模时排除这 12 条。里程达到 9999999 的哨兵记录标记后在模型输入中转为缺失，由训练期填补器处理。")
    heading("4.4 重复记录处理与文件归档",2)
    para("完全重复按整行 drop_duplicates 去除 150 条。outputs/governance_cars.csv 与 outputs/clean_cars.csv 是同一治理层的两个命名，均为 8,000 条并保留缺失；data/clean_cars.csv 是教师提供的 7,991 条历史产物，路径不同，不覆盖。")
    heading("4.5 数值变换与编码",2)
    table(scales.round(4),"表 4-2 训练集五折目标尺度对照（评分统一美元）")
    para("原价与 log1p 方案差距很小，不构成显著差异证据。本次按预定 MAE 最小规则选择原价。log1p 经 TransformedTargetRegressor 在预测时用 expm1 还原，交叉验证评分不在对数尺度计算。")
    image("fig01_price_distribution.png","图 4-1 建模人群的价格分布")
    image("fig02_log_price_distribution.png","图 4-2 log1p 价格分布")
    heading("4.6 派生特征与目标泄漏防范",2)
    para("核心数值特征为车龄、里程；核心类别为品牌、车况、燃料、变速箱。未采用价格/车龄比，它使用目标 price，会直接泄漏。未主观构造品牌档次，避免把教学数据解释为真实品牌分级。年均里程、地区/驱动、model 和 size 分别做消融，未预设加入更多字段必然改善。")
    heading("4.7 特征选择与消融",2)
    table(csv("feature_ablation_cv.csv")[["feature_set","cv_mae_usd_mean","cv_mae_usd_std"]].round(3),"表 4-3 相同随机森林参数下的训练集消融")
    para("特征取舍依据预先定义的业务语义和训练集消融；不在全量数据上用 SelectKBest 挑字段，也不根据测试误差选择扩展组。不同特征组复用同一随机划分与五折。核心组与部分扩展组差距很小，只作当前配置下的描述。")
    image("fig08_numeric_correlation.png","图 4-3 数值字段相关性（探索性，不参与全量预筛选）")

    section("5 回归模型构建与超参数调优")
    heading("5.1 候选模型与公平性",2)
    para("比较 LinearRegression、DecisionTreeRegressor、RandomForestRegressor、GradientBoostingRegressor、KNeighborsRegressor。全部采用同一特征列、80:20 划分、目标尺度及克隆的相同预处理结构；随机森林调参，其他四个模型固定参数，因此比较的是配置，不证明算法普遍优越。")
    heading("5.2 五模型对照",2)
    table(metrics[["model","train_r2","test_r2","mae_usd","rmse_usd","train_test_r2_gap"]].round(4),"表 5-1 五模型测试结果，美元尺度")
    para("线性模型难以完整表达非线性，单棵树训练 R² 接近 1 而测试下降，呈明显过拟合。随机森林与梯度提升结果接近，没有做显著性检验。KNN 回归在当前稀疏类别与数值组合中误差较高；虽然数值已标准化，不能把原因简单说成未标准化。最终保留按预定训练 CV 流程确认的随机森林。")
    image("five_model_comparison.png","图 5-1 五模型性能对比")
    heading("5.3 划分与随机性",2)
    para(f"建模 {len(model_data)} 辆，train_test_split(test_size=0.2,random_state=42) 得训练 {selection['train_rows']} 辆、测试 {selection['test_rows']} 辆。CV 使用 KFold(5,shuffle=True,random_state=42)。测试集在交互开发中已多次查看，现有误差分组用于描述诊断，不视为从未触碰的外部验证。若继续据此改模型，应增加独立验证数据。")
    heading("5.4 参数搜索",2)
    table(pd.DataFrame([[key,str(values),selection['best_params'][key]] for key,values in selection['parameter_grid'].items()],columns=["参数","候选值","最优值"]),"表 5-2 最终冻结网格")
    para(f"本轮 {selection['final_grid_cv_fits']//5} 组 × 5 折={selection['final_grid_cv_fits']} 次 CV 拟合，另有一次最优参数全训练集 refit。美元 CV MAE={selection['best_cv_mae_usd']:.3f}。边界检查={selection['best_params_on_grid_boundary']}。不将旧元数据误记的 115、460 等值作为本轮训练次数。")
    heading("5.5 残差与误差诊断",2)
    para(f"随机森林测试 R²={rf.test_r2:.4f}，MAE={rf.mae_usd:.2f} 美元，RMSE={rf.rmse_usd:.2f} 美元，训练测试 R² 差={rf.train_test_r2_gap:.4f}。RMSE 大于 MAE，提示存在较大单车误差；不能把 MAE 解释为每辆车都误差相同。")
    image("residual_diagnostics.png","图 5-2 测试集残差与分布")
    table(csv("price_segment_errors.csv")[["price_group","sample_count","mae_usd","mean_residual_usd"]].round(2),"表 5-3 价格段误差（残差=实际−预测）")
    image("price_segment_mae.png","图 5-3 不同价格段 MAE")
    heading("5.6 持久化与复现",2)
    para(f"joblib 保存完整 Pipeline 并重新加载，十辆测试样本预测最大差={persistence['max_prediction_error']:.12g}，通过 <10⁻⁸ 检查。模型文件 rf_model.pkl、依赖冻结 requirements.txt、运行目录 environment.json 和 execution.log 一起保存。不得加载来源不明的 pickle/joblib。")

    section("6 模型可解释性分析")
    heading("6.1 全局与单车归因",2)
    para(f"固定从测试集随机抽取 {shap_meta['sample_size']} 辆车，使用 TreeExplainer 的 tree_path_dependent 模式。模型输出尺度={shap_meta['explanation_output_scale']}，最大加性误差={shap_meta['max_additivity_error']:.12g}。单车 #{shap_meta['query_vehicle_id']} 的解释基准={shap_meta['base_value']:.2f}，模型输出={shap_meta['first_prediction_model_scale']:.2f}；缺失类别的贡献对应填补后的编码，不代表真实车况。")
    image("shap_global_bar.png","图 6-1 编码特征的 SHAP 全局重要性")
    image("shap_global_summary.png","图 6-2 SHAP 样本分布")
    image("shap_single_vehicle.png","图 6-3 单车 SHAP 瀑布图")
    para("同时保存 outputs/shap_single_force.html，可在浏览器查看交互 force 图。单车瀑布图不展示经过标准化的输入值，避免把标准分数误读成真实里程。")
    heading("6.2 置换重要性对照",2)
    table(csv("shap_permutation_comparison.csv").round(2),"表 6-1 同一批解释样本的 SHAP/置换重要性")
    para("先对每辆车将同一字段的 One-Hot 及缺失指示贡献求和，再取平均绝对值；不能将各编码列平均绝对值简单相加当作同一口径。置换重要性重复 10 次，以负 MAE 评分，正值表示打乱后误差增大。100 辆的抽样诊断不替代完整测试集评估。")
    image("shap_permutation_comparison.png","图 6-4 SHAP 与置换重要性对照")
    heading("6.3 解释边界",2)
    para("车龄与里程排名靠前，但归因不是因果。相关字段、合成价格下限和插补影响解释。重要性接近零或略负，不足以断言字段在真实市场无用。随机配对的 model 不支持真实车型优劣结论。")

    section("7 KNN 相似车推荐与业务适配")
    heading("7.1 标准化、持久化与自身排除",2)
    para("复用价格模型的训练期预处理；另在训练集编码矩阵上拟合 StandardScaler，使数值与类别编码均进入标准化空间。候选库为全部合规挂牌，只用于查找已知车辆，并非推荐泛化评估。检索六辆，按唯一挂牌编号剔除查询车后取五辆；推荐包保存预处理器、缩放器、近邻器、列顺序和候选库。")
    heading("7.2 推荐示例",2)
    recs = csv("recommendation_example.csv")
    table(recs[["id","manufacturer","car_age","odometer","price","distance","price_difference_usd"]].round(3),"表 7-1 查询挂牌 5057414495 的 Top-5 相似挂牌")
    para(f"持久化后编号一致={rec_check['top5_ids_match']}，最大距离差={rec_check['max_distance_error']:.12g}，已排除查询车={rec_check['query_vehicle_excluded']}。价格仅用于事后比较，不参与近邻距离。model 不参与检索，原始缺失属性的差异保留为缺失。")
    image("recommendation_price_comparison.png","图 7-1 查询车与相似挂牌价格对比")
    heading("7.3 推荐建议",2)
    para("检索结果是教学属性空间中的相似挂牌，不是同款车或最佳购买建议。类别众数填补可能使实际未知的属性看起来相同，应提示缺失并人工核实。距离转换分数不表示成交概率或质量评分。")

    section("8 SQLite 持久化与 FTS5 全文检索")
    heading("8.1 表结构与完整性",2)
    para("cars.id 为 INTEGER PRIMARY KEY；favorites 和 browsing_history 以自增 id 为主键，以 car_id 外键关联 cars。创建品牌、价格、地区索引。每个写入连接启用 PRAGMA foreign_keys=ON。建库采用 INSERT…ON CONFLICT DO UPDATE，避免 to_sql(replace) 删除主键或破坏收藏记录。")
    heading("8.2 CTE 与窗口函数",2)
    para("WITH ranked AS (SELECT id,manufacturer,price,ROW_NUMBER() OVER (PARTITION BY manufacturer ORDER BY price,id) AS rn FROM cars WHERE include_in_model=1) SELECT * FROM ranked WHERE rn<=2。使用 id 打破同价并列，每品牌最多两辆。RANK 允许并列，价格集中在 1500 时可能返回远超两辆；GROUP BY 求最小价仅保留汇总，不等价于完整行排名。")
    table(csv("lowest_price_by_brand.csv")[["id","manufacturer","price","price_rank"]].head(8),"表 8-1 窗口查询结果节选（完整 CSV 见 outputs）")
    heading("8.3 FTS5 与 LIKE 性能",2)
    table(csv("fts5_benchmark.csv").round(4),"表 8-2 三字段检索，预热一次、重复 50 次的计时")
    para("两种查询均限定 manufacturer、condition、fuel，并比较 id 集合。LIKE 为子串匹配，FTS5 为分词匹配，本次固定关键词相同不代表任意词语语义等价。计时在同机热缓存下顺序测量，不视为可推广的数据库性能基准。FTS rowid 映射 cars.id，支持检索结果关联。")

    section("9 Streamlit 交互式应用开发")
    heading("9.1 页面与信息架构",2)
    table(pd.DataFrame([
        ["首页总览","数据指标、市场分布、模型对照与解释图"], ["车源搜索","地区/品牌/预算组合筛选、卡片和 CSV 下载"],
        ["车辆详情","属性、缺失提示、收藏和浏览写入"], ["智能估价","输入表单、训练列对齐、估价面板"],
        ["相似车推荐","加载持久化推荐器、卡片和差异表"],
    ],columns=["页面","功能"]),"表 9-1 五页职责")
    heading("9.2 缓存与交互验证",2)
    para("cache_data 缓存治理数据，cache_resource 缓存价格 Pipeline 和推荐包。页面推荐模型与 Notebook、源码共用相同持久化对象。Streamlit AppTest 验证首页指标、组合筛选、低价/空结果、估价与直接预测一致，以及 Top-5 自身排除和示例距离一致。收藏/浏览实际触发回调后重建库，验证保留并清理测试行。")
    heading("9.3 本地呈现与部署",2)
    para("运行 python -m streamlit run app.py，浏览器访问终端给出的本地地址。页面使用 AutoScope 青绿/深色侧栏主题、指标卡片与图表。当前交付为本地可运行版本，未声称已经 Streamlit Cloud 部署；演示视频尚未录制。现存预览图仅作界面佐证，不属于本轮模型训练输出。")
    for name, caption in [("preview_overview.png","图 9-1 首页界面（已有浏览器预览）"), ("preview_valuation.png","图 9-2 估价界面（已有浏览器预览）")]:
        if (OUTPUT_DIR/name).exists(): image(name,caption)

    section("10 可视化成果与业务洞察")
    heading("10.1 图表组织",2)
    para("图表覆盖价格与对数分布、车况、车龄、里程、地区、价格集中、相关性、五模型、残差、分价位误差、缺失误差、SHAP 和推荐比较。Matplotlib 图含标题、坐标、单位；Word 图注按章节编号，图文指标由同一批 CSV/JSON 自动生成。")
    heading("10.2 输入质量与业务建议",2)
    missing = csv("missing_feature_errors.csv")
    table(missing[["missing_group","sample_count","mae_usd","rmse_usd"]].round(2),"表 10-1 关键信息缺失与误差")
    image("missing_feature_mae.png","图 10-1 车龄/里程缺失模式的测试 MAE")
    para("输入完整组与缺失组的误差差别支持优先补齐年份和里程的操作建议。两者均缺组样本很少，需要人工核查，不据此发布置信区间。按真实价格段分层后仍观察到缺失组误差较大，但这只是关联诊断，没有随机缺失试验或因果识别。")
    within = csv("missing_errors_within_price_segments.csv")
    table(within[["price_group","key_feature_missing_group","sample_count","mae_usd","small_sample"]].round(2),"表 10-2 同价位缺失诊断；n<30 仅描述")
    para("定价方面，高价段平均低估，不应将模型价直接作为收购上限。运营方面，录入时优先核对年份和英里单位；缺失严重时转人工核查。库存方面，使用相似挂牌列表作为属性对照，不依据随机车型字段作库存级别建议。上述建议仅适用于教学流程展示。")
    heading("10.3 不确定性与评估局限",2)
    para(f"建模价格偏度={model_data.price.skew():.3f}，price=1500 的样本占 {model_data.price.eq(1500).mean()*100:.2f}%。地板集中和缺失信息限制解释。数据地区数量={raw.region.nunique()}，无可靠成交日期支持时间外验证；2024 车龄口径不代表当前市场。调参主指标使用 MAE，测试集曾被查看，模型和消融结果不应宣称具备外部泛化保证。")

    section("11 项目分工与独立贡献说明")
    for sub in ["11.1 合作完成部分", "11.2 本人独立完成部分", "11.3 差异性与独立性声明"]:
        heading(sub,2)
        para("待本人逐项填写并核实：任务、来源、共同承担人、本人操作、修改、代码/章节证据和归属。不能将 AI 提供的代码或本整理稿自动登记为本人独立完成；与组员差异不作推测。")
    table(pd.DataFrame([["待本人登记"]*6],columns=["任务","来源/共同承担人","本人操作","人工修改","证据文件","归属"]),"表 11-1 贡献登记待填表")
    para("学生签字：____________  日期：____________（本人确认后签署）")

    section("12 结论与展望")
    heading("12.1 已验证结果",2)
    para(f"本轮从 8,150 条原始数据生成 8,000 条带标记治理数据和 7,988 条建模样本。随机森林测试 R²={rf.test_r2:.4f}>0.75，训练测试差={rf.train_test_r2_gap:.4f}<0.1。模型持久化、SHAP 加性、推荐持久化和页面数据库写入验证通过。已实现完整本地交付，并整理 14 篇中文与 7 篇英文参考文献；个人签署内容和演示录屏尚未完成，文献类型与课程期刊数量口径仍需核对，不能标记全部课程要求已满足。")
    heading("12.2 后续工作",2)
    para("使用真实品牌—车型关系、更多地区和带日期的成交数据开展新的独立验证；在训练数据内评估缺失处理策略和推荐特征权重；若需要价格区间，应独立校准并验证覆盖率。当前不以反复查看测试集提高指标为后续目标。")

    heading("参考文献")
    references = [
        "[1] 郑爱萍, 李彬彬, 郭传好. 基于线性回归和神经网络模型的二手车交易价格预测分析[J]. 智能计算机与应用, 2023, 13(9): 103-110.",
        "[2] 刘畅. 基于机器学习的二手车价值评估研究[D]. 重庆: 重庆大学, 2021.",
        "[3] 余娟. 基于数据挖掘技术对二手车交易价格的预测[D]. 北京: 中国地质大学（北京）, 2022.",
        "[4] 黄金铭, 杜蒙. 基于 Stacking 集成学习构建二手车价格预测模型[J]. 中国科技信息, 2023(14): 88-89.",
        "[5] 杨越. 基于 LightGBM 模型的二手车价格预测研究[J]. 统计学与应用, 2026, 15(3): 153-164. DOI:10.12677/sa.2026.153064.",
        "[6] GEGIC E, ISAKOVIC B, KECO D, et al. Car price prediction using machine learning techniques[J]. TEM Journal, 2019, 8(1): 113-118. DOI:10.18421/TEM81-16.",
        "[7] BUKVIĆ L, PAŠAGIĆ ŠKRINJAR J, FRATROVIĆ T, et al. Price prediction and classification of used-vehicles using supervised machine learning[J]. Sustainability, 2022, 14(24): 17034. DOI:10.3390/su142417034.",
        "[8] MCKINNEY W. 利用 Python 进行数据分析: 原书第3版[M]. 北京: 机械工业出版社, 2023.",
        "[9] 郭志懋, 周傲英. 数据质量和数据清洗研究综述[J]. 软件学报, 2002, 13(11): 2076-2082.",
        "[10] 李郅琴, 杜建强, 聂斌, 等. 特征选择方法综述[J]. 计算机工程与应用, 2019, 55(24): 10-19. DOI:10.3778/j.issn.1002-8331.1909-0066.",
        "[11] 周志华. 机器学习[M]. 北京: 清华大学出版社, 2016.",
        "[12] 李航. 统计学习方法[M]. 2版. 北京: 清华大学出版社, 2019.",
        "[13] BREIMAN L. Random forests[J]. Machine Learning, 2001, 45(1): 5-32. DOI:10.1023/A:1010933404324.",
        "[14] 张雷, 王琳琳, 张旭东, 等. 随机森林算法基本思想及其在生态学中的应用——以云南松分布模拟为例[J]. 生态学报, 2014, 34(3): 650-659.",
        "[15] FRIEDMAN J H. Greedy function approximation: A gradient boosting machine[J]. The Annals of Statistics, 2001, 29(5): 1189-1232. DOI:10.1214/aos/1013203451.",
        "[16] 纪守领, 李进锋, 杜天宇, 等. 机器学习模型可解释性方法、应用与安全研究综述[J]. 计算机研究与发展, 2019, 56(10): 2071-2096. DOI:10.7544/issn1000-1239.2019.20190540.",
        "[17] 李开平, 张凤丽, 黄祖广, 等. 基于 XGBoost 与 SHAP 分析的可解释性故障诊断方法研究[J]. 制造技术与机床, 2025(6): 199-208. DOI:10.19287/j.mtmt.1005-2402.2025.06.023.",
        "[18] LUNDBERG S M, ERION G, CHEN H, et al. From local explanations to global understanding with explainable AI for trees[J]. Nature Machine Intelligence, 2020, 2: 56-67. DOI:10.1038/s42256-019-0138-9.",
        "[19] STROBL C, BOULESTEIX A L, KNEIB T, et al. Conditional variable importance for random forests[J]. BMC Bioinformatics, 2008, 9: 307. DOI:10.1186/1471-2105-9-307.",
        "[20] AAS K, JULLUM M, LØLAND A. Explaining individual predictions when features are dependent: More accurate approximations to Shapley values[J]. Artificial Intelligence, 2021, 298: 103502. DOI:10.1016/j.artint.2021.103502.",
        "[21] 叶涛, 朱学峰, 李向阳, 等. 基于改进 k-最近邻回归算法的软测量建模[J]. 自动化学报, 2007, 33(9): 996-999. DOI:10.1360/aas-007-0996.",
    ]
    narrative = "\n".join(md)
    first_appearances = list(dict.fromkeys(int(n) for n in re.findall(r"\[(\d+)\]", narrative)))
    assert first_appearances == list(range(1, 22)), first_appearances
    english_ids = {6, 7, 13, 15, 18, 19, 20}
    citation_check = dict(total=21, chinese_language=14, english_language=7, chinese_journal_articles=9,
        chinese_dissertations=2, chinese_books=3, all_cited_in_body=True, first_appearance_order=first_appearances,
        chinese_metadata_source="user-supplied verified list; not independently reverified in this update",
        added_english_doi="10.3390/su142417034", added_english_source="Crossref DOI metadata",
        journal_requirement_caveat="14 Chinese-language references include only 9 journal articles; cannot claim 13 Chinese journal articles")
    (REPORT_DIR / "citation_verification.json").write_text(json.dumps(citation_check, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame([dict(number=i,language="en" if i in english_ids else "zh",
        document_type=re.search(r"\[([JDM])\]", ref).group(1), citation=ref)
        for i,ref in enumerate(references,1)]).to_csv(REPORT_DIR / "references.csv", index=False, encoding="utf-8-sig")
    for ref in references: para(ref)
    para("著录说明：共 21 条，中文 14 条、英文 7 条，按正文首次出现顺序编号。中文条目及阅读要点由用户提供并声明已核实，本次未独立重复核验全文；英文条目来自前期核验，新增 Bukvić 等的条目已用 Crossref DOI 元数据核对。中文清单含 9 篇期刊论文、2 篇学位论文、3 部专著；若课程严格要求中文期刊论文不少于 13 篇，仍需补充至少 4 篇中文期刊论文，不能将 [D]/[M] 计入 [J]。McKinney 中文版译者未补写，两个无卷号期刊未虚构卷号。")

    heading("附录 A 可复现源码索引")
    sources = ["run_project.py","src/data_pipeline.py","src/train_model.py","src/analyze_errors.py","src/explain_model.py",
               "src/build_recommendations.py","src/build_database.py","app.py","src/verify_app.py","src/verify_database_actions.py"]
    table(pd.DataFrame([[name,hashlib.sha256((ROOT/name).read_bytes()).hexdigest()[:16]] for name in sources],columns=["源码文件","SHA256 前16位"]),"表 A-1 本轮源码索引")
    para("完整代码另见同目录《核心代码附录.docx》及项目源码，以实际文件为准；不将截图替代可运行代码。")
    heading("附录 B AI 工具使用登记")
    para("已在 AI_LOG.md 按本对话实际阶段整理 AI 协助和用户已反馈的运行核对。模型精确版本、访问时间、人工理解/修改、采纳比例及时间戳截图由本人核实补充；不自动填满七条虚构记录。")
    heading("附录 C 证据文件清单")
    table(pd.DataFrame([["数据审计","outputs/data_audit.json"],["网格搜索","outputs/grid_search_results.csv"],
        ["模型持久化","outputs/model_persistence_verification.json"],["SHAP 加性","outputs/shap_metadata.json"],
        ["推荐复现","outputs/recommendation_verification.json"],["页面功能","outputs/app_verification.json"],
        ["收藏浏览","outputs/database_actions_verification.json"],["整轮日志","runs/<本轮UTC时间>/execution.log"]],columns=["证据","路径"]),"表 C-1 可核验记录")
    heading("致谢（待本人独立撰写）")
    para("请本人依据真实帮助与学习经历填写。")

    report_path = REPORT_DIR / "课程设计报告_实验结果整理稿.docx"
    doc.save(report_path)
    (REPORT_DIR / "课程设计报告_实验结果整理稿.md").write_text("\n".join(md),encoding="utf-8")
    (REPORT_DIR / "figure_manifest.json").write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding="utf-8")
    appendix = Document()
    appendix.add_heading("核心代码附录（AI 辅助实现，待本人审阅）",0)
    for name in sources:
        appendix.add_heading(name,1)
        for line in (ROOT/name).read_text(encoding="utf-8").splitlines():
            p = appendix.add_paragraph(line)
            p.paragraph_format.space_after=Pt(0)
            p.paragraph_format.line_spacing=1
            for run in p.runs: run.font.name="Consolas"; run.font.size=Pt(8)
    appendix.save(REPORT_DIR / "核心代码附录.docx")

    checks = {name:js(name) for name in ["model_persistence_verification.json","shap_metadata.json",
              "recommendation_verification.json","app_verification.json","database_actions_verification.json"]}
    ledger = {"generated_utc":datetime.now(timezone.utc).isoformat(),"data":audit,"model_selection":selection,
              "models":metrics.to_dict(orient="records"),"verification":checks,
              "references":citation_check,
              "limitations":["test set inspected repeatedly during development","personal authorship not completed; only 9 Chinese journal articles among 14 Chinese-language references",
                             "browser previews from a previous UI check; no new recording"]}
    (OUTPUT_DIR / "experiment_summary.json").write_text(json.dumps(ledger,ensure_ascii=False,indent=2),encoding="utf-8")
    record = ["# 实验与验证记录", "", "本文件由程序读取实际 CSV/JSON 生成。完整环境与步骤日志见 runs 最新目录。", "",
        f"- 原始 {len(raw)} → 去重 {len(governance)} → 建模 {len(model_data)}。",
        f"- 冻结网格 {selection['final_grid_cv_fits']} 次 CV 拟合；边界最优：{selection['best_params_on_grid_boundary']}。",
        f"- 随机森林 R²={rf.test_r2:.6f}，MAE=${rf.mae_usd:.2f}，RMSE=${rf.rmse_usd:.2f}。",
        f"- 持久化最大误差={persistence['max_prediction_error']:.12g}。",
        f"- SHAP 最大加性误差={shap_meta['max_additivity_error']:.12g}。",
        "- 推荐自身排除、保存加载、页面估价和筛选、收藏浏览保留验证见 experiment_summary.json。",
        "- 测试集在交互开发中曾被多次查看，仅作现有数据划分上的描述性评估。",
        "- FTS5/LIKE 分词与子串语义不同；已限定同样三字段并核对结果集合；同机预热一次、重复50次。",
        "- 本轮没有新增云部署、演示录屏或人工签字记录。", "", "## 待本人完成", "",
        "姓名学号、独立摘要、业务背景、贡献归属、组员差异、致谢、人工修改与采纳比例、时间戳截图。",
        "参考文献已整理21条（14中文+7英文）并逐项正文引用；中文包含9篇期刊、2篇学位论文和3部专著，如按中文期刊不少于13篇，仍差4篇期刊。"]
    (ROOT / "EXPERIMENT_RECORD.md").write_text("\n".join(record),encoding="utf-8")
    ai_log = """# AI 使用登记（依据实际会话整理，待本人核实）

工具：OpenAI Codex；访问方式：Codex 桌面会话。精确模型/客户端版本以使用者界面记录为准。
日期依据本会话显示日期，非每条操作的精确时间戳；不伪造截图或采纳比例。

|阶段|AI 协助内容|已知人工操作/反馈|待本人补充|
|---|---|---|---|
|资料阅读与方向|读取课程材料，检索公开项目与书目线索|用户审阅并提出三层数据和泄漏防范方案|实际使用日期、修改说明|
|数据与建模代码|实现审计、训练折内预处理、参数搜索|用户逐单元运行，反馈记录数与模型持久化结果|理解与修正内容、采纳比例|
|SHAP|给出全局、局部归因和加性核对代码|用户反馈100辆样本、加性通过和重要性表|时间戳截图、本人解释|
|置换重要性|生成10次重复与字段归并对照代码|用户反馈排序和误差数值|人工理解与采纳情况|
|推荐模块|生成标准化近邻和保存加载代码|用户反馈Top-5及编号/距离一致性通过|本人修改与证据|
|误差分析|生成分价位及缺失模式诊断代码|用户反馈分组表和样本量|本人结论与局限理解|
|数据库与应用|修复主键、外键、初始化，执行页面回调验证|用户运行迁移与建库验证；后续由AI自动测试|区分本人操作与AI执行|
|界面整理|按用户请求改进五页布局并生成浏览器预览|用户授权改进，尚无人工验收签署|本人审阅与调整|
|复现和报告材料|整合统一入口、依赖、实跑日志、技术结果整理稿|由AI执行，不登记为本人独立撰写|本人逐段审阅、改写、贡献署名|

报告正文及代码有 AI 辅助，不能直接登记为本人独立创作。人工采纳比例、时间截图和签名由本人核实后填写。
"""
    ai_path=ROOT/"AI_LOG.md"
    if not ai_path.exists(): ai_path.write_text(ai_log,encoding="utf-8")
    # Structural verification of the actual generated document.
    verified = Document(report_path)
    assert len(verified.inline_shapes) >= 8
    assert len(verified.tables) >= 10
    assert f"{rf.test_r2:.4f}" in "\n".join(p.text for p in verified.paragraphs)
    report_check = dict(paragraphs=len(verified.paragraphs),tables=len(verified.tables),embedded_figures=len(verified.inline_shapes),
        numerical_evidence_checked=True, word_pagination_rendered=False, citations=citation_check,
        status="AI-assisted evidence draft; personal text pending; Chinese journal count caveat recorded")
    (REPORT_DIR/"report_verification.json").write_text(json.dumps(report_check,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Built review draft, code appendix, experiment record and evidence manifest:",report_path,flush=True)


if __name__ == "__main__":
    main()
