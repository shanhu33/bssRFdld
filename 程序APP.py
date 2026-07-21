import streamlit as st
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# 加载保存的 Random Forest 模型
# 确保你的目录下有 'Random Forest.pkl' 文件
model = joblib.load('Random Forest.pkl')

# 特征范围定义（根据您提供的信息）
feature_ranges = {
    "母亲学历": {
        "type": "categorical",
        "options": [0, 1, 2, 3, 4, 5, 6],
        "default": 2,
        "label_map": {
            0: "文盲",
            1: "小学",
            2: "初中",
            3: "高中/中专",
            4: "大专",
            5: "本科",
            6: "研究生及以上"
        },
        "description": "0:文盲, 1:小学, 2:初中, 3:高中/中专, 4:大专, 5:本科, 6:研究生及以上"
    },
    "妊娠末期胎心": {
        "type": "numerical",
        "min": 100,
        "max": 180,
        "default": 140,
        "unit": "次/分",
        "description": "正常范围110-160次/分"
    },
    "胎儿性别": {
        "type": "categorical",
        "options": [1, 2],
        "default": 1,
        "label_map": {1: "女", 2: "男"},
        "description": "1:女, 2:男"
    },
    "妊娠孕次": {
        "type": "numerical",
        "min": 1,
        "max": 20,
        "default": 2,
        "unit": "次",
        "description": "含本次妊娠的怀孕总次数，初产妇为1"
    }
}

# Streamlit 界面
st.title("预测模型 with SHAP Visualization")

# 动态生成输入项
st.header("请输入以下特征值：")
feature_values = []
feature_names = list(feature_ranges.keys())

for feature, properties in feature_ranges.items():
    if properties["type"] == "numerical":
        # 显示带单位的数值输入
        label = f"{feature} ({properties['min']} - {properties['max']} {properties.get('unit', '')})"
        value = st.number_input(
            label=label,
            min_value=float(properties["min"]),
            max_value=float(properties["max"]),
            value=float(properties["default"]),
            help=properties.get("description", "")
        )
    elif properties["type"] == "categorical":
        # 显示带标签的分类选择
        options = properties["options"]
        label_map = properties.get("label_map", {})
        # 创建显示标签列表
        display_options = [f"{opt} ({label_map.get(opt, opt)})" for opt in options]
        selected_display = st.selectbox(
            label=f"{feature}",
            options=display_options,
            help=properties.get("description", "")
        )
        # 提取实际数值
        value = options[display_options.index(selected_display)]
    feature_values.append(value)

# 转换为模型输入格式
features = np.array([feature_values])

# 预测与 SHAP 可视化
if st.button("预测"):
    # 模型预测
    predicted_class = model.predict(features)[0]
    predicted_proba = model.predict_proba(features)[0]

    # 提取预测的类别概率
    probability = predicted_proba[predicted_class] * 100

    # 显示预测结果
    # 根据预测结果设置不同的显示颜色
    if predicted_class == 1:
        result_text = f"⚠️ 基于当前特征值，预测结果为阳性，概率为 {probability:.2f}%"
        color = 'red'
    else:
        result_text = f"✅ 基于当前特征值，预测结果为阴性，概率为 {100-probability:.2f}%"
        color = 'green'
    
    # 显示预测结果
    st.markdown(f"<h3 style='color:{color};'>{result_text}</h3>", unsafe_allow_html=True)
    
    # 显示详细信息
    with st.expander("查看详细预测信息"):
        st.write(f"预测类别: {'阳性' if predicted_class == 1 else '阴性'}")
        st.write(f"阳性概率: {predicted_proba[1]*100:.2f}%")
        st.write(f"阴性概率: {predicted_proba[0]*100:.2f}%")

    # 计算 SHAP 值
    # 1. 构造 DataFrame 以保留特征名称
    X_df = pd.DataFrame([feature_values], columns=feature_names)
    
    # 2. 初始化 Explainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_df)

    # 3. 适配随机森林的输出格式
    # 随机森林二分类通常返回列表，包含两个类的SHAP值
    if isinstance(shap_values, list):
        shap_val_to_plot = shap_values[predicted_class]
        base_value = explainer.expected_value[predicted_class]
    else:
        # 某些情况可能返回单个数组
        shap_val_to_plot = shap_values
        base_value = explainer.expected_value

    # 4. 生成 SHAP 图 - 使用新版API
    try:
        st.subheader("📊 SHAP特征贡献图")
        
        # 方法1：使用新版 force_plot
        try:
            # 新版SHAP API
            shap.initjs()
            
            # 创建Explanation对象
            exp = shap.Explanation(
                values=shap_val_to_plot[0] if len(shap_val_to_plot.shape) > 1 else shap_val_to_plot,
                base_values=base_value,
                data=X_df.values[0],
                feature_names=feature_names
            )
            
            # 使用新版 force_plot
            fig = plt.figure(figsize=(12, 3))
            shap.force_plot(base_value, 
                           shap_val_to_plot[0] if len(shap_val_to_plot.shape) > 1 else shap_val_to_plot,
                           X_df, 
                           matplotlib=True, 
                           show=False)
            plt.title(f'SHAP力图 - 预测类别: {"阳性" if predicted_class == 1 else "阴性"}')
            plt.tight_layout()
            plt.savefig("shap_force_plot.png", bbox_inches='tight', dpi=300, facecolor='white')
            st.image("shap_force_plot.png")
            
        except Exception as e1:
            st.warning(f"使用force_plot失败: {str(e1)}")
            st.info("尝试使用 waterfall_plot...")
            
            # 方法2：使用 waterfall_plot
            try:
                fig, ax = plt.subplots(figsize=(10, 6))
                
                # 创建Explanation对象
                exp = shap.Explanation(
                    values=shap_val_to_plot[0] if len(shap_val_to_plot.shape) > 1 else shap_val_to_plot,
                    base_values=base_value,
                    data=X_df.values[0],
                    feature_names=feature_names
                )
                
                # 绘制waterfall图
                shap.waterfall_plot(exp, show=False, max_display=10)
                plt.title(f'SHAP Waterfall图 - 预测类别: {"阳性" if predicted_class == 1 else "阴性"}')
                plt.tight_layout()
                plt.savefig("shap_waterfall_plot.png", bbox_inches='tight', dpi=300, facecolor='white')
                st.image("shap_waterfall_plot.png")
                
            except Exception as e2:
                st.warning(f"使用waterfall_plot失败: {str(e2)}")
                st.info("尝试使用条形图展示SHAP值...")
                
                # 方法3：使用条形图（最兼容）
                try:
                    shap_vals = shap_val_to_plot[0] if len(shap_val_to_plot.shape) > 1 else shap_val_to_plot
                    
                    fig, ax = plt.subplots(figsize=(10, 6))
                    colors = ['red' if v > 0 else 'blue' for v in shap_vals]
                    bars = ax.barh(feature_names, shap_vals, color=colors)
                    
                    # 添加数值标签
                    for i, (bar, val) in enumerate(zip(bars, shap_vals)):
                        ax.text(val, bar.get_y() + bar.get_height()/2, 
                               f'{val:.3f}', 
                               ha='left' if val > 0 else 'right', 
                               va='center')
                    
                    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
                    ax.set_xlabel('SHAP值 (正=增加预测概率，负=降低预测概率)')
                    ax.set_title(f'SHAP特征重要性 - 预测类别: {"阳性" if predicted_class == 1 else "阴性"}')
                    plt.tight_layout()
                    plt.savefig("shap_bar_plot.png", bbox_inches='tight', dpi=300, facecolor='white')
                    st.image("shap_bar_plot.png")
                    
                except Exception as e3:
                    st.error(f"所有SHAP可视化方法都失败了: {str(e3)}")
        
        # 显示SHAP值的详细解释
        with st.expander("查看SHAP值详细解释"):
            st.write("**SHAP值说明：** 正值表示该特征增加了预测概率，负值表示降低了预测概率")
            
            # 创建特征重要性表格
            shap_vals = shap_val_to_plot[0] if len(shap_val_to_plot.shape) > 1 else shap_val_to_plot
            shap_df = pd.DataFrame({
                '特征': feature_names,
                'SHAP值': shap_vals,
                '影响方向': ['增加风险' if v > 0 else '降低风险' for v in shap_vals]
            })
            shap_df['绝对值'] = shap_df['SHAP值'].abs()
            shap_df = shap_df.sort_values('绝对值', ascending=False)
            
            # 美化显示
            st.dataframe(shap_df.style.background_gradient(subset=['SHAP值'], cmap='RdYlBu_r'))
            
            # 显示最重要的特征
            most_important = shap_df.iloc[0]
            st.info(f"**最重要的特征：** {most_important['特征']} (SHAP值: {most_important['SHAP值']:.3f})")
            
    except Exception as e:
        st.error(f"生成SHAP图时出错: {str(e)}")
        st.info("请确保模型支持SHAP解释，并且特征名称正确。")

    # 显示特征输入摘要
    with st.expander("查看输入特征摘要"):
        summary_data = {}
        for i, feature in enumerate(feature_names):
            value = feature_values[i]
            properties = feature_ranges[feature]
            if properties["type"] == "categorical":
                label_map = properties.get("label_map", {})
                display_value = f"{value} ({label_map.get(value, value)})"
            else:
                unit = properties.get("unit", "")
                display_value = f"{value} {unit}"
            summary_data[feature] = display_value
        st.json(summary_data)

# 添加使用说明
with st.sidebar:
    st.header("📖 使用说明")
    st.write("""
    1. 在左侧输入各项特征值
    2. 点击"预测"按钮
    3. 查看预测结果和SHAP可视化
    4. 点击展开按钮查看详细信息
    
    **特征说明：**
    - **母亲学历**：0-文盲, 1-小学, 2-初中, 3-高中/中专, 4-大专, 5-本科, 6-研究生及以上
    - **妊娠末期胎心**：正常范围110-160次/分
    - **胎儿性别**：1-女, 2-男
    - **妊娠孕次**：含本次妊娠的怀孕总次数，初产妇为1
    """)
    
    st.header("📊 关于SHAP图")
    st.write("""
    SHAP力图展示了每个特征对预测结果的贡献：
    - 🔴 **红色/正数**：增加预测概率（升高风险）
    - 🔵 **蓝色/负数**：降低预测概率（降低风险）
    - **值越大**：特征影响越大
    
    **图表示例：**
    - Force Plot：显示整体预测过程
    - Waterfall Plot：显示每个特征的逐步贡献
    - Bar Chart：显示特征重要性排序
    """)

# 添加版本信息
with st.sidebar.expander("ℹ️ 系统信息"):
    st.write(f"SHAP版本: {shap.__version__}")
    st.write(f"特征数量: {len(feature_names)}")
    st.write("模型类型: Random Forest")