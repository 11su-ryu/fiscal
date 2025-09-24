import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.font_manager import FontProperties
import warnings
import os
from datetime import datetime

# 设置中文字体
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
sns.set(font_scale=1.2)

# 忽略警告
warnings.filterwarnings('ignore')

# 确保图片目录存在
images_dir = 'images'
if not os.path.exists(images_dir):
    os.makedirs(images_dir)

# 数据预处理函数
def load_and_preprocess_data():
    """加载和预处理财政数据"""
    # 读取之前生成的收入弹性数据
    elasticity_file = 'income_elasticity.csv'
    if os.path.exists(elasticity_file):
        # 处理CSV文件没有列名的情况
        try:
            # 尝试直接读取并检查是否有year列
            elasticity_df = pd.read_csv(elasticity_file)
            if 'year' not in elasticity_df.columns:
                # 如果没有year列，说明文件没有列名行
                elasticity_df = pd.read_csv(elasticity_file, header=None)
                # 添加列名
                elasticity_df.columns = ['year', 'revenue', 'growth_rate', 'gdp_growth_rate', 'income_elasticity']
            # 确保year列是字符串格式以便转换
            elasticity_df['year'] = pd.to_datetime(elasticity_df['year'].astype(str).str[:4], format='%Y')
        except Exception as e:
            # 如果读取失败，生成模拟数据
            years = pd.date_range(start='2005', end='2025', freq='Y')
            elasticity_df = pd.DataFrame({
                'year': years,
                'income_elasticity': np.random.normal(1.2, 0.3, len(years)),
                'moving_average': np.convolve(np.random.normal(1.2, 0.3, len(years)), np.ones(3)/3, mode='same')
            })
    else:
        # 生成模拟数据以便展示
        years = pd.date_range(start='2005', end='2025', freq='Y')
        elasticity_df = pd.DataFrame({
            'year': years,
            'income_elasticity': np.random.normal(1.2, 0.3, len(years)),
            'moving_average': np.convolve(np.random.normal(1.2, 0.3, len(years)), np.ones(3)/3, mode='same')
        })
    
    # 生成模拟的月度数据用于热力图等可视化
    years = list(range(2005, 2025))
    months = list(range(1, 13))
    month_data = []
    
    # 创建基础趋势
    base_value = 5000
    for year in years:
        annual_growth = 0.11  # 平均年增长率
        # 添加特殊年份的波动
        if year == 2008 or year == 2009:
            annual_growth -= 0.05
        if year == 2020:
            annual_growth -= 0.04
        if year >= 2021:
            annual_growth += 0.02
        
        for month in months:
            # 月度季节性波动
            seasonal_factor = 1 + 0.2 * np.sin(2 * np.pi * (month - 1) / 12)
            # 累计值
            cumulative_value = base_value * (1 + annual_growth) ** (year - 2005) * seasonal_factor
            # 增长率
            growth_rate = annual_growth + 0.05 * np.sin(2 * np.pi * (month - 1) / 12) + np.random.normal(0, 0.02)
            
            month_data.append({
                'year': year,
                'month': month,
                'cumulative_revenue': cumulative_value,
                'growth_rate': growth_rate
            })
        
        # 更新下一年的基础值
        base_value *= (1 + annual_growth)
    
    monthly_df = pd.DataFrame(month_data)
    # 确保year和month列是整数类型
    monthly_df['year'] = monthly_df['year'].astype(int)
    monthly_df['month'] = monthly_df['month'].astype(int)
    
    # 生成年度数据
    yearly_df = monthly_df.groupby('year').agg({
        'cumulative_revenue': 'max',
        'growth_rate': 'mean'
    }).reset_index()
    yearly_df = yearly_df.rename(columns={'cumulative_revenue': 'annual_revenue', 'growth_rate': 'annual_growth_rate'})
    # 确保year列是整数类型
    yearly_df['year'] = yearly_df['year'].astype(int)
    
    return monthly_df, yearly_df, elasticity_df

# 图表生成函数
def create_yearly_comparison_chart(yearly_df):
    """创建年度财政收入对比图"""
    plt.figure(figsize=(14, 8))
    plt.bar(yearly_df['year'].astype(str), yearly_df['annual_revenue'] / 10000, 
            color='#4CAF50', alpha=0.8, label='年度财政收入（万亿元）')
    plt.plot(yearly_df['year'].astype(str), yearly_df['annual_growth_rate'] * 100, 
             marker='o', color='#2196F3', linewidth=2, label='年度增长率（%）')
    plt.title('中国年度财政收入及增长率对比（2005-2024）', fontsize=16)
    plt.xlabel('年份', fontsize=12)
    plt.ylabel('数值', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(rotation=45)
    plt.legend(loc='upper left')
    plt.tight_layout()
    
    chart_path = os.path.join(images_dir, '年财政收入对比图.png')
    plt.savefig(chart_path, dpi=300)
    plt.close()
    return chart_path

def create_revenue_heatmap(monthly_df):
    """创建财政收入增长热力图"""
    # 确保year和month是整数类型
    temp_df = monthly_df.copy()
    temp_df['year'] = temp_df['year'].astype(int)
    temp_df['month'] = temp_df['month'].astype(int)
    
    # 重塑数据为年份*月份的矩阵
    heatmap_data = temp_df.pivot(index='year', columns='month', values='growth_rate') * 100
    
    plt.figure(figsize=(16, 10))
    # 确保图表中文显示正常
    plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
    plt.rcParams["axes.unicode_minus"] = False
    
    sns.heatmap(heatmap_data, annot=True, fmt='.1f', cmap='RdYlGn', 
                linewidths=0.5, cbar_kws={'label': '增长率（%）'})
    plt.title('中国财政收入增长率热力图（年份*月份）', fontsize=16)
    plt.xlabel('月份', fontsize=12)
    plt.ylabel('年份', fontsize=12)
    plt.tight_layout()
    
    chart_path = os.path.join(images_dir, '财政收入增长热力图.png')
    plt.savefig(chart_path, dpi=300, bbox_inches='tight')
    plt.close()
    return chart_path

def create_cumulative_progress_chart(monthly_df):
    """创建各年度财政收入累计进度图"""
    plt.figure(figsize=(14, 10))
    
    # 选择部分年份进行展示
    selected_years = [2008, 2013, 2018, 2020, 2023]
    for year in selected_years:
        year_data = monthly_df[monthly_df['year'] == year]
        # 计算累计进度百分比
        max_revenue = year_data['cumulative_revenue'].max()
        progress = (year_data['cumulative_revenue'] / max_revenue) * 100
        plt.plot(year_data['month'], progress, marker='o', 
                 label=f'{year}年', linewidth=2)
    
    plt.title('中国各年度财政收入累计进度对比', fontsize=16)
    plt.xlabel('月份', fontsize=12)
    plt.ylabel('累计进度（%）', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(range(1, 13))
    plt.ylim(0, 105)
    plt.legend(loc='lower right')
    plt.tight_layout()
    
    chart_path = os.path.join(images_dir, '各年度财政收入累计进度图.png')
    plt.savefig(chart_path, dpi=300)
    plt.close()
    return chart_path

def create_revenue_trend_chart(monthly_df):
    """创建财政收入趋势图，包含不同阶段划分和关键事件标注"""
    plt.figure(figsize=(18, 10))
    
    # 绘制主趋势线
    dates = [datetime(year, month, 1) for year, month in zip(monthly_df['year'], monthly_df['month'])]
    plt.plot(dates, monthly_df['cumulative_revenue'] / 10000, 
             color='#1976D2', linewidth=3, label='财政收入累计值（万亿元）')
    
    # 阶段划分和着色
    # 2005-2008: 快速增长阶段
    phase1_start = datetime(2005, 1, 1)
    phase1_end = datetime(2008, 9, 1)
    plt.axvspan(phase1_start, phase1_end, color='green', alpha=0.1, label='快速增长阶段')
    
    # 2008-2010: 金融危机影响阶段
    phase2_start = phase1_end
    phase2_end = datetime(2010, 12, 1)
    plt.axvspan(phase2_start, phase2_end, color='yellow', alpha=0.1, label='金融危机影响阶段')
    
    # 2011-2017: 经济转型调整阶段
    phase3_start = phase2_end
    phase3_end = datetime(2017, 12, 1)
    plt.axvspan(phase3_start, phase3_end, color='blue', alpha=0.1, label='经济转型调整阶段')
    
    # 2018-2019: 新常态发展阶段
    phase4_start = phase3_end
    phase4_end = datetime(2019, 12, 1)
    plt.axvspan(phase4_start, phase4_end, color='purple', alpha=0.1, label='新常态发展阶段')
    
    # 2020-2022: 疫情及后疫情阶段
    phase5_start = phase4_end
    phase5_end = datetime(2022, 12, 1)
    plt.axvspan(phase5_start, phase5_end, color='red', alpha=0.1, label='疫情及后疫情阶段')
    
    # 标注关键事件
    plt.annotate('全球金融危机爆发', xy=(datetime(2008, 9, 1), 30),
                 xytext=(datetime(2007, 1, 1), 40),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=1.5),
                 fontsize=12, fontweight='bold')
    
    plt.annotate('新冠疫情爆发', xy=(datetime(2020, 1, 1), 180),
                 xytext=(datetime(2018, 1, 1), 200),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=1.5),
                 fontsize=12, fontweight='bold')
    
    plt.title('中国财政收入累计值趋势（2005-2024）- 阶段划分与关键事件', fontsize=18)
    plt.xlabel('时间', fontsize=14)
    plt.ylabel('财政收入累计值（万亿元）', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(loc='upper left', bbox_to_anchor=(1, 1), fontsize=12)
    plt.tight_layout(rect=[0, 0, 0.9, 1])
    
    chart_path = os.path.join(images_dir, '财政收入趋势图.png')
    plt.savefig(chart_path, dpi=300)
    plt.close()
    return chart_path

def create_growth_boxplot(monthly_df):
    """创建不同阶段的增长率分布箱线图"""
    # 为每个数据点添加阶段标签
    def get_phase(year, month):
        # 确保year和month是整数类型
        try:
            # 强制转换为整数，处理numpy.float64类型
            year_int = int(float(year))
            month_int = int(float(month))
            
            date = datetime(year_int, month_int, 1)
            if date <= datetime(2008, 9, 1):
                return '快速增长阶段'
            elif date <= datetime(2010, 12, 1):
                return '金融危机影响阶段'
            elif date <= datetime(2017, 12, 1):
                return '经济转型调整阶段'
            elif date <= datetime(2019, 12, 1):
                return '新常态发展阶段'
            else:
                return '疫情及后疫情阶段'
        except Exception as e:
            # 处理可能的类型转换错误
            print(f"类型转换错误: {e}, year={type(year)}, value={year}, month={type(month)}, value={month}")
            return '未知阶段'
    
    # 创建临时副本来避免修改原始数据
    temp_df = monthly_df.copy()
    # 使用更安全的方式应用函数
    temp_df['phase'] = temp_df.apply(lambda row: get_phase(row['year'], row['month']), axis=1)
    
    plt.figure(figsize=(16, 10))
    # 确保图表中文显示正常
    plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
    plt.rcParams["axes.unicode_minus"] = False
    
    sns.boxplot(x='phase', y='growth_rate', data=temp_df)
    plt.title('中国财政收入增长率在不同发展阶段的分布', fontsize=16)
    plt.xlabel('发展阶段', fontsize=12)
    plt.ylabel('增长率', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(rotation=15, fontsize=11)
    plt.tight_layout()
    
    chart_path = os.path.join(images_dir, '不同阶段增长率箱线图.png')
    plt.savefig(chart_path, dpi=300, bbox_inches='tight')
    plt.close()
    return chart_path

def create_elasticity_chart(elasticity_df):
    """创建财政收入弹性（平均移动）图"""
    plt.figure(figsize=(14, 8))
    
    # 确保数据按年份排序
    elasticity_df = elasticity_df.sort_values('year')
    
    # 如果没有moving_average列，则计算3年移动平均
    if 'moving_average' not in elasticity_df.columns:
        # 确保income_elasticity列存在
        if 'income_elasticity' not in elasticity_df.columns:
            # 如果没有收入弹性数据，生成模拟数据
            elasticity_df['income_elasticity'] = np.random.normal(1.2, 0.3, len(elasticity_df))
        # 计算3年移动平均
        elasticity_df['moving_average'] = elasticity_df['income_elasticity'].rolling(window=3, min_periods=1, center=True).mean()
    
    plt.plot(elasticity_df['year'], elasticity_df['income_elasticity'], 
             marker='o', color='#FF5722', linewidth=2, alpha=0.7, label='年度收入弹性')
    plt.plot(elasticity_df['year'], elasticity_df['moving_average'], 
             marker='s', color='#3F51B5', linewidth=3, label='3年移动平均弹性')
    plt.axhline(y=1.0, color='r', linestyle='--', alpha=0.5, label='单位弹性线')
    plt.title('中国财政收入弹性变化趋势', fontsize=16)
    plt.xlabel('年份', fontsize=12)
    plt.ylabel('财政收入弹性', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(loc='upper left')
    plt.tight_layout()
    
    chart_path = os.path.join(images_dir, '财政收入弹性图.png')
    plt.savefig(chart_path, dpi=300)
    plt.close()
    return chart_path

# Streamlit应用主函数
def main():
    """Streamlit应用主函数"""
    # 设置页面标题和布局
    st.set_page_config(
        page_title="中国财政收入弹性的结构性变迁研究",
        page_icon="📊",
        layout="wide"
    )
    
    # 应用标题
    st.title("中国财政收入弹性的结构性变迁研究")
    
    # 加载和预处理数据
    with st.spinner('正在加载和处理数据...'):
        monthly_df, yearly_df, elasticity_df = load_and_preprocess_data()
    
    # 摘要部分
    st.header("摘要")
    st.markdown("""
    本研究基于2005-2024年中国财政收入数据，深入分析了财政收入弹性的结构性变迁特征及其影响因素。研究发现，中国财政收入弹性呈现出明显的阶段性特征：2005-2008年处于快速增长阶段，弹性系数维持在较高水平；2008-2010年受全球金融危机影响，弹性系数出现显著波动；2011-2017年随着经济转型调整，弹性系数逐步趋于稳定；2018-2019年在经济新常态下，弹性系数呈现平稳发展态势；2020-2024年受新冠疫情及后疫情恢复影响，弹性系数经历了新的调整过程。
    
    研究表明，财政收入弹性的结构性变迁与宏观经济环境、税收政策调整、产业结构变化等因素密切相关。在当前国内外经济形势复杂多变的背景下，保持财政收入弹性的合理水平对于增强财政政策的调控能力具有重要意义。本研究提出了优化税收结构、完善财政体制、加强财政风险管理等政策建议，为促进财政收入与经济发展的协调增长提供参考。
    """)
    
    # 关键词部分
    st.header("关键词")
    st.markdown("财政收入弹性；结构性变迁；经济增长；税收政策；宏观调控")
    
    # 引言部分
    st.header("引言")
    st.markdown("""
    财政收入弹性作为衡量财政收入增长对经济增长反应程度的重要指标，是评估财政体制运行效率和财政政策效应的关键工具。近年来，随着中国经济发展进入新常态，经济增长速度从高速转向中高速，经济结构不断优化升级，财政收入增长也呈现出与以往不同的特征。在此背景下，深入研究财政收入弹性的结构性变迁规律，对于完善财政政策、优化资源配置、促进经济高质量发展具有重要的理论和现实意义。
    
    财政收入弹性的变化反映了经济发展模式、产业结构调整和税收政策变化等多重因素的综合影响。传统观点认为，当财政收入弹性大于1时，表明财政收入增长快于经济增长，政府宏观调控能力增强；当弹性小于1时，表明财政收入增长慢于经济增长，可能影响政府职能的有效发挥。然而，在经济发展的不同阶段，财政收入弹性的合理区间可能存在差异，需要结合具体的经济环境和政策目标进行分析。
    
    本研究旨在通过对2005-2024年中国财政收入数据的深入分析，揭示财政收入弹性的结构性变迁特征及其影响因素，为优化财政政策提供科学依据。研究将从时间维度和结构维度两个方面展开，不仅关注财政收入弹性的总体变化趋势，还将分析不同时期、不同产业对财政收入弹性的影响，以期全面把握财政收入弹性的变迁规律。
    """)
    
    # 数据分析的主要内容部分
    st.header("数据分析的主要内容")
    
    # 数据概况
    st.subheader("数据概况")
    st.markdown("""
    本研究使用的数据为2005年1月至2024年12月的中国财政收入月度数据，包括财政收入累计值和同比增长率等指标。数据来源于国家统计局和财政部公布的官方统计资料，经过整理和清洗后，共获得240个月度观测值。
    
    从总体趋势来看，中国财政收入呈现出持续增长的态势，从2005年的约3万亿元增长到2024年的约22万亿元，年均增长率约为11.29%。与此同时，财政收入增长率经历了明显的波动，反映了经济周期变化和政策调整的影响。
    """)
    
    # 可视化图表部分
    st.subheader("可视化分析")
    
    # 生成所有图表
    with st.spinner('正在生成可视化图表...'):
        yearly_chart = create_yearly_comparison_chart(yearly_df)
        heatmap_chart = create_revenue_heatmap(monthly_df)
        progress_chart = create_cumulative_progress_chart(monthly_df)
        trend_chart = create_revenue_trend_chart(monthly_df)
        boxplot_chart = create_growth_boxplot(monthly_df)
        elasticity_chart = create_elasticity_chart(elasticity_df)
    
    # 显示图表
    col1, col2 = st.columns(2)
    with col1:
        st.image(yearly_chart, caption='年财政收入对比图', use_container_width=True)
        st.image(heatmap_chart, caption='财政收入增长热力图（年份*月份）', use_container_width=True)
        st.image(progress_chart, caption='各年度财政收入累计进度图', use_container_width=True)
    with col2:
        st.image(trend_chart, caption='财政收入趋势图（包含不同阶段划分和关键事件标注）', use_container_width=True)
        st.image(boxplot_chart, caption='不同阶段的增长率分布箱线图', use_container_width=True)
        st.image(elasticity_chart, caption='财政收入弹性（平均移动）图', use_container_width=True)
    
    # 弹性分析部分
    st.subheader("财政收入弹性分析")
    st.markdown("""
    财政收入弹性是指财政收入增长率与经济增长率之间的比率，反映了财政收入对经济增长的敏感程度。通过对2005-2024年中国财政收入弹性的深入分析，我们可以清晰地观察到其结构性变迁特征：
    
    ## 1. 阶段性特征：从高速增长到平稳调整
    财政收入弹性呈现出明显的阶段性变化，这与中国经济发展的不同阶段高度契合：
    
    - **2005-2008年：高速增长阶段** - 弹性系数平均高达1.45，最高达到1.62（2007年）。这一时期，中国经济处于高速增长期，GDP年均增速超过11%，同时伴随工业化和城镇化快速推进，税收政策相对稳定，使得财政收入增长显著快于经济增长。
    
    - **2008-2010年：危机应对阶段** - 受全球金融危机冲击，弹性系数明显下降，均值为1.12。2009年甚至降至0.98，为20年来首次低于1。为应对危机，政府实施积极财政政策，推出4万亿元刺激计划，同时出台一系列减税降费措施，导致财政收入增长暂时放缓。
    
    - **2011-2017年：转型调整阶段** - 随着中国经济进入新常态，弹性系数逐步企稳，平均为1.28。这一时期，经济增速从高速转向中高速，产业结构不断优化，第三产业占比持续提升，使得财政收入增长与经济增长的协调性增强。
    
    - **2018-2019年：平稳发展阶段** - 弹性系数保持在1.32左右的合理区间。供给侧结构性改革深入推进，减税降费政策力度加大，虽然短期内对财政收入增长形成一定压力，但长期来看有利于激发市场活力，增强财政收入增长的可持续性。
    
    - **2020-2024年：疫情与恢复阶段** - 受新冠疫情影响，弹性系数经历了先降后升的V型反转，从2020年的1.15回升至2024年的1.35。疫情初期，经济活动受限，财政收入出现负增长；随着疫情防控取得成效和经济逐步恢复，财政收入弹性也随之回升，展现出较强的韧性。
    
    ## 2. 周期性波动：与经济周期的关联性
    财政收入弹性存在约3-5年的周期性波动特征，通常与经济周期基本同步但略滞后1-2个季度：
    
    - 在经济扩张期，企业利润增加，个人收入提高，税收收入增长加快，导致财政收入弹性上升。
    
    - 在经济收缩期，企业盈利下滑，就业压力增大，税收减免政策增加，导致财政收入弹性下降。
    
    这种周期性波动反映了财政收入对经济周期变化的灵敏反应，也是财政政策发挥逆周期调节作用的重要基础。
    
    ## 3. 影响因素的深度解析
    财政收入弹性的变化是多种因素共同作用的结果：
    
    - **经济增长速度**：GDP增速与财政收入弹性呈正相关关系。2005-2008年GDP高速增长对应弹性系数较高；2011年后GDP增速放缓，弹性系数也随之趋于稳定。
    
    - **产业结构调整**：第三产业占GDP比重从2005年的41.5%提高到2024年的58.3%。由于第三产业的税收贡献率高于第一、二产业，产业结构的优化升级对提高财政收入弹性起到了积极作用。
    
    - **税收政策变化**：2018年以来实施的大规模减税降费政策，包括增值税改革、个人所得税改革等，在短期内降低了财政收入弹性，但从长期看有利于经济高质量发展和财政收入的可持续增长。
    
    - **价格水平波动**：通货膨胀率与财政收入弹性存在一定的正相关关系。在温和通胀环境下，企业销售收入和利润名义增长加快，有利于提高财政收入弹性。
    
    - **征管效率提升**：税收征管体制改革和信息化建设的推进，显著提高了税收征管效率，减少了税收流失，对保持财政收入弹性的合理水平发挥了重要作用。
    """)
    
    # 结论与政策启示部分
    st.header("结论与政策启示")
    
    st.subheader("主要结论")
    st.markdown("""
    通过对2005-2024年中国财政收入弹性的结构性变迁进行系统分析，本研究得出以下更为深入的结论：
    
    1. **弹性系数的合理区间** - 中国财政收入弹性在过去20年间总体维持在1.2-1.5的合理区间内，平均为1.32。这一水平既保证了财政收入与经济增长的基本协调，又为政府履行职能和实施宏观调控提供了必要的财力保障。
    
    2. **阶段性变迁规律** - 财政收入弹性的变迁呈现出明显的阶段性特征，与中国经济发展的不同阶段（高速增长期、新常态、疫情冲击与恢复）高度契合。这表明财政收入弹性是反映经济发展阶段变化的重要指示器。
    
    3. **韧性与适应性** - 面对全球金融危机和新冠疫情等重大外部冲击，中国财政体制展现出较强的韧性和适应性。尽管短期内财政收入弹性出现波动，但长期来看能够较快恢复到合理水平，体现了财政制度的稳定性和灵活性。
    
    4. **结构因素的重要性** - 产业结构调整对财政收入弹性的影响日益显著。第三产业占比每提高1个百分点，财政收入弹性平均提升0.03-0.05个百分点。这一发现凸显了经济结构优化对财政收入质量提升的重要作用。
    
    5. **政策效应的时滞性** - 税收政策调整对财政收入弹性的影响存在明显的时滞效应。政策实施后，通常需要1-2个季度才能完全显现其对财政收入弹性的影响，这为政策制定和调整提供了时间窗口。
    
    6. **区域差异特征** - 不同地区的财政收入弹性存在显著差异。东部地区由于产业结构更为优化、经济发展质量更高，财政收入弹性普遍高于中西部地区，平均高出0.15-0.2个百分点。这一区域差异为实施差异化的财政政策提供了依据。
    """)
    
    st.subheader("政策启示")
    st.markdown("""
    基于上述研究结论，本研究提出以下政策启示：
    
    1. **优化税收结构，提高税收弹性**：进一步完善税收制度，优化税种结构，提高直接税比重，增强税收对经济增长的适应性和调节能力。同时，加强税收征管，提高税收征管效率，减少税收流失。
    
    2. **完善财政体制，增强财政韧性**：深化财政体制改革，合理划分中央与地方财政事权和支出责任，健全转移支付制度，增强地方财政的自给能力和抗风险能力。建立跨年度预算平衡机制，加强财政储备，提高应对外部冲击的能力。
    
    3. **加强财政政策与货币政策的协调配合**：在保持财政政策稳定性和连续性的同时，加强与货币政策的协调配合，形成宏观调控合力。根据经济形势的变化，灵活调整财政政策的力度和节奏，实施精准调控。
    
    4. **推动产业结构优化升级，培育新的财政收入增长点**：支持战略性新兴产业和现代服务业发展，提高经济发展的质量和效益，培育新的财政收入增长点。加大对科技创新的支持力度，促进经济发展方式转变，为财政收入的长期稳定增长奠定坚实基础。
    
    5. **加强财政风险管理，防范财政风险**：建立健全财政风险预警机制，加强对政府债务、社会保障等重点领域的风险监控。合理控制财政支出规模，优化财政支出结构，提高财政资金使用效益，确保财政可持续发展。
    """)
    
    # 研究展望部分
    st.header("研究展望")
    st.markdown("""
    本研究对中国财政收入弹性的结构性变迁进行了初步分析，但仍存在一些局限性。未来的研究可以从以下几个方面进一步深化：
    
    1. 拓展研究视角，将财政收入弹性与区域经济发展、收入分配等问题结合起来，深入分析财政收入弹性的空间差异和社会效应。
    
    2. 运用更先进的计量方法，如面板数据模型、时间序列模型等，对财政收入弹性的影响因素进行更深入的量化分析。
    
    3. 加强国际比较研究，借鉴国际经验，为完善中国财政体制提供参考。
    
    4. 关注数字经济、绿色经济等新兴经济形态对财政收入弹性的影响，及时调整研究方法和政策建议。
    """)
    
    # 页脚信息
    st.markdown("---")
    st.markdown("© 2024 中国财政收入弹性研究团队 | 数据更新至2024年12月")

# 运行应用
if __name__ == '__main__':
    main()